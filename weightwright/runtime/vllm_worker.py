"""vLLM generation worker. Runs in its own process: ``python -m weightwright.runtime.vllm_worker JOB OUT``.

A fresh process per job releases all GPU memory when the job ends, so the torch analysis path can use the GPU
next. The job file (JSON) holds the model path, engine arguments, sampling parameters and the prompts. Each
finished answer is appended to OUT (JSONL) right away, so an interrupted job resumes where it stopped: answers
already in OUT are skipped.

Loop modes:
- ``off``: answers are returned when they finish (fastest);
- ``shadow``: answers are streamed, the loop detector records where it would fire, nothing is stopped
  (used in M2 to measure the detector's false-stop rate);
- ``abort``: a looping answer is stopped when the detector fires; its finish reason is ``loop_abort``.

Seeds: each (item, sample) has its own seed, given in the job, so a single answer can be reproduced alone.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

LOOP_MODES = ("off", "shadow", "abort")


def _done_keys(out: Path) -> set[tuple[str, int]]:
    if not out.exists():
        return set()
    keys = set()
    with open(out, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                keys.add((r["id"], r["sample"]))
    return keys


async def _run(job: dict[str, Any], out: Path) -> dict[str, Any]:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    from weightwright.runtime.loops import StreamingLoopDetector

    loop_mode = job.get("loop_mode", "off")
    if loop_mode not in LOOP_MODES:
        raise ValueError(f"loop_mode must be one of {LOOP_MODES}")
    stream = loop_mode != "off"
    check_every = int(job.get("loop_check_every_chars", 512))
    save_token_ids = bool(job.get("save_token_ids", False))

    requests = [
        (it["id"], s, int(seed), it["prompt"]) for it in job["items"] for s, seed in enumerate(it["seeds"])
    ]
    done = _done_keys(out)
    todo = [r for r in requests if (r[0], r[1]) not in done]

    t_init = time.monotonic()
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=job["model"], **job.get("engine", {})))
    init_s = time.monotonic() - t_init

    fh = open(out, "a", encoding="utf-8", newline="\n")  # noqa: SIM115 - closed in the finally below
    lock = asyncio.Lock()
    totals = {"generated_tokens": 0, "prompt_tokens": 0, "answers": 0}

    async def one(item_id: str, sample: int, seed: int, prompt: str) -> None:
        sp = SamplingParams(
            **job["sampling"],
            seed=seed,
            max_tokens=int(job["max_tokens"]),
            output_kind=RequestOutputKind.DELTA if stream else RequestOutputKind.FINAL_ONLY,
            stream_interval=int(job.get("stream_interval", 16)) if stream else None,
        )
        rid = f"{item_id}#{sample}"
        det = StreamingLoopDetector(check_every_chars=check_every) if stream else None
        parts: list[str] = []
        token_ids: list[int] = []
        n_tokens = 0
        n_prompt = None
        finish = None
        t0 = time.monotonic()
        t_first = None
        async for res in engine.generate(prompt, sp, rid):
            if n_prompt is None and res.prompt_token_ids is not None:
                n_prompt = len(res.prompt_token_ids)
            c = res.outputs[0]
            if c.token_ids:
                if t_first is None:
                    t_first = time.monotonic() - t0
                n_tokens += len(c.token_ids)
                if save_token_ids:
                    token_ids.extend(c.token_ids)
            if c.text:
                parts.append(c.text)
                if det is not None and det.feed(c.text, n_tokens) and loop_mode == "abort":
                    await engine.abort(rid)
                    finish = "loop_abort"
                    break
            if res.finished:
                finish = c.finish_reason
                break
        row = {
            "id": item_id,
            "sample": sample,
            "seed": seed,
            "text": "".join(parts),
            "n_tokens": n_tokens,
            "n_prompt_tokens": n_prompt,
            "finish": finish,
            "loop_fired_at_tokens": det.fired_at_tokens if det else None,
            "loop_fired_at_chars": det.fired_at_chars if det else None,
            "t_first_s": round(t_first, 4) if t_first is not None else None,
            "t_total_s": round(time.monotonic() - t0, 4),
        }
        if save_token_ids:
            row["token_ids"] = token_ids
        async with lock:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            totals["generated_tokens"] += n_tokens
            totals["prompt_tokens"] += n_prompt or 0
            totals["answers"] += 1

    t_gen = time.monotonic()
    try:
        await asyncio.gather(*(one(*r) for r in todo))
    finally:
        fh.close()
        engine.shutdown()
    gen_s = time.monotonic() - t_gen
    return {
        "requests": len(requests),
        "skipped_already_done": len(requests) - len(todo),
        **totals,
        "engine_init_s": round(init_s, 2),
        "generation_s": round(gen_s, 2),
        "generated_tokens_per_s": round(totals["generated_tokens"] / gen_s, 1) if gen_s > 0 else None,
        "loop_mode": loop_mode,
    }


async def _run_prompt_logprobs(job: dict[str, Any], out: Path) -> dict[str, Any]:
    """Teacher-forced log-probabilities of given token sequences (``items``: id, token_ids, start)."""
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    k = int(job.get("top_k", 20))
    t_init = time.monotonic()
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=job["model"], **job.get("engine", {})))
    init_s = time.monotonic() - t_init
    rows = []

    async def one(item: dict[str, Any]) -> None:
        sp = SamplingParams(
            max_tokens=1, temperature=0.0, prompt_logprobs=k, output_kind=RequestOutputKind.FINAL_ONLY
        )
        ids = [int(x) for x in item["token_ids"]]
        start = int(item["start"])
        final = None
        async for res in engine.generate({"prompt_token_ids": ids}, sp, item["id"]):
            final = res
        plps = final.prompt_logprobs
        tok_lp, top1, tops = [], [], []
        for pos in range(start, len(ids)):
            d = plps[pos]
            tok_lp.append(float(d[ids[pos]].logprob))
            ranked = sorted(d.items(), key=lambda kv: kv[1].rank if kv[1].rank is not None else 10**9)
            top1.append(int(ranked[0][0]))
            tops.append({str(t): float(lp.logprob) for t, lp in ranked[: k + 1]})
        rows.append(
            {"id": item["id"], "start": start, "token_logprobs": tok_lp, "top1_ids": top1, "top": tops}
        )

    t0 = time.monotonic()
    try:
        await asyncio.gather(*(one(it) for it in job["items"]))
    finally:
        engine.shutdown()
    rows.sort(key=lambda r: r["id"])
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return {
        "task": "prompt_logprobs",
        "items": len(rows),
        "tokens_scored": sum(len(r["token_logprobs"]) for r in rows),
        "engine_init_s": round(init_s, 2),
        "scoring_s": round(time.monotonic() - t0, 2),
    }


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: python -m weightwright.runtime.vllm_worker JOB.json OUT.jsonl", file=sys.stderr)
        return 2
    job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    out = Path(argv[2])
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    task = job.get("task", "generate")
    if task == "generate":
        summary = asyncio.run(_run(job, out))
    elif task == "prompt_logprobs":
        summary = asyncio.run(_run_prompt_logprobs(job, out))
    else:
        raise ValueError(f"unknown task {task!r}")
    Path(str(out) + ".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("WW_SUMMARY " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
