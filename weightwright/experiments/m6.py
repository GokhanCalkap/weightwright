"""M6.1 feasibility (development run, never evidence): can Qwen3.5-4B be served and analysed on this 12 GB GPU?

Measures, in one ``phase="dev"`` run:

1. **Engine probe:** does one request of the model card's 32,768-token output (plus prompt room) fit? Three engine
   settings (default prefill chunk, smaller chunk, FP8 KV for information); the KV cache size and concurrency vLLM
   reports, or, when it does not fit, vLLM's estimate of the longest context that would. The vLLM memory share is
   computed from the GPU memory other processes (the Windows desktop) hold at the start. The thinking cap of step 3
   shrinks to what fits with BF16 KV, and the report says so.
2. **Throughput:** generated tokens per second at concurrency 1, 16 and 64 (1,024 new tokens, ``ignore_eos``).
3. **Answer lengths, thinking on vs off:** GSM8K-train and MATH-train items (never the sealed GSM8K test), sampling
   from the model card; token counts, cut share and a rough accuracy (labelled dev).
4. **Torch session:** memory after loading the text model and peak memory of teacher-forced prefill.

Coding prompts come with the evaluation suite (M6.2); their lengths are measured in that smoke.
"""

from __future__ import annotations

import re
import statistics
import time
from typing import Any

from weightwright.config.settings import Settings
from weightwright.data.fetch import load_items
from weightwright.domains import math as mathd
from weightwright.experiments.common import (
    BF16,
    NO_AUTH,
    NO_TEACHER,
    dataset_section,
    model_section,
    select,
    write_report,
)
from weightwright.provenance.run import RunDir
from weightwright.runtime.generate import build_job, read_rows, run_generation

MODEL_ID = "qwen3.5-4b"
# Qwen3.5-4B model card (README.md at the pinned revision, "Best Practices").
SAMPLING = {
    "thinking_general": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
    },
    "thinking_coding": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
    },
    "instruct_general": {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
    },
}
# The Windows desktop holds 1.2-1.4 GB of the 12 GB (measured on the test machine), so the vLLM share is computed
# from the free memory at the start of the run, leaving GPU_SLACK_MIB for the desktop to grow.
GPU_SLACK_MIB = 500
GPU_UTIL_CAP = 0.92
PROMPT_ROOM = 2048
# Run 20261107T200242Z-…-2aafb3 (failed, kept): with the share computed from free memory, vLLM's profiled KV budget
# still varied between 0.09 and 1.54 GiB from one engine start to the next (the desktop's use moves during profiling
# under WDDM), and prefix caching ("align" Mamba mode) keeps Gated DeltaNet state per cache block, capping decode
# sequences at 35. So: prefix caching off (one GDN state per request; outputs unchanged) and, where it fits, a fixed
# KV size (``kv_cache_memory_bytes``) instead of the profiled one.
GIB = 2**30
ENGINE_BASE = {"max_num_batched_tokens": 2048, "enable_prefix_caching": False}
PROBES = [
    ("prefix_on_profiled", {"max_num_batched_tokens": 2048, "enable_prefix_caching": True}),
    ("prefix_off_profiled", dict(ENGINE_BASE)),
    ("prefix_off_kv1.0g", {**ENGINE_BASE, "kv_cache_memory_bytes": int(1.0 * GIB)}),
    ("prefix_off_kv1.5g", {**ENGINE_BASE, "kv_cache_memory_bytes": int(1.5 * GIB)}),
    ("prefix_off_kv2.0g", {**ENGINE_BASE, "kv_cache_memory_bytes": int(2.0 * GIB)}),
]
THROUGHPUT = [1, 16, 32]
THROUGHPUT_TOKENS = 1024
LENGTH_ITEMS = 24  # per dataset
THINK_MAX = 32768
NO_THINK_MAX = 8192
PREFILL = [512, 4096, 8192]

_KV_RE = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens")
_CONC_RE = re.compile(r"Maximum concurrency for ([\d,]+) tokens per request:\s*([\d.]+)x")
_MEM_RE = re.compile(r"Model loading took ([\d.]+) GiB")
_KVMEM_RE = re.compile(r"Available KV cache memory:\s*([\d.]+) GiB")
_SHORT_RE = re.compile(
    r"\(([\d.]+) GiB KV cache is needed, which is larger than the available KV cache memory \(([\d.]+) GiB\)\. "
    r"Based on the available memory, the estimated maximum model length is (\d+)"
)


def parse_engine_log(text: str) -> dict[str, Any]:
    """KV cache size, concurrency and weight memory as vLLM reports them in its start-up log."""
    kv = _KV_RE.findall(text)
    conc = _CONC_RE.findall(text)
    mem = _MEM_RE.findall(text)
    kvmem = _KVMEM_RE.findall(text)
    return {
        "kv_cache_tokens": int(kv[-1].replace(",", "")) if kv else None,
        "max_concurrency": float(conc[-1][1]) if conc else None,
        "concurrency_at_tokens": int(conc[-1][0].replace(",", "")) if conc else None,
        "model_load_gib": float(mem[-1]) if mem else None,
        "kv_cache_gib": float(kvmem[-1]) if kvmem else None,
        **parse_kv_shortfall(text),
    }


def parse_kv_shortfall(text: str) -> dict[str, Any]:
    """vLLM's refusal when one request of max_model_len does not fit: needed and available GiB, its length estimate."""
    m = _SHORT_RE.findall(text)
    if not m:
        return {}
    need, have, est = m[-1]
    return {
        "kv_needed_gib": float(need),
        "kv_available_gib": float(have),
        "estimated_max_model_len": int(est),
    }


def gpu_util_from_free(used_mib: int, total_mib: int, slack_mib: int = GPU_SLACK_MIB) -> float:
    """vLLM's memory share: everything not held by other processes, minus slack, capped."""
    return round(min(GPU_UTIL_CAP, (total_mib - used_mib - slack_mib) / total_mib), 3)


_CUDA_PROBE = "import torch; f, t = torch.cuda.mem_get_info(); print('WWMEM', f >> 20, t >> 20)"


def _gpu_memory() -> tuple[int, int]:
    """(used, total) MiB as CUDA sees them, which is what vLLM checks at start-up.

    Under WSL, nvidia-smi can miss the Windows desktop's share: in one run it showed 170 MiB used while CUDA had
    only 10.69 of 11.91 GiB free, so the share computed from nvidia-smi (0.92) was refused by vLLM. CUDA is asked in
    a short child process, so no CUDA context stays alive in this process next to the engine. Falls back to
    nvidia-smi if the probe fails."""
    import sys

    from weightwright.sysinfo import run_cmd

    probe = run_cmd([sys.executable, "-c", _CUDA_PROBE], timeout=180)
    m = re.search(r"^WWMEM (\d+) (\d+)$", probe[1], re.M) if probe and probe[0] == 0 else None
    if m:
        free, total = int(m.group(1)), int(m.group(2))
        return total - free, total
    res = run_cmd(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], timeout=10
    )
    used, total = (int(x) for x in res[1].strip().splitlines()[0].split(","))
    return used, total


def length_stats(rows: list[dict], max_tokens: int) -> dict[str, Any]:
    n = [r["n_tokens"] for r in rows]
    if not n:
        return {"n": 0}
    s = sorted(n)
    return {
        "n": len(n),
        "mean": round(statistics.mean(n), 1),
        "median": statistics.median(n),
        "p90": s[min(len(s) - 1, int(0.9 * len(s)))],
        "max": s[-1],
        "cut_share": round(
            sum(1 for r in rows if r["finish"] == "length" or r["n_tokens"] >= max_tokens) / len(n), 3
        ),
        "tokens_total": sum(n),
    }


def _engine(util: float, max_model_len: int, max_num_seqs: int, extra: dict | None = None) -> dict[str, Any]:
    return {
        "gpu_memory_utilization": util,
        "max_num_seqs": max_num_seqs,
        "max_model_len": max_model_len,
        **(extra if extra is not None else ENGINE_BASE),
    }


def run_feasibility(settings: Settings) -> tuple[RunDir, dict]:
    from transformers import AutoTokenizer

    from weightwright.campaign.state import gpu_lock
    from weightwright.errors import WwError
    from weightwright.sysinfo import memory_snapshot

    model = model_section(settings, MODEL_ID)
    gsm = select(load_items(settings, "gsm8k-train"), LENGTH_ITEMS, "M6-feasibility")
    mth = select(load_items(settings, "math-train"), LENGTH_ITEMS, "M6-feasibility")
    settings.ensure()
    used_mib, total_mib = _gpu_memory()
    util = gpu_util_from_free(used_mib, total_mib)
    run = RunDir.create(
        settings.runs_dir,
        kind="m6-feasibility",
        phase="dev",
        model=model,
        datasets=[
            dataset_section(settings, "gsm8k-train", [q["id"] for q in gsm]),
            dataset_section(settings, "math-train", [q["id"] for q in mth]),
        ],
        seeds=[{"rule": "seed_of(item_id, 0)"}],
        sampling=SAMPLING,
        budgets={
            "gpu_memory_utilization": util,
            "gpu_used_by_others_mib": used_mib,
            "gpu_total_mib": total_mib,
            "think_max": THINK_MAX,
            "no_think_max": NO_THINK_MAX,
        },
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    with gpu_lock(settings, f"m6-feasibility {run.run_id}"), run.failure_guard():
        run.log("resources", at="start", **memory_snapshot())
        tok = AutoTokenizer.from_pretrained(model["path"], local_files_only=True)
        probe_q = gsm[0]

        # 1. Engine probe: does one request of the card's 32k output (plus prompt room) fit?
        probes = []
        for label, extra in PROBES:
            name = f"probe_{label}"
            job = build_job(
                model["path"],
                [
                    {
                        "id": probe_q["id"],
                        "prompt": mathd.chat_prompt(tok, probe_q["question"], True),
                        "seeds": [1],
                    }
                ],
                SAMPLING["thinking_general"],
                16,
                engine=_engine(util, THINK_MAX + PROMPT_ROOM, 16, extra),
            )
            t0 = time.monotonic()
            try:
                summary = run_generation(run, name, job)
                ok, init_s = True, summary["engine_init_s"]
            except WwError:
                ok, init_s = False, None
            log = (run.path / f"logs/{name}.log").read_text(encoding="utf-8", errors="replace")
            probes.append(
                {
                    "label": label,
                    "engine": extra,
                    "max_model_len": THINK_MAX + PROMPT_ROOM,
                    "fits": ok,
                    **parse_engine_log(log),
                    "engine_init_s": init_s,
                    "wall_s": round(time.monotonic() - t0, 1),
                }
            )
            run.log("resources", at=f"after {name}", **memory_snapshot())

        # The rest uses the largest fixed KV size that started, else the profiled prefix-off setting; the thinking
        # cap shrinks to what fits (recorded).
        fixed = [p for p in probes if p["fits"] and "kv_cache_memory_bytes" in p["engine"]]
        if fixed:
            main = max(fixed, key=lambda p: p["engine"]["kv_cache_memory_bytes"])
        else:
            main = next(p for p in probes if p["label"] == "prefix_off_profiled")
        main_extra = main["engine"]
        run.log("main_engine", label=main["label"], engine=main_extra)
        fit_len = THINK_MAX + PROMPT_ROOM if main["fits"] else (main.get("estimated_max_model_len") or 0)
        think_max = min(THINK_MAX, (fit_len - PROMPT_ROOM) // 1024 * 1024)
        run.log("think_cap", fit_len=fit_len, think_max=think_max)
        if think_max < 4096:
            raise WwError(
                f"only {fit_len} tokens of context fit; nothing useful can be measured", fix="free GPU memory"
            )

        # 2. Throughput (comparable with the M2 bench on 0.8B: thinking prompts, ignore_eos).
        qs = (gsm + mth) * 2
        tput = []
        for conc in THROUGHPUT:
            items = [
                {"id": f"{q['id']}~{k}", "prompt": mathd.chat_prompt(tok, q["question"], True),
                 "seeds": [mathd.seed_of(q["id"], k)]}
                for k, q in enumerate(qs[:conc])
            ]  # fmt: skip
            job = build_job(
                model["path"],
                items,
                {**SAMPLING["thinking_general"], "ignore_eos": True},
                THROUGHPUT_TOKENS,
                engine=_engine(util, THROUGHPUT_TOKENS + PROMPT_ROOM, max(conc, 1), main_extra),
            )
            s = run_generation(run, f"tput_c{conc}", job)
            tput.append({"concurrency": conc, **s})

        # 3. Answer lengths, thinking on and off.
        lengths: dict[str, Any] = {}
        gold = {q["id"]: q["answer"] for q in gsm + mth}
        for mode, thinking, samp, max_tokens in (
            ("thinking", True, "thinking_general", think_max),
            ("no_thinking", False, "instruct_general", NO_THINK_MAX),
        ):
            items = [
                {"id": q["id"], "prompt": mathd.chat_prompt(tok, q["question"], thinking),
                 "seeds": [mathd.seed_of(q["id"], 0)]}
                for q in gsm + mth
            ]  # fmt: skip
            job = build_job(
                model["path"],
                items,
                SAMPLING[samp],
                max_tokens,
                engine=_engine(util, max_tokens + PROMPT_ROOM, 32, main_extra),
            )
            s = run_generation(run, f"len_{mode}", job)
            rows = read_rows(run, f"len_{mode}")
            per = {}
            for ds, group in (("gsm8k-train", gsm), ("math-train", mth)):
                ids = {q["id"] for q in group}
                sub = [r for r in rows if r["id"] in ids]
                acc = [mathd.is_correct(mathd.extract_answer(r["text"]), gold[r["id"]]) for r in sub]
                per[ds] = {
                    **length_stats(sub, max_tokens),
                    "accuracy_dev": round(sum(acc) / max(1, len(acc)), 3),
                }
            lengths[mode] = {"max_tokens": max_tokens, "generation_s": s["generation_s"],
                             "generated_tokens_per_s": s["generated_tokens_per_s"], **per}  # fmt: skip
            run.log("resources", at=f"after len_{mode}", **memory_snapshot())

        # 4. Torch session (separate from vLLM: the worker processes have exited).
        torch_res = _torch_measure(model["path"], tok, [q["question"] + "\n" + q["answer"] for q in mth])
        run.log("resources", at="after torch", **memory_snapshot())

        results = {
            "experiment": "M6.1 feasibility (dev)",
            "gpu_memory_utilization": util,
            "gpu_used_by_others_mib": used_mib,
            "think_max_used": think_max,
            "main_engine": {"label": main["label"], **main_extra},
            "engine_probe": probes,
            "throughput": tput,
            "lengths": lengths,
            "torch": torch_res,
        }
        write_report(run, "M6.1 feasibility: Qwen3.5-4B on this GPU (development run, not evidence)", results,
                     _report_lines(results))  # fmt: skip
        run.finalize()
        return run, results


def _torch_measure(model_path: str, tok, texts: list[str]) -> dict[str, Any]:
    import torch

    from weightwright.runtime.torch_model import load_text_model

    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    lm = load_text_model(model_path)
    out: dict[str, Any] = {
        "load_s": round(time.monotonic() - t0, 1),
        "allocated_after_load_gib": round(torch.cuda.memory_allocated() / 2**30, 2),
        "total_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "prefill": [],
    }
    corpus = tok("\n\n".join(texts * 8), add_special_tokens=False)["input_ids"]
    for length in PREFILL:
        ids = torch.tensor([corpus[:length]], device=lm.device)
        # Body only (hidden states, enough for hooks), then the full model with logits over 248k tokens (NLL).
        for full, fn in ((False, lm.model.model), (True, lm.model)):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                with torch.inference_mode():
                    fn(input_ids=ids, use_cache=False)  # warm-up (Triton JIT)
                    torch.cuda.synchronize()
                    t1 = time.monotonic()
                    res = fn(input_ids=ids, use_cache=False)
                    torch.cuda.synchronize()
                    dt = time.monotonic() - t1
                    del res
                out["prefill"].append({"tokens": length, "with_head": full, "seconds": round(dt, 3),
                                       "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)})  # fmt: skip
            except torch.OutOfMemoryError:
                out["prefill"].append({"tokens": length, "with_head": full, "oom": True})
    del lm
    torch.cuda.empty_cache()
    return out


def _report_lines(r: dict) -> list[str]:
    lines = [f"`gpu_memory_utilization` {r['gpu_memory_utilization']}.", "", "## Engine probe", ""]
    lines += ["| probe | fits | KV cache tokens | KV GiB | max concurrency | est. max len | weights GiB |"]
    lines += ["|---|---|---|---|---|---|---|"]
    for p in r["engine_probe"]:
        kv_gib = p["kv_cache_gib"] or p.get("kv_available_gib")
        lines.append(
            f"| {p['label']} | {p['fits']} | {p['kv_cache_tokens']} | {kv_gib} | {p['max_concurrency']} "
            f"| {p.get('estimated_max_model_len')} | {p['model_load_gib']} |"
        )
    lines += [
        "",
        f"Thinking cap used: {r['think_max_used']} tokens; other processes held {r['gpu_used_by_others_mib']} MiB.",
        f"vLLM engine for steps 2-3: {r['main_engine']}.",
    ]
    lines += [
        "",
        "## Throughput (1,024 new tokens, ignore_eos)",
        "",
        "| concurrency | tokens/s |",
        "|---|---|",
    ]
    lines += [f"| {t['concurrency']} | {t['generated_tokens_per_s']} |" for t in r["throughput"]]
    lines += ["", "## Answer lengths (tokens)", ""]
    lines += ["| mode | dataset | mean | median | p90 | max | cut share | accuracy (dev) |"]
    lines += ["|---|---|---|---|---|---|---|---|"]
    for mode, m in r["lengths"].items():
        for ds in ("gsm8k-train", "math-train"):
            d = m[ds]
            lines.append(f"| {mode} | {ds} | {d['mean']} | {d['median']} | {d['p90']} | {d['max']} | "
                         f"{d['cut_share']} | {d['accuracy_dev']} |")  # fmt: skip
    t = r["torch"]
    lines += ["", "## Torch session", "", f"Load {t['load_s']} s; {t['allocated_after_load_gib']} GiB allocated of "
              f"{t['total_gib']} GiB.", "", "| tokens | with head | s | peak GiB |", "|---|---|---|---|"]  # fmt: skip
    for p in t["prefill"]:
        lines.append(
            f"| {p['tokens']} | {p['with_head']} | {p.get('seconds', 'OOM')} | {p.get('peak_gib', 'OOM')} |"
        )
    return lines
