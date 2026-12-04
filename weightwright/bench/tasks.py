"""The M6 evaluation suite: tasks (items, prompt, grader), generation modes, and a runner that evaluates one task.

Task names: ``lcb`` (LiveCodeBench), ``humanevalplus``, ``mbppplus`` (coding); ``ifeval``, ``mmlu-pro``, ``gsm8k``
(general guards). A ``Mode`` fixes thinking on/off, sampling and ``max_tokens``; the E4 prereg names one mode per
task. Engine settings follow M6.1 (docs/RESEARCH.md §16.2): prefix caching off, a fixed KV cache size, at most 32
sequences.

Answer text: with thinking on, the grader sees only the text after the last ``</think>``; an answer whose thinking
never closed (cut at ``max_tokens``) is graded as empty and counted (``think_open``). With thinking off the whole
output is the answer.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from weightwright.domains import math as mathd
from weightwright.errors import WwError
from weightwright.eval.stats import clustered_mean
from weightwright.provenance.run import RunDir
from weightwright.runtime.generate import build_job, read_rows, run_generation

THINK_END = "</think>"
GIB = 2**30

# Qwen3.5-4B model card at the pinned revision ("Best Practices"); same values as experiments/m6.py.
SAMPLING_THINKING_GENERAL = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
}
SAMPLING_THINKING_CODING = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
}
SAMPLING_INSTRUCT_GENERAL = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
}
SAMPLING_SOURCE = "Qwen/Qwen3.5-4B model card @ 851bf6e8, Best Practices"

# M6.1: vLLM's profiled KV budget is unstable next to the Windows desktop; use a fixed size.
SUITE_ENGINE: dict[str, Any] = {
    "enable_prefix_caching": False,
    "kv_cache_memory_bytes": 2 * GIB,
    "max_num_seqs": 32,
    "max_num_batched_tokens": 2048,
}
PROMPT_ROOM = 2048


# Llama-3.2-3B-Instruct generation_config.json (Meta's values, mirrored by unsloth @ 006f5dcd): sampling on,
# temperature 0.6, top_p 0.9. Used by the M6 Llama pilot (prereg/M6-llama.yaml).
SAMPLING_LLAMA32 = {"temperature": 0.6, "top_p": 0.9}
SAMPLING_SOURCE_LLAMA32 = (
    "meta-llama/Llama-3.2-3B-Instruct generation_config.json (unsloth mirror @ 006f5dcd)"
)
# The Llama 3.x chat template writes today's date into the system header unless ``date_string`` is given; a fixed
# date keeps prompts identical across runs (the template's own fallback value).
LLAMA_DATE = "26 Jul 2024"

# gemma-2-2b-it ships no sampling values (its generation_config.json has none), so the gate-2 Gemma run uses the
# Llama material's values: both materials are then measured alike. The MergeBench experts differ in the eos ids
# their generation_config lists (the coding expert lacks <end_of_turn>, id 107), so the mode stops every model at
# <eos> (1) and <end_of_turn> (107) instead of relying on each model's file.
SAMPLING_GEMMA2 = {"temperature": 0.6, "top_p": 0.9, "stop_token_ids": [1, 107]}
SAMPLING_SOURCE_GEMMA2 = (
    "our choice (gemma-2-2b-it ships no sampling values): the Llama material's temperature 0.6 and top_p 0.9; "
    "every model stops at <eos> (1) and <end_of_turn> (107)"
)


@dataclass(frozen=True)
class Mode:
    name: str
    thinking: bool
    sampling: dict[str, Any]
    max_tokens: int
    sampling_source: str = SAMPLING_SOURCE
    template_kwargs: dict[str, Any] = field(default_factory=dict)


MODES = {
    m.name: m
    for m in (
        Mode("think-coding", True, dict(SAMPLING_THINKING_CODING), 32768),
        Mode("think-general", True, dict(SAMPLING_THINKING_GENERAL), 32768),
        Mode("nothink", False, dict(SAMPLING_INSTRUCT_GENERAL), 8192),
        Mode(
            "llama32-instruct",
            False,
            dict(SAMPLING_LLAMA32),
            4096,
            SAMPLING_SOURCE_LLAMA32,
            {"date_string": LLAMA_DATE},
        ),
        Mode("gemma2-it", False, dict(SAMPLING_GEMMA2), 4096, SAMPLING_SOURCE_GEMMA2),
    )
}


def get_mode(name: str) -> Mode:
    if name not in MODES:
        raise WwError(f"unknown mode {name!r}", fix=f"use one of: {', '.join(sorted(MODES))}")
    return MODES[name]


def answer_text(text: str, thinking: bool) -> tuple[str, bool]:
    """(text the grader sees, thinking block left open)."""
    if THINK_END in text:
        return text.split(THINK_END)[-1].strip(), False
    if thinking:
        return "", True
    return text, False


@dataclass(frozen=True)
class Task:
    name: str
    kind: str  # coding | guard
    source: str  # dataset name (data/sources.json) or asset name (bench/assets.json)
    source_kind: str  # dataset | asset
    grader: str
    default_mode: dict[str, str] = field(default_factory=dict)  # thinking -> mode name

    def describe(self) -> dict[str, Any]:
        return asdict(self)


TASKS = {
    t.name: t
    for t in (
        Task("lcb", "coding", "livecodebench", "dataset",
             "port of lcb_runner testing_util @ 28fef95 in the python-grader container (bench/lcb_grader.py)",
             {"on": "think-coding", "off": "nothink"}),
        Task("humanevalplus", "coding", "humanevalplus", "asset",
             "evalplus 0.3.1 sanitize + evaluate in its container; base and plus tests",
             {"on": "think-coding", "off": "nothink"}),
        Task("mbppplus", "coding", "mbppplus", "asset",
             "evalplus 0.3.1 sanitize + evaluate in its container; base and plus tests",
             {"on": "think-coding", "off": "nothink"}),
        Task("ifeval", "guard", "ifeval", "dataset",
             "google-research instruction_following_eval @ e6890f8 (vendored); prompt-level strict as `correct`",
             {"on": "think-general", "off": "nothink"}),
        Task("mmlu-pro", "guard", "mmlu-pro-test", "dataset",
             "MMLU-Pro evaluate_from_api extraction @ f418b11; no answer scores 0",
             {"on": "think-general", "off": "nothink"}),
        Task("gsm8k", "guard", "gsm8k-test", "dataset",
             "math-verify on the last \\boxed{} after </think> (exp8 rule, domains/math.py)",
             {"on": "think-general", "off": "nothink"}),
    )
}  # fmt: skip


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise WwError(f"unknown task {name!r}", fix=f"use one of: {', '.join(sorted(TASKS))}")
    return TASKS[name]


def load_task_items(settings: Any, task: Task) -> list[dict[str, Any]]:
    if task.source_kind == "dataset":
        from weightwright.data.fetch import load_items

        if task.name == "gsm8k":  # dev items come from the train split (bench/splits.py)
            return load_items(settings, "gsm8k-train") + load_items(settings, task.source)
        return load_items(settings, task.source)
    from weightwright.bench import evalplus
    from weightwright.bench.assets import asset_path

    return evalplus.load_items(asset_path(settings, task.source), task.name)


def messages(task: Task, item: dict[str, Any]) -> list[dict[str, str]]:
    if task.name == "lcb":
        from weightwright.bench import livecodebench

        return livecodebench.messages(item)
    if task.name in ("humanevalplus", "mbppplus"):
        from weightwright.bench import evalplus

        return evalplus.messages(item)
    if task.name == "mmlu-pro":
        from weightwright.bench import mmlupro

        return mmlupro.messages(item)
    if task.name == "gsm8k":
        return [{"role": "user", "content": mathd.user_message(item["question"])}]
    if task.name == "ifeval":
        return [{"role": "user", "content": item["question"]}]
    raise WwError(f"no prompt for task {task.name!r}")


def chat_prompt(tokenizer: Any, task: Task, item: dict[str, Any], mode: Mode) -> str:
    text = tokenizer.apply_chat_template(
        messages(task, item),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=mode.thinking,
        **mode.template_kwargs,
    )
    return strip_template_bos(tokenizer, text)


def strip_template_bos(tokenizer: Any, text: str) -> str:
    """Drop a BOS token the chat template wrote when the tokenizer adds one itself (Llama 3.x): vLLM encodes the
    prompt string with special tokens, so the prompt would start with two BOS tokens. Qwen templates write none."""
    bos = getattr(tokenizer, "bos_token", None)
    if not bos or not text.startswith(bos):
        return text
    ids = tokenizer("x").input_ids
    if ids and ids[0] == tokenizer.bos_token_id:
        return text[len(bos) :]
    return text


def task_job(
    task: Task,
    mode: Mode,
    tokenizer: Any,
    model_path: str | Path,
    items: list[dict[str, Any]],
    seed_indices: list[int],
    engine: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not seed_indices or len(set(seed_indices)) != len(seed_indices):
        raise WwError("seed_indices must be a non-empty list of distinct integers")
    job_items = [
        {
            "id": it["id"],
            "prompt": chat_prompt(tokenizer, task, it, mode),
            "seeds": [mathd.seed_of(it["id"], s) for s in seed_indices],
        }
        for it in items
    ]
    job = build_job(
        model_path,
        job_items,
        mode.sampling,
        mode.max_tokens,
        loop_mode="shadow",
        engine={**SUITE_ENGINE, **(engine or {})},
        max_model_len=mode.max_tokens + PROMPT_ROOM,
    )
    job.update(seed_indices=list(seed_indices), suite_task=task.name, mode=asdict(mode))
    return job


# ---- grading ----------------------------------------------------------------------------------------------------
def _base_row(r: dict[str, Any], seed_indices: list[int], mode: Mode) -> dict[str, Any]:
    text, think_open = answer_text(r["text"], mode.thinking)
    return {
        "id": r["id"],
        "slot": r["sample"],
        "seed_index": seed_indices[r["sample"]],
        "seed": r["seed"],
        "n_tokens": r["n_tokens"],
        "finish": r["finish"],
        "cut": r["finish"] == "length" or r["n_tokens"] >= mode.max_tokens,
        "think_open": think_open,
        "loop_fired_at_tokens": r.get("loop_fired_at_tokens"),
        "answer_chars": len(text),
        "_answer": text,
    }


def grade_rows(
    task: Task,
    mode: Mode,
    rows: list[dict[str, Any]],
    items: list[dict[str, Any]],
    seed_indices: list[int],
    work: Path,
    settings: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Grade raw answers. Returns graded rows (sorted by id, slot) and grader info for the manifest."""
    by_id = {it["id"]: it for it in items}
    base = [_base_row(r, seed_indices, mode) for r in sorted(rows, key=lambda r: (r["id"], r["sample"]))]
    for b in base:
        if b["id"] not in by_id:
            raise WwError(f"answer for unknown item {b['id']}")
    info: dict[str, Any] = {"grader": task.grader}
    if task.name == "ifeval":
        from weightwright.bench import ifeval
        from weightwright.bench.assets import nltk_data_dir

        if settings is not None:
            ifeval.use_nltk_data(nltk_data_dir(settings))
        for b in base:
            b.update(ifeval.grade(b["_answer"], by_id[b["id"]]))
        info["upstream"] = ifeval.UPSTREAM
    elif task.name == "mmlu-pro":
        from weightwright.bench import mmlupro

        for b in base:
            b.update(mmlupro.grade(b["_answer"], by_id[b["id"]]))
        info["upstream_commit"] = mmlupro.UPSTREAM_COMMIT
    elif task.name == "gsm8k":
        for b in base:
            pred = mathd.extract_answer(b["_answer"])
            b.update(pred=pred, correct=mathd.is_correct(pred, by_id[b["id"]]["answer"]))
    elif task.name == "lcb":
        from weightwright.bench import livecodebench
        from weightwright.bench.assets import image
        from weightwright.data.fetch import dataset_dir

        jobs = []
        for b in base:
            code = livecodebench.extract_code(b["_answer"])
            b["code_chars"] = len(code)
            jobs.append({"id": b["id"], "sample": b["slot"], "code": code})
        livecodebench.prepare_grading(work, jobs, by_id, dataset_dir(settings, task.source))
        results, summary = livecodebench.run_grading(work, image("python-grader"))
        res = {(r["id"], r["sample"]): r for r in results}
        for b in base:
            r = res[(b["id"], b["slot"])]
            b.update(
                correct=bool(r["passed"]),
                error_code=(r["metadata"] or {}).get("error_code"),
                tests_run=len(r["results"]),
                n_tests=r["n_tests"],
                grade_seconds=r["seconds"],
            )
        info.update(summary)
    elif task.name in ("humanevalplus", "mbppplus"):
        from weightwright.bench import evalplus
        from weightwright.bench.assets import image

        answers = [{"id": b["id"], "sample": b["slot"], "text": b["_answer"]} for b in base]
        evalplus.prepare_grading(work, task.name, evalplus.release_files(settings), answers)
        slots = sorted({b["slot"] for b in base})
        out = evalplus.run_grading(work, task.name, image("evalplus"), slots)
        per = evalplus.per_answer(out["results"], task.name, {(b["id"], b["slot"]) for b in base})
        for b in base:
            p = per[(b["id"], b["slot"])]
            b.update(correct=p["plus_pass"], **p)
        info.update({k: v for k, v in out.items() if k != "results"})
    else:
        raise WwError(f"no grader for task {task.name!r}")
    for b in base:
        b.pop("_answer")
    return base, info


def summarize(task: Task, graded: list[dict[str, Any]]) -> dict[str, Any]:
    tokens = sorted(g["n_tokens"] for g in graded)

    def q(p: float) -> int | None:
        return tokens[min(len(tokens) - 1, int(p * len(tokens)))] if tokens else None

    out: dict[str, Any] = {
        "answers": len(graded),
        "accuracy": clustered_mean(graded, "correct"),
        "cut_share": clustered_mean(graded, "cut"),
        "think_open_share": clustered_mean(graded, "think_open"),
        "tokens": {
            "mean": statistics.fmean(tokens) if tokens else None,
            "median": q(0.5),
            "p90": q(0.9),
            "p99": q(0.99),
            "max": tokens[-1] if tokens else None,
            "total": sum(tokens),
        },
    }
    if task.name == "ifeval":
        from weightwright.bench import ifeval

        out["ifeval"] = ifeval.summarize(graded)
    if task.name == "mmlu-pro":
        out["no_answer_share"] = clustered_mean(graded, "no_answer")
        out["pattern3_share"] = sum(g["pattern"] == 3 for g in graded) / len(graded) if graded else None
    if task.name in ("humanevalplus", "mbppplus"):
        out["base_accuracy"] = clustered_mean(graded, "base_pass")
    if task.name == "lcb":
        out["empty_code_share"] = sum(g["code_chars"] == 0 for g in graded) / len(graded) if graded else None
    return out


def evaluate_task(
    run: RunDir,
    name: str,
    task: Task,
    mode: Mode,
    tokenizer: Any,
    model_path: str | Path,
    items: list[dict[str, Any]],
    seed_indices: list[int],
    settings: Any,
    engine: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate, grade and record one task in ``run``: ``outputs/<name>_graded.jsonl`` plus grading files."""
    job = task_job(task, mode, tokenizer, model_path, items, seed_indices, engine)
    run_generation(run, name, job)
    rows = read_rows(run, name)
    expected = len(items) * len(seed_indices)
    if len(rows) != expected:
        raise WwError(f"evaluation {name}: {len(rows)} answers, expected {expected}")
    work = run.path / "grading" / name
    work.mkdir(parents=True, exist_ok=True)
    run.log("grading_started", name=name, task=task.name, answers=len(rows))
    graded, info = grade_rows(task, mode, rows, items, seed_indices, work, settings)
    rel = f"outputs/{name}_graded.jsonl"
    if (run.path / rel).exists():
        raise WwError(f"{rel} already exists in run {run.run_id}")
    for g in graded:
        run.append_jsonl(rel, g)
    run.record_file(rel)
    run.write_json(f"grading/{name}.info.json", info)
    for p in sorted(work.rglob("*")):
        rel_p = p.relative_to(work)
        if (
            p.is_file() and rel_p.parts[0] != "in"
        ):  # inputs are rebuilt from the job; tests are hashed in the dataset
            run.record_file(p.relative_to(run.path).as_posix())
    run.log("grading_finished", name=name, task=task.name)
    return graded, info
