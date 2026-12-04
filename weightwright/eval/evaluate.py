"""Evaluate a model version on a set of items with k samples each.

``evaluate`` writes the job, runs the vLLM worker, grades every answer with the domain pack and records the graded
rows in the run (``outputs/<name>_graded.jsonl``). Each graded row carries:
- ``slot``: the sample position 0..k-1 within this evaluation; two evaluations are paired on (item, slot);
- ``seed_index`` and ``seed``: the answer's seed is ``seed_of(item_id, seed_index)``, so one answer can be
  reproduced alone. Two evaluations with the same seed indices use the same seeds (common random numbers);
  an A/A noise run uses different ones.

``evaluate_sealed`` is the only way to evaluate a sealed split: it opens the split through
``SplitSet.unseal``, which records the opening in the run's event log.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from weightwright.data.splits import SplitSet
from weightwright.domains import math as mathd
from weightwright.domains.pack import DomainPack
from weightwright.errors import WwError
from weightwright.eval.stats import clustered_mean
from weightwright.provenance.run import RunDir
from weightwright.runtime.generate import build_job, read_rows, run_generation

DEFAULT_EVAL_ENGINE = {"max_num_seqs": 128, "gpu_memory_utilization": 0.85}


def eval_job(
    pack: DomainPack,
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
            "prompt": pack.chat_prompt(tokenizer, it["question"]),
            "seeds": [mathd.seed_of(it["id"], s) for s in seed_indices],
        }
        for it in items
    ]
    job = build_job(
        model_path,
        job_items,
        pack.sampling,
        pack.max_tokens,
        loop_mode=pack.loop_mode,
        engine={**DEFAULT_EVAL_ENGINE, **(engine or {})},
        max_model_len=pack.max_tokens + 1024,
    )
    job["loop_check_every_chars"] = int(pack.loop_rule["check_every_chars"])
    job["seed_indices"] = list(seed_indices)
    job["pack"] = pack.name
    return job


def grade_rows(
    pack: DomainPack, rows: list[dict[str, Any]], gold: dict[str, str | None], seed_indices: list[int]
) -> list[dict[str, Any]]:
    out = []
    for r in sorted(rows, key=lambda r: (r["id"], r["sample"])):
        if r["id"] not in gold:
            raise WwError(f"answer for unknown item {r['id']}")
        out.append(
            {
                "id": r["id"],
                "slot": r["sample"],
                "seed_index": seed_indices[r["sample"]],
                "seed": r["seed"],
                "n_tokens": r["n_tokens"],
                "finish": r["finish"],
                "loop_fired_at_tokens": r.get("loop_fired_at_tokens"),
                **pack.grade(r["text"], gold[r["id"]], r["finish"], r["n_tokens"]),
            }
        )
    return out


def evaluate(
    run: RunDir,
    name: str,
    pack: DomainPack,
    tokenizer: Any,
    model_path: str | Path,
    items: list[dict[str, Any]],
    seed_indices: list[int],
    engine: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate k = len(seed_indices) answers per item, grade them and record the graded rows."""
    job = eval_job(pack, tokenizer, model_path, items, seed_indices, engine)
    run_generation(run, name, job)
    rows = read_rows(run, name)
    expected = len(items) * len(seed_indices)
    if len(rows) != expected:
        raise WwError(f"evaluation {name}: {len(rows)} answers, expected {expected}")
    graded = grade_rows(pack, rows, {it["id"]: it["answer"] for it in items}, seed_indices)
    rel = f"outputs/{name}_graded.jsonl"
    if (run.path / rel).exists():
        raise WwError(f"{rel} already exists in run {run.run_id}")
    for g in graded:
        run.append_jsonl(rel, g)
    run.record_file(rel)
    return graded


def evaluate_sealed(
    run: RunDir,
    name: str,
    splits: SplitSet,
    split: str,
    reason: str,
    pack: DomainPack,
    tokenizer: Any,
    model_path: str | Path,
    items_by_id: dict[str, dict[str, Any]],
    seed_indices: list[int],
    engine: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate a sealed split. The opening is logged before any answer is generated."""
    ids = splits.unseal(split, run.events, reason=reason)
    return evaluate(
        run, name, pack, tokenizer, model_path, [items_by_id[i] for i in ids], seed_indices, engine
    )


def _share(rows: list[dict], key: str) -> float | None:
    return sum(bool(r[key]) for r in rows) / len(rows) if rows else None


def summarize(graded: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy (per-item mean, SE over items), obstacle shares, length and format statistics."""
    finished = [g for g in graded if not g["cut"]]
    tokens = sorted(g["n_tokens"] for g in graded)

    def q(p: float) -> int | None:
        return tokens[min(len(tokens) - 1, int(p * len(tokens)))] if tokens else None

    return {
        "answers": len(graded),
        "accuracy": clustered_mean(graded, "correct"),
        "cut_share": clustered_mean(graded, "cut"),
        "loop_end_share": clustered_mean(graded, "loop_end"),
        "accuracy_finished_answers": _share(finished, "correct"),
        "finished_answers": len(finished),
        "tokens": {
            "mean": statistics.fmean(tokens) if tokens else None,
            "median": q(0.5),
            "p90": q(0.9),
            "p99": q(0.99),
            "max": tokens[-1] if tokens else None,
            "total": sum(tokens),
        },
        "format": {
            "empty": _share(graded, "empty"),
            "no_boxed_finished": _share([{"x": g["n_boxed"] == 0} for g in finished], "x"),
            "multi_boxed": _share([{"x": g["n_boxed"] > 1} for g in graded], "x"),
            "boxed_disagree": _share(graded, "boxed_disagree"),
            "unparsed": _share(graded, "unparsed"),
            "not_plain_number": _share(graded, "not_plain_number"),
            "short_under_50_chars": _share([{"x": g["n_chars"] < 50} for g in graded], "x"),
        },
    }
