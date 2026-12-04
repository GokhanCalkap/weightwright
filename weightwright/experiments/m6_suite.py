"""M6.2 suite smoke (development run, never evidence): the whole evaluation suite on a few dev items of Qwen3.5-4B.

For every task (LiveCodeBench, HumanEval+, MBPP+, IFEval, MMLU-Pro, GSM8K) and both modes (thinking off, then on):
``SMOKE_ITEMS`` items from the task's **dev** split (sealed parts are never read), one sample each, generated with the
suite engine settings (M6.1) and graded by the suite graders (coding graders in their Docker sandboxes).

Measured: answer lengths, cut and open-thinking shares, generation and grading time, a rough accuracy (labelled dev,
n is small). From these, an **estimate** of GPU hours per model for the proposed full suite (dev and sealed sizes in
``bench/splits.py``) in each mode; the E4 time budget and the thinking-mode decision (M6.3) use it.
"""

from __future__ import annotations

import time
from typing import Any

from weightwright.bench import splits as suite_splits
from weightwright.bench import tasks as suite
from weightwright.config.settings import Settings
from weightwright.data.splits import hash_order
from weightwright.experiments.common import BF16, NO_AUTH, NO_TEACHER, model_section, write_report
from weightwright.provenance.hashing import sha256_ids
from weightwright.provenance.run import RunDir

MODEL_ID = "qwen3.5-4b"
SMOKE_ITEMS = 40
SMOKE_SEED = "m6-suite-smoke"
ORDER = ["gsm8k", "ifeval", "mmlu-pro", "humanevalplus", "mbppplus", "lcb"]
# Items per model in the proposed full suite (one sample each), for the time estimate.
FULL_SIZES = {
    "lcb": 1055,
    "humanevalplus": 164,
    "mbppplus": 378,
    "ifeval": 541,
    "mmlu-pro": 2000,
    "gsm8k": 1819,
}


def smoke_items(task: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``SMOKE_ITEMS`` dev items, by hash order (never a sealed part)."""
    ss = suite_splits.load(task)
    dev = ss.ids("dev")
    by_id = {it["id"]: it for it in items}
    return [by_id[i] for i in hash_order(dev, f"{SMOKE_SEED}:{task}")[:SMOKE_ITEMS]]


def run_suite_smoke(settings: Settings) -> tuple[RunDir, dict]:
    from transformers import AutoTokenizer

    from weightwright.campaign.state import gpu_lock
    from weightwright.experiments.m6 import _gpu_memory, gpu_util_from_free
    from weightwright.sysinfo import memory_snapshot

    model = model_section(settings, MODEL_ID)
    chosen = {t: smoke_items(t, suite.load_task_items(settings, suite.get_task(t))) for t in ORDER}
    settings.ensure()
    used_mib, total_mib = _gpu_memory()
    util = gpu_util_from_free(used_mib, total_mib)
    engine = {"gpu_memory_utilization": util}
    run = RunDir.create(
        settings.runs_dir,
        kind="m6-suite-smoke",
        phase="dev",
        model=model,
        datasets=[
            {
                "task": t,
                "source": suite.get_task(t).source,
                "split": "dev",
                "split_sha256": suite_splits.load(t).hashes()["dev"],
                "selected_ids": [it["id"] for it in its],
                "selected_ids_sha256": sha256_ids([it["id"] for it in its]),
            }
            for t, its in chosen.items()
        ],
        seeds=[{"rule": "seed_of(item_id, 0)"}],
        sampling={m.name: m.sampling for m in suite.MODES.values()},
        budgets={
            "smoke_items": SMOKE_ITEMS,
            "engine": {**suite.SUITE_ENGINE, **engine},
            "gpu_used_by_others_mib": used_mib,
        },
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    with gpu_lock(settings, f"m6-suite-smoke {run.run_id}"), run.failure_guard():
        run.log("resources", at="start", **memory_snapshot())
        tok = AutoTokenizer.from_pretrained(model["path"], local_files_only=True)
        out: dict[str, Any] = {}
        for thinking in ("off", "on"):
            for t in ORDER:
                task = suite.get_task(t)
                mode = suite.get_mode(task.default_mode[thinking])
                name = f"{t}_{thinking}"
                t0 = time.monotonic()
                graded, _ = suite.evaluate_task(
                    run, name, task, mode, tok, model["path"], chosen[t], [0], settings, engine
                )
                wall = time.monotonic() - t0
                gen = run.read_json(f"outputs/{name}.jsonl.summary.json")
                out[name] = {
                    "task": t,
                    "mode": mode.name,
                    "summary": suite.summarize(task, graded),
                    "generation_s": gen["generation_s"],
                    "engine_init_s": gen["engine_init_s"],
                    "generated_tokens_per_s": gen["generated_tokens_per_s"],
                    "grading_s": round(wall - gen["generation_s"] - gen["engine_init_s"], 1),
                    "wall_s": round(wall, 1),
                }
                run.log("resources", at=f"after {name}", **memory_snapshot())
        results = {"experiment": "M6.2 suite smoke (dev)", "tasks": out, "estimate": estimate(out)}
        write_report(run, "M6.2 suite smoke: Qwen3.5-4B, dev items (development run, not evidence)", results,
                     _report_lines(results))  # fmt: skip
        run.finalize()
        return run, results


def estimate(out: dict[str, Any]) -> dict[str, Any]:
    """[est] GPU hours per model for the full proposed suite, one sample per item: generation seconds per item in the
    smoke times the full item count (the smoke's concurrency is close to the full run's for 40 of 32-seq batches;
    long tails make this a rough figure)."""
    est: dict[str, Any] = {}
    for thinking in ("off", "on"):
        hours, per_task = 0.0, {}
        for t, n_full in FULL_SIZES.items():
            r = out.get(f"{t}_{thinking}")
            if not r:
                continue
            n = r["summary"]["answers"]
            sec = r["generation_s"] / max(1, n) * n_full
            per_task[t] = round(sec / 3600, 2)
            hours += sec / 3600
        est[thinking] = {"gpu_hours_per_model_one_sample": round(hours, 1), "per_task_hours": per_task}
    est["label"] = "estimate from a 40-item smoke; not a measurement of the full suite"
    return est


def _report_lines(r: dict) -> list[str]:
    lines = ["## Per task and mode (dev items, 1 sample; accuracy is noisy at this n)", ""]
    lines += ["| task | mode | n | accuracy | cut | think open | mean tok | p90 | max | gen s | grade s |"]
    lines += ["|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in r["tasks"].values():
        s = x["summary"]
        lines.append(
            f"| {x['task']} | {x['mode']} | {s['answers']} | {s['accuracy']['mean']:.3f} "
            f"| {s['cut_share']['mean']:.3f} "
            f"| {s['think_open_share']['mean']:.3f} | {s['tokens']['mean']:.0f} | {s['tokens']['p90']} "
            f"| {s['tokens']['max']} | {x['generation_s']} | {x['grading_s']} |"
        )
    e = r["estimate"]
    lines += ["", "## Estimate: GPU hours per model, full suite, one sample per item [est]", ""]
    for k in ("off", "on"):
        lines.append(f"- thinking {k}: {e[k]['gpu_hours_per_model_one_sample']} h ({e[k]['per_task_hours']})")
    return lines
