"""Parent side of generation: write the job into the run, run the vLLM worker process, record its outputs.

Everything ends up in the run folder:
- ``prompts/<name>.job.json``: the exact job (model path, engine args, sampling, every prompt and seed);
- ``outputs/<name>.jsonl``: one row per answer (text, tokens, finish reason, loop position, timing);
- ``outputs/<name>.jsonl.summary.json``: throughput and counts;
- ``logs/<name>.log``: the worker's stdout and stderr.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from weightwright.errors import WwError
from weightwright.provenance.run import RunDir

# Engine defaults for a 12 GB GPU and Qwen3.5 small models. Every value is recorded in the job file.
DEFAULT_ENGINE: dict[str, Any] = {
    "dtype": "bfloat16",
    "language_model_only": True,
    "gpu_memory_utilization": 0.85,
    "max_num_seqs": 64,
    "enable_prefix_caching": True,
    "seed": 0,
}


def build_job(
    model_dir: str | Path,
    items: list[dict[str, Any]],
    sampling: dict[str, Any],
    max_tokens: int,
    loop_mode: str = "off",
    engine: dict[str, Any] | None = None,
    max_model_len: int | None = None,
    save_token_ids: bool = False,
) -> dict[str, Any]:
    """``items``: dicts with ``id``, ``prompt`` (final prompt string) and ``seeds`` (one seed per sample)."""
    for it in items:
        if not it.get("seeds"):
            raise WwError(f"item {it.get('id')} has no seeds")
    eng = {**DEFAULT_ENGINE, **(engine or {})}
    eng.setdefault("max_model_len", max_model_len or (max_tokens + 2048))
    return {
        "model": str(model_dir),
        "engine": eng,
        "sampling": dict(sampling),
        "max_tokens": int(max_tokens),
        "loop_mode": loop_mode,
        "save_token_ids": save_token_ids,
        "items": items,
    }


def run_generation(run: RunDir, name: str, job: dict[str, Any], python: str | None = None) -> dict[str, Any]:
    """Run one vLLM worker job inside ``run``. Returns the worker summary. Generation jobs resume if outputs
    already exist."""
    job_rel = f"prompts/{name}.job.json"
    out_rel = f"outputs/{name}.jsonl"
    log_rel = f"logs/{name}.log"
    job_path = run.path / job_rel
    if job_path.exists():
        if json.loads(job_path.read_text(encoding="utf-8")) != json.loads(json.dumps(job)):
            raise WwError(f"job {name} already exists in run {run.run_id} with different content")
    else:
        run.write_json(job_rel, job)
    out_path = run.path / out_rel
    log_path = run.path / log_rel
    log_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_requests = sum(len(i.get("seeds", [None])) for i in job["items"])
    run.log("worker_started", name=name, task=job.get("task", "generate"), n_requests=n_requests)
    env = {**os.environ, "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_OFFLINE": "1"}
    with open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.run(
            [
                python or sys.executable,
                "-m",
                "weightwright.runtime.vllm_worker",
                str(job_path),
                str(out_path),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
    summary_path = Path(str(out_path) + ".summary.json")
    if proc.returncode != 0 or not summary_path.exists():
        run.log("worker_failed", name=name, returncode=proc.returncode)
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
        raise WwError(
            f"generation job {name} failed (exit {proc.returncode}); log tail:\n{tail}",
            fix=f"read {log_path}; rerun to resume (finished answers are kept)",
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for rel in (out_rel, out_rel + ".summary.json", log_rel):
        run.record_file(rel)
    run.log("worker_finished", name=name, summary=summary)
    return summary


def read_rows(run: RunDir, name: str) -> list[dict[str, Any]]:
    path = run.path / f"outputs/{name}.jsonl"
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
