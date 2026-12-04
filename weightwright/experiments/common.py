"""Shared helpers for Phase A experiments: run setup with a locked pre-registration, manifest sections, item
selection, simple statistics and report writing."""

from __future__ import annotations

import math
import statistics
from typing import Any

from weightwright.config.settings import Settings
from weightwright.data.fetch import load_record
from weightwright.data.splits import hash_order
from weightwright.models.fetch import load_model_record
from weightwright.models.registry import get_model
from weightwright.provenance.hashing import sha256_ids
from weightwright.provenance.run import RunDir

MODEL_ID = "qwen3.5-0.8b"


def mean_se(values: list[float]) -> dict[str, float | int]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "se": float("nan")}
    mean = sum(values) / n
    se = statistics.stdev(values) / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "se": se}


def num(expr: str) -> float:
    return float(str(expr).replace("<=", "").replace(">=", "").strip())


def select(items: list[dict], n: int, seed: str) -> list[dict]:
    by_id = {it["id"]: it for it in items}
    return [by_id[i] for i in hash_order(list(by_id), seed)[:n]]


def phase_a_run(settings: Settings, kind: str, prereg: dict, **sections: Any) -> RunDir:
    settings.ensure()
    run = RunDir.create(settings.runs_dir, kind=kind, phase="A", deep_env=True, **sections)
    run.write_json("prereg.json", {k: prereg[k] for k in ("name", "path", "sha256", "commit")})
    run.write_text("prereg.yaml", prereg["text"])
    run.log("prereg_locked", **{k: prereg[k] for k in ("name", "path", "sha256", "commit")})
    return run


def model_section(settings: Settings, model_id: str = MODEL_ID) -> dict:
    e = get_model(model_id)
    rec = load_model_record(settings, model_id)
    return {
        "id": model_id,
        "repo_id": e.repo_id,
        "revision": e.revision,
        "licence": e.licence,
        "path": rec["path"],
        "files": rec["files"],
    }


def dataset_section(settings: Settings, name: str, ids: list[str]) -> dict:
    rec = load_record(settings, name)
    return {
        "name": name,
        "source": rec["source"],
        "items_sha256": rec["items_sha256"],
        "selected_ids": ids,
        "selected_ids_sha256": sha256_ids(ids),
    }


NO_TEACHER = [{"type": "none", "reason": "M2 uses dataset text only; no teacher model is called"}]
NO_AUTH = [{"type": "none_needed", "reason": "no gated provider is used"}]
BF16 = {"format": "bf16", "note": "original checkpoint, no quantization"}


def write_report(run: RunDir, title: str, results: dict, lines: list[str]) -> None:
    run.write_json("results.json", results)
    body = [f"# {title}", "", f"Run `{run.run_id}`. Every number below is read from `results.json`.", ""]
    body += lines
    body += [
        "",
        "Reproduce: see `prereg.yaml` and the job files in `prompts/`; check with `ww verify "
        + run.run_id
        + "`.",
    ]
    run.write_text("report.md", "\n".join(body) + "\n")
