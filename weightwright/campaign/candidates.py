"""Candidate edits of a round (steps R5, R6).

A candidate comes from an edit program (the editor's, or one written by an automatic arm). Besides ``READS``,
``ARTIFACTS`` and ``def edit(api)`` (see ``edits/program.py``), the program declares, as literals:

    NAME = "short-name"
    MODE = "pure"              # "pure" (no fitting to data) or "assisted" (closed-form fits allowed)
    RATIONALE = \"\"\"why this edit should help, and what it is expected to change\"\"\"
    LIFTED = {}                # optional: {"frozen:embeddings": "why lifting this default is needed"}

The candidate is realized on the CPU against the current version and stored in ``candidates/rN-cK/``.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from weightwright.edits.patch import Intent, Patch, RealizedDiff
from weightwright.edits.stack import _load_intents, _load_realized, _save_intents, _save_realized
from weightwright.errors import WwError
from weightwright.provenance.hashing import sha256_file

EDITOR_MODES = ("pure", "assisted")
HEADER = ("NAME", "MODE", "RATIONALE", "LIFTED")


def program_header(source: str) -> dict[str, Any]:
    tree = ast.parse(source)
    found: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in HEADER:
                try:
                    found[key] = ast.literal_eval(node.value)
                except ValueError as exc:
                    raise WwError(f"{key} must be a literal") from exc
    for key in ("NAME", "MODE", "RATIONALE"):
        if not isinstance(found.get(key), str) or not found[key].strip():
            raise WwError(f'the edit program must set {key} = "..." (a non-empty string literal)')
    if found["MODE"] not in EDITOR_MODES:
        raise WwError(f"MODE must be one of {EDITOR_MODES}")
    lifted = found.get("LIFTED", {}) or {}
    if not isinstance(lifted, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in lifted.items()
    ):
        raise WwError("LIFTED must be a dict of rule name -> written rationale")
    return {
        "name": found["NAME"].strip(),
        "mode": found["MODE"],
        "rationale": found["RATIONALE"].strip(),
        "lifted": lifted,
    }


def candidate_dir(run_path: Path, cid: str) -> Path:
    return run_path / "candidates" / cid


def save_candidate(
    run: Any,
    cid: str,
    meta: dict[str, Any],
    patch: Patch,
    diffs: list[RealizedDiff],
    source: str | None,
) -> dict[str, Any]:
    """Write the candidate's files through the run (each write is logged)."""
    d = candidate_dir(run.path, cid)
    d.mkdir(parents=True, exist_ok=False)
    rel = f"candidates/{cid}"
    _save_intents(d / "intent.safetensors", patch.intents)
    _save_realized(d / "realized.safetensors", diffs)
    run.record_file(f"{rel}/intent.safetensors")
    run.record_file(f"{rel}/realized.safetensors")
    if source is not None:
        run.write_text(f"{rel}/program.py", source)
    stats = [x.stats() for x in diffs]
    record = {
        "id": cid,
        **meta,
        "intents": [{"tensor": i.tensor, "kind": i.kind, "rank": i.rank()} for i in patch.intents],
        "size": {
            "tensors": len(diffs),
            "weights_changed": sum(s["n_changed"] for s in stats),
            "delta_frobenius": float(sum(s["delta_frobenius"] ** 2 for s in stats) ** 0.5),
            "per_tensor": stats,
        },
        "files": {
            "intent.safetensors": sha256_file(d / "intent.safetensors"),
            "realized.safetensors": sha256_file(d / "realized.safetensors"),
        },
        "status": "realized",
    }
    run.write_json(f"{rel}/candidate.json", record)
    return record


def load_candidate(run_path: Path, cid: str) -> tuple[dict[str, Any], Patch, list[RealizedDiff], str | None]:
    d = candidate_dir(run_path, cid)
    if not (d / "candidate.json").is_file():
        raise WwError(f"no candidate {cid!r}")
    record = json.loads((d / "candidate.json").read_text(encoding="utf-8"))
    for fname, digest in record["files"].items():
        if sha256_file(d / fname) != digest:
            raise WwError(f"candidate {cid}: {fname} changed after it was stored")
    intents: list[Intent] = _load_intents(d / "intent.safetensors")
    diffs = _load_realized(d / "realized.safetensors")
    source = (d / "program.py").read_text(encoding="utf-8") if (d / "program.py").is_file() else None
    return record, Patch(intents), diffs, source


def update_candidate(run: Any, cid: str, **fields: Any) -> dict[str, Any]:
    rel = f"candidates/{cid}/candidate.json"
    record = run.read_json(rel)
    record.update(fields)
    run.write_json(rel, record)
    return record
