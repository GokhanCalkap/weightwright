"""The proof pack (D36): small per-run records copied into the repo under ``proof/``.

For each finished Phase A run, ``proof/<run_id>/`` holds the files that state what was planned and what came
out: the pre-registration, the manifest, ``results.json``, the report, the event log and ``checksums.sha256``.
Large raw files (answers, activations, patches) stay in the data directory; ``checksums.sha256`` still lists
their SHA-256, so they can be checked when they are published.

``proof/index.json`` lists every run with its fingerprint (the SHA-256 of ``checksums.sha256``).
``verify_proof`` checks, without the data directory, that every copied file matches the hash the run recorded
at finalize, and that each run's checksums file matches its fingerprint.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from weightwright.errors import IntegrityError, WwError
from weightwright.provenance.hashing import sha256_file
from weightwright.provenance.run import CHECKSUMS, parse_checksums, verify_run

PROOF_FILES = (
    "prereg.yaml",
    "prereg.json",
    "manifest.json",
    "results.json",
    "report.md",
    "events.log",
    CHECKSUMS,
)
INDEX = "index.json"
INDEX_SCHEMA = 1


def _read_index(proof_root: Path) -> dict[str, Any]:
    path = proof_root / INDEX
    if not path.is_file():
        return {"schema": INDEX_SCHEMA, "runs": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_index(proof_root: Path, index: dict[str, Any]) -> None:
    text = json.dumps(index, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (proof_root / INDEX).write_text(text, encoding="utf-8", newline="\n")


def _status_and_outcome(run_path: Path) -> tuple[str, str]:
    """(run status, experiment outcome). A run can finish and still record a failed test (A2 v1)."""
    results = run_path / "results.json"
    data = json.loads(results.read_text(encoding="utf-8")) if results.is_file() else {}
    if data.get("status") == "failed":
        return "failed", "no result: the run stopped on an error"
    verdict = data.get("verdict")
    if isinstance(verdict, dict) and "passed" in verdict:
        return "finished", "pass" if verdict["passed"] else "fail"
    if "a2_passed" in data:
        return "finished", "pass" if data["a2_passed"] else "fail"
    if "symptom_reproduced" in data:
        return "finished", "reproduced" if data["symptom_reproduced"] else "not reproduced"
    checks = data.get("harness_checks")
    if isinstance(checks, dict):
        ok = all(v is not False for v in checks.values())
        return "finished", "measurement; harness checks " + ("all ok" if ok else "flagged (see report)")
    return "finished", "measurement (no pass/fail rule)"


def add_run(run_path: str | Path, proof_root: str | Path) -> dict[str, Any]:
    """Copy a verified, finalized Phase A run's small files into the proof pack and index it."""
    run_path, proof_root = Path(run_path), Path(proof_root)
    rep = verify_run(run_path)
    if not rep.ok:
        raise IntegrityError(
            f"run {rep.run_id} does not verify: {'; '.join(rep.problems)}",
            fix="only verified runs go into the proof pack",
        )
    manifest = json.loads((run_path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("phase") != "A":
        raise WwError(f"run {rep.run_id} is not a Phase A run", fix="the proof pack holds Phase A runs only")
    listed = parse_checksums((run_path / CHECKSUMS).read_text(encoding="utf-8"))
    dest = proof_root / rep.run_id
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in PROOF_FILES:
        src = run_path / name
        if src.is_file():
            shutil.copyfile(src, dest / name)
            copied.append(name)
    prereg = {}
    if (run_path / "prereg.json").is_file():
        prereg = json.loads((run_path / "prereg.json").read_text(encoding="utf-8"))
    status, outcome = _status_and_outcome(run_path)
    entry = {
        "kind": manifest.get("kind"),
        "created": manifest.get("created"),
        "status": status,
        "outcome": outcome,
        "fingerprint": rep.fingerprint,
        "prereg": {k: prereg.get(k) for k in ("name", "path", "sha256", "commit")} if prereg else None,
        "files_in_pack": copied,
        "files_in_data_dir": sorted(set(listed) - set(copied)),
    }
    proof_root.mkdir(parents=True, exist_ok=True)
    index = _read_index(proof_root)
    index["runs"][rep.run_id] = entry
    _write_index(proof_root, index)
    return {"run_id": rep.run_id, **entry}


@dataclass
class ProofReport:
    ok: bool = True
    runs_checked: int = 0
    problems: list[str] = field(default_factory=list)


def verify_proof(proof_root: str | Path) -> ProofReport:
    proof_root = Path(proof_root)
    rep = ProofReport()
    index = _read_index(proof_root)
    for run_id, entry in sorted(index["runs"].items()):
        rep.runs_checked += 1
        d = proof_root / run_id
        checks = d / CHECKSUMS
        if not checks.is_file():
            rep.problems.append(f"{run_id}: {CHECKSUMS} is missing")
            continue
        if sha256_file(checks) != entry["fingerprint"]:
            rep.problems.append(f"{run_id}: {CHECKSUMS} does not match the fingerprint in {INDEX}")
        listed = parse_checksums(checks.read_text(encoding="utf-8"))
        for name in entry["files_in_pack"]:
            if name == CHECKSUMS:
                continue
            f = d / name
            if not f.is_file():
                rep.problems.append(f"{run_id}: missing {name}")
            elif listed.get(name) != sha256_file(f):
                rep.problems.append(f"{run_id}: {name} does not match the run's recorded hash")
        for f in sorted(p for p in d.rglob("*") if p.is_file()):
            if f.relative_to(d).as_posix() not in entry["files_in_pack"]:
                rep.problems.append(f"{run_id}: extra file {f.relative_to(d).as_posix()}")
    for d in sorted(p for p in proof_root.iterdir() if p.is_dir()) if proof_root.is_dir() else []:
        if d.name not in index["runs"]:
            rep.problems.append(f"{d.name}: folder not listed in {INDEX}")
    rep.ok = not rep.problems
    return rep
