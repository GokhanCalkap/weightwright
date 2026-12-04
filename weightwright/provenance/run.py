"""Run folders: create, record, finalize and verify (``docs/PLAN.md`` §3).

A run folder lives in ``<data_dir>/runs/<run_id>/``. While the run is open, files are written through
``RunDir`` so every write is logged in the hash-chained ``events.log``. ``finalize`` writes
``checksums.sha256`` (in ``sha256sum`` format) over every file, after which the run is read-only.
``verify_run`` re-checks every hash, looks for missing or extra files and checks the event chain.

The SHA-256 of ``checksums.sha256`` is the run's **fingerprint**: citing it pins the whole record.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import re
import secrets
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from weightwright.errors import IntegrityError, WwError
from weightwright.provenance.events import EventLog, verify_chain
from weightwright.provenance.hashing import sha256_bytes, sha256_file
from weightwright.provenance.manifest import build_manifest, missing_sections

MANIFEST = "manifest.json"
EVENTS = "events.log"
CHECKSUMS = "checksums.sha256"
REQUIRED = (MANIFEST, EVENTS)

_RUN_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[a-z0-9][a-z0-9-]*-[0-9a-f]{6}$")
_KIND_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
_CHECKSUM_LINE_RE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")


def new_run_id(kind: str) -> str:
    if not _KIND_RE.match(kind):
        raise WwError(f"invalid run kind {kind!r}", fix="use lowercase letters, digits and dashes")
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{kind}-{secrets.token_hex(3)}"


def _dump_json(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n").encode("utf-8")


class RunDir:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.events = EventLog(self.path / EVENTS)

    # ---- creation -------------------------------------------------------------------------------------------
    @classmethod
    def create(
        cls, runs_root: str | Path, kind: str, phase: str = "dev", deep_env: bool = False, **sections: Any
    ) -> RunDir:
        run_id = new_run_id(kind)
        path = Path(runs_root) / run_id
        path.mkdir(parents=True, exist_ok=False)
        run = cls(path)
        run.events.append("run_created", run_id=run_id, kind=kind, phase=phase)
        run.write_json(MANIFEST, build_manifest(run_id, kind, phase, deep_env=deep_env, **sections))
        return run

    @property
    def run_id(self) -> str:
        return self.path.name

    @property
    def finalized(self) -> bool:
        return (self.path / CHECKSUMS).exists()

    # ---- writing --------------------------------------------------------------------------------------------
    def _target(self, relpath: str) -> Path:
        if self.finalized:
            raise IntegrityError(
                f"run {self.run_id} is finalized and read-only", fix="start a new run for new results"
            )
        rel = Path(relpath)
        # rel.anchor also catches "/x" and "C:x" on Windows, which is_absolute() does not.
        bad = rel.is_absolute() or rel.anchor or ".." in rel.parts or rel.as_posix() in (CHECKSUMS, EVENTS)
        target = self.path / rel
        if not bad:
            try:
                target.resolve().relative_to(self.path.resolve())
            except ValueError:
                bad = True
        if bad:
            raise WwError(
                f"invalid run file path {relpath!r}", fix="use a relative path inside the run folder"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def write_bytes(self, relpath: str, data: bytes) -> str:
        target = self._target(relpath)
        existed = target.exists()
        target.write_bytes(data)
        digest = sha256_bytes(data)
        self.events.append(
            "file_overwritten" if existed else "file_written", path=Path(relpath).as_posix(), sha256=digest
        )
        return digest

    def write_text(self, relpath: str, text: str) -> str:
        return self.write_bytes(relpath, text.encode("utf-8"))

    def write_json(self, relpath: str, obj: Any) -> str:
        return self.write_bytes(relpath, _dump_json(obj))

    def append_jsonl(self, relpath: str, record: Any) -> None:
        """Append one record. Not logged per line; the file's final hash is in ``checksums.sha256``."""
        target = self._target(relpath)
        line = json.dumps(record, sort_keys=True, ensure_ascii=False, default=str) + "\n"
        with open(target, "a", encoding="utf-8", newline="\n") as f:
            f.write(line)

    def record_file(self, relpath: str) -> str:
        """Log the hash of a file that another process wrote inside the run (for example a worker's output)."""
        target = self._target(relpath)
        if not target.is_file():
            raise WwError(f"cannot record {relpath}: no such file in run {self.run_id}")
        digest = sha256_file(target)
        self.events.append("file_recorded", path=Path(relpath).as_posix(), sha256=digest)
        return digest

    def read_json(self, relpath: str) -> Any:
        return json.loads((self.path / relpath).read_text(encoding="utf-8"))

    @property
    def manifest(self) -> dict:
        return self.read_json(MANIFEST)

    def update_manifest(self, **sections: Any) -> None:
        manifest = self.manifest
        for key, value in sections.items():
            if key not in manifest:
                raise WwError(f"unknown manifest section {key!r}")
            manifest[key] = value
        self.write_json(MANIFEST, manifest)

    def log(self, event: str, **data: Any) -> None:
        if self.finalized:
            raise IntegrityError(f"run {self.run_id} is finalized and read-only")
        self.events.append(event, **data)

    def delete_external(self, file: str | Path, source: str, reason: str) -> str:
        """Delete a file outside the run (for example a quantized model) after logging its hash and source.

        This is the only sanctioned way to delete a model file during Phase A (``docs/PLAN.md`` §3, D10).
        """
        file = Path(file)
        if not file.is_file():
            raise WwError(f"cannot delete {file}: not a file")
        digest = sha256_file(file)
        self.log(
            "file_deleted",
            path=str(file),
            sha256=digest,
            size=file.stat().st_size,
            source=source,
            reason=reason,
        )
        file.unlink()
        return digest

    # ---- finalize -------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def failure_guard(self):
        """On an exception: log ``run_failed`` with the traceback, mark results as failed, finalize, re-raise.

        A failed attempt stays in the record (it is not deleted), and ``ww verify`` still checks it.
        """
        try:
            yield self
        except BaseException as exc:
            if not self.finalized:
                self.events.append(
                    "run_failed",
                    error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc()[-4000:],
                )
                self.write_json("results.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
                self.finalize(allow_missing_sections=True)
            raise

    def finalize(self, allow_missing_sections: bool | None = None) -> str:
        """Write ``checksums.sha256`` and return the run fingerprint (its SHA-256)."""
        if self.finalized:
            raise IntegrityError(f"run {self.run_id} is already finalized")
        manifest = self.manifest
        missing = missing_sections(manifest)
        if allow_missing_sections is None:
            allow_missing_sections = manifest.get("phase") != "A"
        if missing and not allow_missing_sections:
            raise WwError(
                f"Phase A run {self.run_id} is missing manifest sections: {', '.join(missing)}",
                fix="fill them with update_manifest(...) before finalizing (full evidence standard, D11)",
            )
        self.events.append("run_finalized", missing_sections=missing)
        files = sorted(p for p in self.path.rglob("*") if p.is_file() and p != self.path / CHECKSUMS)
        lines = [f"{sha256_file(p)}  {p.relative_to(self.path).as_posix()}" for p in files]
        data = ("\n".join(lines) + "\n").encode("utf-8")
        (self.path / CHECKSUMS).write_bytes(data)
        return sha256_bytes(data)


@dataclass
class VerifyReport:
    run_id: str
    ok: bool
    files_checked: int = 0
    fingerprint: str | None = None
    problems: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "run_id": self.run_id,
            "ok": self.ok,
            "files_checked": self.files_checked,
            "fingerprint": self.fingerprint,
            "problems": self.problems,
        }


def parse_checksums(text: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        m = _CHECKSUM_LINE_RE.match(line)
        if not m:
            raise IntegrityError(f"{CHECKSUMS} line {lineno} is malformed")
        entries[m.group(2)] = m.group(1)
    return entries


def verify_run(path: str | Path) -> VerifyReport:
    path = Path(path)
    report = VerifyReport(run_id=path.name, ok=False)
    if not path.is_dir():
        report.problems.append(f"run folder {path} does not exist")
        return report
    checksums = path / CHECKSUMS
    if not checksums.is_file():
        report.problems.append(f"{CHECKSUMS} is missing (run not finalized, or the file was deleted)")
        return report
    report.fingerprint = sha256_file(checksums)
    try:
        listed = parse_checksums(checksums.read_text(encoding="utf-8"))
    except IntegrityError as exc:
        report.problems.append(exc.message)
        return report

    for name in REQUIRED:
        if name not in listed:
            report.problems.append(f"required file {name} is not listed in {CHECKSUMS}")
    for rel, expected in sorted(listed.items()):
        target = path / rel
        if ".." in Path(rel).parts or not target.is_file():
            report.problems.append(f"missing file: {rel}")
            continue
        report.files_checked += 1
        if sha256_file(target) != expected:
            report.problems.append(f"modified file: {rel} (hash does not match)")
    for p in sorted(path.rglob("*")):
        if p.is_file() and p != checksums and p.relative_to(path).as_posix() not in listed:
            report.problems.append(f"extra file not in checksums: {p.relative_to(path).as_posix()}")

    report.problems += verify_chain(path / EVENTS)
    if (path / MANIFEST).is_file():
        try:
            manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
            if manifest.get("run_id") != path.name:
                report.problems.append("manifest run_id does not match the folder name")
        except json.JSONDecodeError:
            report.problems.append("manifest.json is not valid JSON")
    if not _RUN_ID_RE.match(path.name):
        report.problems.append(f"folder name {path.name!r} is not a valid run id")
    report.ok = not report.problems
    return report
