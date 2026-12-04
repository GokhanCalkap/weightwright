"""Append-only, hash-chained event log (``events.log``).

Each line is one JSON object::

    {"seq": 3, "ts": "2026-11-05T21:04:11.123456Z", "event": "file_written", "data": {...},
     "prev": "<hash of line 2>", "hash": "<sha256 of this line's other fields>"}

``hash`` is the SHA-256 of the canonical JSON of ``{seq, ts, event, data, prev}``. Changing, deleting or
reordering any earlier line breaks the chain, and ``verify_chain`` reports where.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

from weightwright.provenance.hashing import sha256_json

GENESIS = "0" * 64


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _line_hash(entry: dict[str, Any]) -> str:
    return sha256_json({k: entry[k] for k in ("seq", "ts", "event", "data", "prev")})


class EventLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _tail(self) -> tuple[int, str]:
        """(next seq, hash of last line)."""
        if not self.path.exists():
            return 0, GENESIS
        last = None
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line
        if last is None:
            return 0, GENESIS
        entry = json.loads(last)
        return int(entry["seq"]) + 1, str(entry["hash"])

    def append(self, event: str, **data: Any) -> dict[str, Any]:
        seq, prev = self._tail()
        entry: dict[str, Any] = {"seq": seq, "ts": utc_now(), "event": event, "data": data, "prev": prev}
        entry["hash"] = _line_hash(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(entry, sort_keys=True, ensure_ascii=False, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return entry

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]


def verify_chain(path: str | Path) -> list[str]:
    """Return a list of problems with the event chain. An empty list means the chain is intact."""
    path = Path(path)
    if not path.exists():
        return [f"{path.name} is missing"]
    problems: list[str] = []
    prev = GENESIS
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                problems.append(f"{path.name} line {lineno}: not valid JSON")
                return problems
            expected_seq = lineno - 1
            if entry.get("seq") != expected_seq:
                problems.append(f"{path.name} line {lineno}: seq {entry.get('seq')} != {expected_seq}")
            if entry.get("prev") != prev:
                problems.append(f"{path.name} line {lineno}: broken chain (prev hash does not match)")
            try:
                actual = _line_hash(entry)
            except KeyError as exc:
                problems.append(f"{path.name} line {lineno}: missing field {exc}")
                return problems
            if entry.get("hash") != actual:
                problems.append(f"{path.name} line {lineno}: line hash mismatch (line was edited)")
            prev = entry.get("hash", "")
    return problems
