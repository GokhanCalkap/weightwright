from __future__ import annotations

import hashlib
import json

import pytest

from weightwright.provenance.events import EventLog, verify_chain
from weightwright.provenance.hashing import canonical_json, sha256_file, sha256_ids, sha256_json


def test_sha256_file_matches_hashlib(tmp_path):
    p = tmp_path / "f.bin"
    data = b"weightwright" * 100_000
    p.write_bytes(data)
    assert sha256_file(p) == hashlib.sha256(data).hexdigest()


def test_canonical_json_is_order_independent():
    assert canonical_json({"b": 1, "a": [1, 2]}) == canonical_json({"a": [1, 2], "b": 1})
    assert sha256_json({"x": "ü"}) == hashlib.sha256('{"x":"ü"}'.encode()).hexdigest()


def test_sha256_ids_equals_hash_of_text_file():
    ids = ["gsm8k/train/00001", "gsm8k/train/00000"]
    assert sha256_ids(ids) == hashlib.sha256(b"gsm8k/train/00001\ngsm8k/train/00000\n").hexdigest()
    assert sha256_ids(ids) != sha256_ids(list(reversed(ids)))  # order matters
    with pytest.raises(ValueError):
        sha256_ids(["bad\nid"])


def test_event_chain_intact(tmp_path):
    log = EventLog(tmp_path / "events.log")
    for i in range(5):
        log.append("step", i=i)
    entries = log.entries()
    assert [e["seq"] for e in entries] == list(range(5))
    assert entries[1]["prev"] == entries[0]["hash"]
    assert verify_chain(log.path) == []


def _rewrite(path, fn):
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(fn(lines)) + "\n", encoding="utf-8")


def test_event_chain_detects_edit(tmp_path):
    log = EventLog(tmp_path / "events.log")
    for i in range(3):
        log.append("step", i=i)

    def edit(lines):
        e = json.loads(lines[1])
        e["data"]["i"] = 99
        lines[1] = json.dumps(e, sort_keys=True)
        return lines

    _rewrite(log.path, edit)
    problems = verify_chain(log.path)
    assert any("line 2" in p and "hash mismatch" in p for p in problems)


def test_event_chain_detects_deletion_and_reorder(tmp_path):
    log = EventLog(tmp_path / "events.log")
    for i in range(4):
        log.append("step", i=i)
    _rewrite(log.path, lambda lines: [lines[0], lines[2], lines[3]])
    assert verify_chain(log.path)

    log2 = EventLog(tmp_path / "events2.log")
    for i in range(3):
        log2.append("step", i=i)
    _rewrite(log2.path, lambda lines: [lines[1], lines[0], lines[2]])
    assert verify_chain(log2.path)


def test_event_chain_detects_rehashed_edit(tmp_path):
    """Re-computing the edited line's own hash still breaks the next line's prev link."""
    from weightwright.provenance.events import _line_hash

    log = EventLog(tmp_path / "events.log")
    for i in range(3):
        log.append("step", i=i)

    def edit(lines):
        e = json.loads(lines[0])
        e["data"]["i"] = 42
        e["hash"] = _line_hash(e)
        lines[0] = json.dumps(e, sort_keys=True)
        return lines

    _rewrite(log.path, edit)
    assert any("broken chain" in p for p in verify_chain(log.path))


def test_missing_log_is_a_problem(tmp_path):
    assert verify_chain(tmp_path / "nope.log") == ["nope.log is missing"]
