"""SHA-256 helpers. Every hash in a run record comes from here, so all of them are computed the same way."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

CHUNK = 8 * 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> bytes:
    """Deterministic JSON bytes: sorted keys, no extra whitespace, UTF-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode(
        "utf-8"
    )


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj))


def sha256_ids(ids: Iterable[str]) -> str:
    """Hash of an ordered id list: one id per line, each line ending in a newline.

    Order matters. The same list written as a text file (one id per line) has the same SHA-256, so the hash can
    be checked with standard tools.
    """
    h = hashlib.sha256()
    for item in ids:
        if "\n" in item:
            raise ValueError(f"id contains a newline: {item!r}")
        h.update(item.encode("utf-8") + b"\n")
    return h.hexdigest()
