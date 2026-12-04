"""Campaign splits with hashed id lists (``docs/PLAN.md`` §3).

The question pool is split once, deterministically: items are ordered by ``sha256(f"{seed}:{id}")`` and then
cut into the requested sizes. The same pool and seed give the same split on every machine.

Sealed splits (the test set) cannot be read through ``SplitSet.ids``. ``SplitSet.unseal`` returns them and
records the opening in the run's event log. The campaign state machine (M5, M10) decides when that is allowed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from weightwright.errors import IntegrityError, SealedError, WwError
from weightwright.provenance.events import EventLog
from weightwright.provenance.hashing import sha256_ids

SPLITS_SCHEMA = 1


def hash_order(ids: list[str], seed: str) -> list[str]:
    return sorted(ids, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())


def make_split(
    ids: list[str], sizes: dict[str, int], seed: str, rest: str | None = "dev"
) -> dict[str, list[str]]:
    """Cut ``ids`` into named parts. Sizes are taken in the given order; leftovers go to ``rest``."""
    if len(set(ids)) != len(ids):
        raise WwError("the question pool has duplicate ids")
    if any(n < 0 for n in sizes.values()):
        raise WwError("split sizes must be non-negative")
    total = sum(sizes.values())
    if total > len(ids):
        raise WwError(
            f"split sizes add up to {total}, but the pool has only {len(ids)} items",
            fix="use a smaller profile or a larger question pool",
        )
    if rest is not None and rest in sizes:
        raise WwError(f"split name {rest!r} is reserved for the leftover items")
    ordered = hash_order(ids, seed)
    out: dict[str, list[str]] = {}
    start = 0
    for name, n in sizes.items():
        out[name] = ordered[start : start + n]
        start += n
    if rest is not None:
        out[rest] = ordered[start:]
    return out


@dataclass
class SplitSet:
    seed: str
    parts: dict[str, list[str]]
    sealed: set[str] = field(default_factory=set)
    source: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        ids: list[str],
        sizes: dict[str, int],
        seed: str,
        sealed: set[str] | None = None,
        rest: str | None = "dev",
        source: dict[str, Any] | None = None,
    ) -> SplitSet:
        parts = make_split(ids, sizes, seed, rest=rest)
        unknown = (sealed or set()) - set(parts)
        if unknown:
            raise WwError(f"sealed split(s) {sorted(unknown)} do not exist")
        return cls(seed=seed, parts=parts, sealed=set(sealed or ()), source=dict(source or {}))

    def hashes(self) -> dict[str, str]:
        return {name: sha256_ids(ids) for name, ids in self.parts.items()}

    def sizes(self) -> dict[str, int]:
        return {name: len(ids) for name, ids in self.parts.items()}

    def ids(self, name: str) -> list[str]:
        if name not in self.parts:
            raise WwError(f"no split named {name!r}")
        if name in self.sealed:
            raise SealedError(
                f"split {name!r} is sealed until campaign end",
                fix="use the development pool or a fresh interim slice; the sealed test opens at `ww final`",
            )
        return list(self.parts[name])

    def unseal(self, name: str, events: EventLog, reason: str) -> list[str]:
        """Return a sealed split's ids and record the opening in the event log."""
        if name not in self.sealed:
            raise WwError(f"split {name!r} is not sealed")
        events.append("sealed_split_opened", split=name, sha256=sha256_ids(self.parts[name]), reason=reason)
        return list(self.parts[name])

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": SPLITS_SCHEMA,
            "seed": self.seed,
            "source": self.source,
            "sealed": sorted(self.sealed),
            "parts": {
                name: {"n": len(ids), "sha256": sha256_ids(ids), "ids": ids}
                for name, ids in self.parts.items()
            },
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SplitSet:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        parts: dict[str, list[str]] = {}
        for name, part in data["parts"].items():
            if sha256_ids(part["ids"]) != part["sha256"] or len(part["ids"]) != part["n"]:
                raise IntegrityError(f"split {name!r} in {path} does not match its recorded hash")
            parts[name] = list(part["ids"])
        all_ids = [i for ids in parts.values() for i in ids]
        if len(set(all_ids)) != len(all_ids):
            raise IntegrityError(f"splits in {path} overlap")
        return cls(seed=data["seed"], parts=parts, sealed=set(data["sealed"]), source=data.get("source", {}))
