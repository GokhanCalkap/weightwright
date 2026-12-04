"""The patch stack: ordered, hashed, revertible model versions (D24).

Layout of a stack directory::

    stack.json                  base version id and the ordered list of patches with their version ids
    NNNN-<slug>/meta.json       rationale, mode (pure/assisted), lifted scope defaults, size statistics, hashes
    NNNN-<slug>/intent.safetensors     the designed edit (float32)
    NNNN-<slug>/realized.safetensors   the exact element changes (indices, old, new)
    NNNN-<slug>/program.py      the edit program, if the edit came from one

Version ids chain: ``v0`` is the base model id (for example the SHA-256 of its weights file); each patch's
version id is ``sha256(parent_version_id + ":" + sha256(realized.safetensors))``. Changing any patch file changes
every later version id, and ``verify`` catches it.
"""

from __future__ import annotations

import json
import re
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from weightwright.edits.patch import (
    Intent,
    Patch,
    RealizedDiff,
    apply_patch,
    apply_realized,
    revert_realized,
)
from weightwright.edits.rules import check_scope, is_whole_tensor_rescale
from weightwright.errors import IntegrityError, WwError
from weightwright.provenance.events import utc_now
from weightwright.provenance.hashing import sha256_file, sha256_text

STACK = "stack.json"
MODES = ("pure", "assisted", "planted", "baseline", "blind")
_SLUG = re.compile(r"[^a-z0-9-]+")


def _save_intents(path: Path, intents: list[Intent]) -> None:
    tensors = {}
    for i in intents:
        for k, v in i.data.items():
            tensors[f"{i.tensor}::{i.kind}::{k}"] = v.detach().cpu().contiguous()
    save_file(tensors, str(path))


def _load_intents(path: Path) -> list[Intent]:
    raw = load_file(str(path))
    by: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    for key, v in raw.items():
        tensor, kind, k = key.rsplit("::", 2)
        by.setdefault((tensor, kind), {})[k] = v
    return [Intent(t, k, d) for (t, k), d in sorted(by.items())]


def _save_realized(path: Path, diffs: list[RealizedDiff]) -> None:
    tensors = {}
    for d in diffs:
        tensors[f"{d.tensor}::indices"] = d.indices.contiguous()
        tensors[f"{d.tensor}::old"] = d.old.contiguous()
        tensors[f"{d.tensor}::new"] = d.new.contiguous()
    meta = {d.tensor: json.dumps({"shape": list(d.shape), "dtype": d.dtype}) for d in diffs}
    save_file(tensors, str(path), metadata=meta)


def _load_realized(path: Path) -> list[RealizedDiff]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    raw = load_file(str(path))
    out = []
    for tensor in sorted(meta):
        m = json.loads(meta[tensor])
        out.append(
            RealizedDiff(
                tensor=tensor,
                shape=tuple(m["shape"]),
                dtype=m["dtype"],
                indices=raw[f"{tensor}::indices"],
                old=raw[f"{tensor}::old"],
                new=raw[f"{tensor}::new"],
            )
        )
    return out


class PatchStack:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    # ---- creation and reading -----------------------------------------------------------------------------------
    @classmethod
    def create(cls, path: str | Path, base_id: str, base_info: dict[str, Any] | None = None) -> PatchStack:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        doc = {"schema": 1, "base_id": base_id, "base": base_info or {}, "created": utc_now(), "patches": []}
        (path / STACK).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return cls(path)

    def doc(self) -> dict[str, Any]:
        return json.loads((self.path / STACK).read_text(encoding="utf-8"))

    def _write_doc(self, doc: dict[str, Any]) -> None:
        (self.path / STACK).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    def __len__(self) -> int:
        return len(self.doc()["patches"])

    def version_ids(self) -> list[str]:
        doc = self.doc()
        return [doc["base_id"]] + [p["version_id"] for p in doc["patches"]]

    def entry(self, r: int) -> dict[str, Any]:
        """Patch r (1-based) entry from stack.json."""
        return self.doc()["patches"][r - 1]

    def realized(self, r: int) -> list[RealizedDiff]:
        return _load_realized(self.path / self.entry(r)["dir"] / "realized.safetensors")

    def intents(self, r: int) -> list[Intent]:
        return _load_intents(self.path / self.entry(r)["dir"] / "intent.safetensors")

    def meta(self, r: int) -> dict[str, Any]:
        return json.loads((self.path / self.entry(r)["dir"] / "meta.json").read_text(encoding="utf-8"))

    # ---- commit ------------------------------------------------------------------------------------------------
    def commit(
        self,
        weights: MutableMapping[str, torch.Tensor],
        patch: Patch,
        *,
        name: str,
        rationale: str,
        mode: str,
        lifted: dict[str, str] | None = None,
        program_source: str | None = None,
        extra: dict[str, Any] | None = None,
        realized: list[RealizedDiff] | None = None,
    ) -> dict[str, Any]:
        """Apply ``patch`` to ``weights`` (which must be at the top version) and record it as the next version.

        ``realized``: the patch's exact element changes, computed earlier (for example when a candidate was
        screened); they are re-applied bit-exactly instead of re-applying the intents, so the committed version
        is exactly the one that was validated. ``weights`` may then hold only the touched tensors.

        Scope defaults are checked before and after applying; on a violation nothing is changed or recorded.
        """
        if mode not in MODES:
            raise WwError(f"mode must be one of {MODES}")
        if not rationale.strip():
            raise WwError("every edit needs a written rationale", fix="describe why this edit should help")
        problems = check_scope(patch, lifted)
        if problems:
            raise WwError(
                "; ".join(problems), fix="change the edit, or lift the default with a written rationale"
            )
        if realized is not None:
            if sorted(d.tensor for d in realized) != sorted(patch.tensors()):
                raise WwError("the realized diffs do not match the patch's tensors")
            apply_realized(weights, realized)
            diffs = list(realized)
        else:
            diffs = apply_patch(weights, patch)
        lifted_clean = {k: v for k, v in (lifted or {}).items() if v and v.strip()}
        if "rescale" not in lifted_clean:
            bad = []
            for d in diffs:
                original = weights[d.tensor].detach().clone().reshape(-1)
                original[d.indices.to(original.device)] = d.old.to(original.device)
                if is_whole_tensor_rescale(d, original.view(d.shape).cpu()):
                    bad.append(d.tensor)
            if bad:
                revert_realized(weights, diffs)
                raise WwError(
                    f"whole-tensor rescale of {bad}",
                    fix="edit specific directions or elements, or lift 'rescale' with a written rationale",
                )
        doc = self.doc()
        r = len(doc["patches"]) + 1
        slug = _SLUG.sub("-", name.lower()).strip("-")[:40] or "edit"
        pdir = self.path / f"{r:04d}-{slug}"
        pdir.mkdir()
        _save_intents(pdir / "intent.safetensors", patch.intents)
        _save_realized(pdir / "realized.safetensors", diffs)
        if program_source is not None:
            (pdir / "program.py").write_text(program_source, encoding="utf-8")
        realized_sha = sha256_file(pdir / "realized.safetensors")
        parent = doc["patches"][-1]["version_id"] if doc["patches"] else doc["base_id"]
        version_id = sha256_text(f"{parent}:{realized_sha}")
        stats = [d.stats() for d in diffs]
        meta = {
            "index": r,
            "name": name,
            "mode": mode,
            "rationale": rationale,
            "lifted_defaults": lifted_clean,
            "created": utc_now(),
            "parent_version_id": parent,
            "version_id": version_id,
            "intents": [{"tensor": i.tensor, "kind": i.kind, "rank": i.rank()} for i in patch.intents],
            "size": {
                "tensors": len(diffs),
                "weights_changed": sum(s["n_changed"] for s in stats),
                "delta_frobenius": float(sum(s["delta_frobenius"] ** 2 for s in stats) ** 0.5),
                "per_tensor": stats,
            },
            "files": {
                "intent.safetensors": sha256_file(pdir / "intent.safetensors"),
                "realized.safetensors": realized_sha,
                **({"program.py": sha256_file(pdir / "program.py")} if program_source is not None else {}),
            },
            **({"extra": extra} if extra else {}),
            **patch.meta,
        }
        (pdir / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
        doc["patches"].append(
            {
                "index": r,
                "dir": pdir.name,
                "name": name,
                "version_id": version_id,
                "meta_sha256": sha256_file(pdir / "meta.json"),
            }
        )
        self._write_doc(doc)
        return meta

    # ---- moving between versions -------------------------------------------------------------------------------
    def move(self, weights: MutableMapping[str, torch.Tensor], current: int, target: int) -> None:
        """Move ``weights`` from version ``current`` to ``target`` (0 = base) by reverting or re-applying patches."""
        n = len(self)
        if not (0 <= current <= n and 0 <= target <= n):
            raise WwError(f"versions must be between 0 and {n}")
        if target < current:
            for r in range(current, target, -1):
                revert_realized(weights, self.realized(r))
        else:
            for r in range(current + 1, target + 1):
                apply_realized(weights, self.realized(r))

    def pop(self, weights: MutableMapping[str, torch.Tensor] | None = None) -> dict[str, Any]:
        """Remove the top patch (only before anything was built on it). Reverts ``weights`` if given."""
        doc = self.doc()
        if not doc["patches"]:
            raise WwError("the stack is empty")
        top = doc["patches"][-1]
        if weights is not None:
            revert_realized(weights, self.realized(len(doc["patches"])))
        pdir = self.path / top["dir"]
        for f in pdir.iterdir():
            f.unlink()
        pdir.rmdir()
        doc["patches"].pop()
        self._write_doc(doc)
        return top

    # ---- verify ------------------------------------------------------------------------------------------------
    def verify(self) -> list[str]:
        problems = []
        doc = self.doc()
        parent = doc["base_id"]
        for p in doc["patches"]:
            pdir = self.path / p["dir"]
            try:
                meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                problems.append(f"{p['dir']}: meta.json missing or invalid")
                continue
            if sha256_file(pdir / "meta.json") != p["meta_sha256"]:
                problems.append(f"{p['dir']}: meta.json changed")
            for fname, digest in meta["files"].items():
                if not (pdir / fname).is_file() or sha256_file(pdir / fname) != digest:
                    problems.append(f"{p['dir']}: {fname} missing or changed")
            vid = sha256_text(f"{parent}:{meta['files']['realized.safetensors']}")
            if vid != p["version_id"] or meta["parent_version_id"] != parent:
                problems.append(f"{p['dir']}: version id chain broken")
            parent = p["version_id"]
        return problems

    def require_valid(self) -> None:
        problems = self.verify()
        if problems:
            raise IntegrityError("patch stack failed verification: " + "; ".join(problems))
