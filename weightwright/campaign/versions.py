"""Model versions of a campaign: base checkpoint + the patch stack (+ an optional candidate on top).

Candidates are realized on the CPU, from the base checkpoint's tensors with the committed patches re-applied
bit-exactly. The realized diff is stored with the candidate, and every later use (screening on the GPU, export for
vLLM, commit) re-applies those exact element changes, so the version that is validated is the version that is
committed, bit for bit.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from weightwright.edits.patch import Patch, RealizedDiff, apply_patch, apply_realized, revert_realized
from weightwright.edits.rules import check_scope, is_whole_tensor_rescale
from weightwright.edits.stack import PatchStack
from weightwright.errors import WwError


def _shard_map(base_dir: Path) -> dict[str, str]:
    idx = base_dir / "model.safetensors.index.json"
    if idx.is_file():
        return json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
    out: dict[str, str] = {}
    for shard in sorted(base_dir.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as f:
            for k in f.keys():  # noqa: SIM118 - safe_open has no __iter__
                out[k] = shard.name
    return out


def base_tensors(base_dir: str | Path, names: Iterable[str]) -> dict[str, torch.Tensor]:
    """Load only the named tensors of the base checkpoint (CPU, checkpoint dtype)."""
    base_dir = Path(base_dir)
    wanted = sorted(set(names))
    if not wanted:
        return {}
    smap = _shard_map(base_dir)
    missing = [n for n in wanted if n not in smap]
    if missing:
        raise WwError(f"tensors not in the checkpoint: {missing[:5]}")
    out: dict[str, torch.Tensor] = {}
    by_shard: dict[str, list[str]] = {}
    for n in wanted:
        by_shard.setdefault(smap[n], []).append(n)
    for shard, ns in by_shard.items():
        with safe_open(str(base_dir / shard), framework="pt") as f:
            for n in ns:
                out[n] = f.get_tensor(n)
    return out


def checkpoint_tensor_names(base_dir: str | Path) -> list[str]:
    return sorted(_shard_map(Path(base_dir)))


def stack_tensor_names(stack: PatchStack, upto: int) -> set[str]:
    names: set[str] = set()
    for r in range(1, upto + 1):
        names |= {d.tensor for d in stack.realized(r)}
    return names


def tensors_at(
    stack: PatchStack, base_dir: str | Path, upto: int, extra: Iterable[str] = ()
) -> dict[str, torch.Tensor]:
    """Tensors touched by patches 1..``upto`` plus ``extra``, at version ``upto`` (CPU)."""
    names = stack_tensor_names(stack, upto) | set(extra)
    weights = base_tensors(base_dir, names)
    for r in range(1, upto + 1):
        apply_realized(weights, stack.realized(r))
    return weights


def realize(
    stack: PatchStack, base_dir: str | Path, upto: int, patch: Patch, lifted: dict[str, str] | None = None
) -> list[RealizedDiff]:
    """Apply ``patch`` on top of version ``upto`` (CPU) and return its exact element changes.

    Checks the scope defaults (frozen tensors, whole-tensor rescale) like ``PatchStack.commit`` does.
    """
    problems = check_scope(patch, lifted)
    if problems:
        raise WwError(
            "; ".join(problems), fix="change the edit, or lift the default with a written rationale"
        )
    weights = tensors_at(stack, base_dir, upto, patch.tensors())
    with torch.no_grad():
        diffs = apply_patch(weights, patch)
    if "rescale" not in {k for k, v in (lifted or {}).items() if v and v.strip()}:
        for d in diffs:
            original = weights[d.tensor].clone().reshape(-1)
            original[d.indices] = d.old
            if is_whole_tensor_rescale(d, original.view(d.shape)):
                raise WwError(
                    f"whole-tensor rescale of {d.tensor}",
                    fix="edit specific directions or elements, or lift 'rescale' with a written rationale",
                )
    if not any(d.n_changed for d in diffs):
        raise WwError(
            "the edit changes no stored weight (it is below bf16 resolution)", fix="make the edit larger"
        )
    return diffs


def export_version(
    stack: PatchStack,
    base_dir: str | Path,
    upto: int,
    out_dir: str | Path,
    candidate: list[RealizedDiff] | None = None,
) -> dict[str, Any]:
    """Write a full checkpoint of version ``upto`` (+ ``candidate``) for vLLM. Returns its file hashes."""
    from weightwright.edits.checkpoint import export_checkpoint

    cand = candidate or []
    weights = tensors_at(stack, base_dir, upto, [d.tensor for d in cand])
    if cand:
        apply_realized(weights, cand)
    return export_checkpoint(base_dir, out_dir, weights)


class LiveVersion:
    """Moves a loaded torch model between versions of a campaign in place (bit-exact)."""

    def __init__(self, weights: Any, stack: PatchStack, at: int = 0):
        self.weights = weights
        self.stack = stack
        self.at = at
        self.candidate: list[RealizedDiff] | None = None

    def go(self, target: int) -> None:
        self.drop_candidate()
        self.stack.move(self.weights, self.at, target)
        self.at = target

    def put_candidate(self, diffs: list[RealizedDiff]) -> None:
        self.drop_candidate()
        apply_realized(self.weights, diffs)
        self.candidate = diffs

    def drop_candidate(self) -> None:
        if self.candidate is not None:
            revert_realized(self.weights, self.candidate)
            self.candidate = None
