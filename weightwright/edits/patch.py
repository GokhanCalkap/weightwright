"""Patches: what an edit intends, and exactly what it changed.

An edit has two records:
- the **intent**: the edit as designed, in float32 (a rank-1 ``scale * u v^T``, a low-rank ``U V^T``, a sparse or
  dense delta, or new values from an edit program);
- the **realized diff**: for every tensor element whose stored bits changed, its flat index, old value and new
  value, in the tensor's own dtype.

Applying the intent to bf16 weights rounds, so ``W + Δ - Δ`` is not ``W``. The realized diff makes apply, revert
and version restore bit-exact, and it is what the hashes cover.

Tensor names are checkpoint names (``model.language_model.layers.15.mlp.down_proj.weight``).
"""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from dataclasses import dataclass, field
from typing import Any

import torch

KINDS = ("rank1", "lowrank", "sparse", "dense", "set")
_INT_VIEW = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


@dataclass
class Intent:
    """One tensor's intended change. ``data`` holds float32 tensors, depending on ``kind``:

    - rank1: ``u`` [out], ``v`` [in], ``scale`` (0-d) -> Δ = scale · u vᵀ
    - lowrank: ``U`` [out, r], ``V`` [in, r] -> Δ = U Vᵀ
    - sparse: ``indices`` (flat, int64), ``values`` -> Δ at those elements
    - dense: ``delta`` (same shape as the tensor)
    - set: ``indices`` (flat, int64), ``values`` -> new values at those elements (edit programs)
    """

    tensor: str
    kind: str
    data: dict[str, torch.Tensor]

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")

    def rank(self) -> int | None:
        if self.kind == "rank1":
            return 1
        if self.kind == "lowrank":
            return int(self.data["U"].shape[1])
        return None

    def delta(self, like: torch.Tensor) -> torch.Tensor | None:
        """The float32 delta for additive kinds (None for ``set``)."""
        d = self.data
        if self.kind == "rank1":
            dev = like.device
            return float(d["scale"]) * torch.outer(d["u"].float().to(dev), d["v"].float().to(dev))
        if self.kind == "lowrank":
            return d["U"].float().to(like.device) @ d["V"].float().to(like.device).T
        if self.kind == "dense":
            return d["delta"].float().to(like.device)
        if self.kind == "sparse":
            out = torch.zeros(like.numel(), dtype=torch.float32, device=like.device)
            out[d["indices"].to(like.device)] = d["values"].float().to(like.device)
            return out.view(like.shape)
        return None


@dataclass
class RealizedDiff:
    """Exact element changes of one tensor, in the tensor's dtype."""

    tensor: str
    shape: tuple[int, ...]
    dtype: str
    indices: torch.Tensor  # int64, flat
    old: torch.Tensor
    new: torch.Tensor

    @property
    def n_changed(self) -> int:
        return int(self.indices.numel())

    def stats(self) -> dict[str, Any]:
        d = self.new.float() - self.old.float()
        numel = 1
        for s in self.shape:
            numel *= s
        return {
            "tensor": self.tensor,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "n_changed": self.n_changed,
            "fraction_changed": self.n_changed / numel if numel else 0.0,
            "delta_frobenius": float(d.norm()) if self.n_changed else 0.0,
            "delta_max_abs": float(d.abs().max()) if self.n_changed else 0.0,
        }


@dataclass
class Patch:
    """A set of intents applied together (one committed edit). ``meta`` holds rationale, mode and so on."""

    intents: list[Intent]
    meta: dict[str, Any] = field(default_factory=dict)

    def tensors(self) -> list[str]:
        return [i.tensor for i in self.intents]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(_INT_VIEW[t.element_size()])


def apply_intent(weights: MutableMapping[str, torch.Tensor], intent: Intent) -> RealizedDiff:
    """Apply in place and return the exact change. Works on CPU or GPU tensors of any float dtype."""
    w = weights[intent.tensor]
    with torch.no_grad():
        delta = intent.delta(w)
        if delta is not None:
            if tuple(delta.shape) != tuple(w.shape):
                raise ValueError(
                    f"{intent.tensor}: delta shape {tuple(delta.shape)} != tensor {tuple(w.shape)}"
                )
            new = (w.float() + delta).to(w.dtype)
        else:
            new = w.clone()
            flat = new.view(-1)
            idx = intent.data["indices"].to(w.device)
            flat[idx] = intent.data["values"].to(device=w.device, dtype=w.dtype)
        changed = (_bits(new) != _bits(w)).view(-1).nonzero().view(-1)
        old_vals = w.reshape(-1)[changed].clone()
        new_vals = new.reshape(-1)[changed].clone()
        w.view(-1)[changed] = new_vals
    return RealizedDiff(
        tensor=intent.tensor,
        shape=tuple(w.shape),
        dtype=str(w.dtype).replace("torch.", ""),
        indices=changed.cpu(),
        old=old_vals.cpu(),
        new=new_vals.cpu(),
    )


def apply_patch(weights: MutableMapping[str, torch.Tensor], patch: Patch) -> list[RealizedDiff]:
    names = patch.tensors()
    if len(set(names)) != len(names):
        raise ValueError("a patch may touch each tensor once; merge the intents")
    for n in names:
        if n not in weights:
            raise KeyError(f"tensor {n} is not in the model")
    return [apply_intent(weights, i) for i in patch.intents]


def check_current(weights: MutableMapping[str, torch.Tensor], diff: RealizedDiff, side: str) -> bool:
    """True if the touched elements currently hold ``side`` ("old" or "new") bit-for-bit."""
    w = weights[diff.tensor]
    cur = w.reshape(-1)[diff.indices.to(w.device)].cpu()
    ref = diff.old if side == "old" else diff.new
    return bool(torch.equal(_bits(cur), _bits(ref)))


def apply_realized(weights: MutableMapping[str, torch.Tensor], diffs: list[RealizedDiff]) -> None:
    """Re-apply recorded diffs (bit-exact). Refuses if the weights are not in the expected 'old' state."""
    for d in diffs:
        if not check_current(weights, d, "old"):
            raise RuntimeError(f"{d.tensor}: weights are not at the patch's parent version")
    with torch.no_grad():
        for d in diffs:
            w = weights[d.tensor]
            w.view(-1)[d.indices.to(w.device)] = d.new.to(w.device)


def revert_realized(weights: MutableMapping[str, torch.Tensor], diffs: list[RealizedDiff]) -> None:
    """Undo recorded diffs (bit-exact). Refuses if the weights do not hold the patch's 'new' values."""
    for d in diffs:
        if not check_current(weights, d, "new"):
            raise RuntimeError(
                f"{d.tensor}: weights do not hold this patch's values; revert later patches first"
            )
    with torch.no_grad():
        for d in reversed(diffs):
            w = weights[d.tensor]
            w.view(-1)[d.indices.to(w.device)] = d.old.to(w.device)


class ModelWeights(MutableMapping[str, torch.Tensor]):
    """Checkpoint-name view of a ``Qwen3_5ForCausalLM`` (``model.layers.X`` <-> ``model.language_model.layers.X``).

    Items are the live parameter tensors, so patches change the model in place. The tied ``lm_head`` is exposed
    only through the embedding name.
    """

    PREFIX = "model.language_model."

    def __init__(self, model: torch.nn.Module):
        self._params: dict[str, torch.Tensor] = {}
        seen: set[int] = set()
        for name, p in model.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            ck = self.PREFIX + name[len("model.") :] if name.startswith("model.") else name
            self._params[ck] = p.data

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._params[key]

    def __setitem__(self, key: str, value: torch.Tensor) -> None:
        raise TypeError("assign through a patch; tensors are changed in place")

    def __delitem__(self, key: str) -> None:
        raise TypeError("cannot delete model tensors")

    def __iter__(self) -> Iterator[str]:
        return iter(self._params)

    def __len__(self) -> int:
        return len(self._params)
