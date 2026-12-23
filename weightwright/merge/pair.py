"""Match a base checkpoint and a fine-tune of it, tensor by tensor, and say what differs.

The merged model always takes the base's layout (names, dtypes, files besides the weights). Rules:

- a tensor in both (same shape) is merged by the method;
- a tensor only in the base (a vision tower or MTP head the fine-tune dropped) is carried from the base unchanged;
- a tensor only in the fine-tune (for example an untied ``lm_head`` over a tied base) would be lost: an error,
  unless the caller allows dropping it;
- a shape mismatch is an error, except padded vocabulary rows when the caller allows them: an embedding or head
  tensor whose fine-tune copy has extra rows at the end (some trainers pad the vocabulary to a multiple of 64; the
  tokenizer never uses those ids) is merged over the base's rows and the extra rows are dropped.

Dtype differences (``A_log`` in F32 vs BF16) are allowed: the method works in float32 and the result is stored in the
base's dtype. They are listed in the plan so a report can say so.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from weightwright.errors import WwError
from weightwright.merge.checkpoint import CheckpointReader


def _group(key: str) -> str:
    return key.split(":", 1)[0]


@dataclass
class PairPlan:
    shared: list[str] = field(default_factory=list)
    base_only: list[str] = field(default_factory=list)
    ft_only: list[str] = field(default_factory=list)
    shape_mismatch: list[tuple[str, tuple, tuple]] = field(default_factory=list)
    extra_vocab_rows: list[tuple[str, int, int]] = field(
        default_factory=list
    )  # (key, base rows, fine-tune rows)
    dtype_diff: list[tuple[str, str, str]] = field(default_factory=list)
    base_tied: bool = False
    ft_tied: bool = False
    base_layers: int = 0
    ft_layers: int = 0

    def problems(self, allow_drop_ft_only: bool = False, allow_extra_vocab_rows: bool = False) -> list[str]:
        out = []
        if self.extra_vocab_rows and not allow_extra_vocab_rows:
            for key, br, fr in self.extra_vocab_rows:
                out.append(f"{key}: {fr} rows in the fine-tune, {br} in the base (padded vocabulary)")
        if self.base_layers != self.ft_layers:
            out.append(f"layer count differs: base {self.base_layers}, fine-tune {self.ft_layers}")
        for key, bs, fs in self.shape_mismatch:
            out.append(f"{key}: shape {list(bs)} in the base, {list(fs)} in the fine-tune")
        if self.ft_only and not allow_drop_ft_only:
            hint = ""
            if "head:weight" in self.ft_only and self.base_tied:
                hint = " (the fine-tune has an untied lm_head; the base ties it to the embeddings)"
            out.append(f"{len(self.ft_only)} fine-tune tensors have no place in the base layout{hint}: "
                       f"{self.ft_only[:5]}")  # fmt: skip
        return out

    def check(self, allow_drop_ft_only: bool = False, allow_extra_vocab_rows: bool = False) -> None:
        problems = self.problems(allow_drop_ft_only, allow_extra_vocab_rows)
        if problems:
            raise WwError(
                "the checkpoints cannot be merged: " + "; ".join(problems),
                fix="check that the fine-tune descends from this base; to drop fine-tune-only tensors on purpose, "
                "pass --allow-drop-ft-only; for padded vocabulary rows, --allow-extra-vocab-rows",
            )

    def summary(self) -> dict:
        return {
            "shared": len(self.shared),
            "shared_by_group": dict(Counter(_group(k) for k in self.shared)),
            "base_only": len(self.base_only),
            "base_only_by_group": dict(Counter(_group(k) for k in self.base_only)),
            "ft_only": sorted(self.ft_only),
            "shape_mismatch": [[k, list(b), list(f)] for k, b, f in self.shape_mismatch],
            "extra_vocab_rows": [list(x) for x in self.extra_vocab_rows],
            "dtype_diff": [list(d) for d in self.dtype_diff],
            "base_tied": self.base_tied,
            "ft_tied": self.ft_tied,
            "layers": [self.base_layers, self.ft_layers],
        }


VOCAB_KEYS = ("text:embed_tokens.weight", "head:weight")


def _padded_rows(key: str, bs: tuple, fs: tuple) -> bool:
    """An embedding or head whose fine-tune copy only adds rows at the end."""
    return key in VOCAB_KEYS and len(bs) == len(fs) == 2 and bs[1] == fs[1] and fs[0] > bs[0]


def plan_pair(base: CheckpointReader, ft: CheckpointReader) -> PairPlan:
    plan = PairPlan(
        base_tied=base.tie_word_embeddings,
        ft_tied=ft.tie_word_embeddings,
        base_layers=base.num_layers,
        ft_layers=ft.num_layers,
    )
    for key, b in base.tensors.items():
        f = ft.tensors.get(key)
        if f is None:
            plan.base_only.append(key)
        elif f.shape != b.shape:
            if _padded_rows(key, b.shape, f.shape):
                plan.extra_vocab_rows.append((key, b.shape[0], f.shape[0]))
                plan.shared.append(key)
            else:
                plan.shape_mismatch.append((key, b.shape, f.shape))
        else:
            plan.shared.append(key)
            if f.dtype != b.dtype:
                plan.dtype_diff.append((key, b.dtype, f.dtype))
    plan.ft_only = [k for k in ft.tensors if k not in base.tensors]
    return plan
