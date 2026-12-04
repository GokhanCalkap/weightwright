"""Edit rules.

Integrity rules are enforced elsewhere and can never be lifted. This module holds the **scope defaults**: frozen
tensors and the whole-tensor-rescale guard. The editor may lift a default only with a written rationale; the lift
is stored in the patch metadata and shown in the report (D22).
"""

from __future__ import annotations

import re

import torch

from weightwright.edits.patch import Patch, RealizedDiff

# Default-frozen tensors: embeddings (tied to the LM head), final norm, LM head, MTP head, vision tower.
FROZEN = {
    "frozen:embeddings": re.compile(r"(^|\.)embed_tokens\.weight$"),
    "frozen:final_norm": re.compile(r"^model\.language_model\.norm\.weight$"),
    "frozen:lm_head": re.compile(r"^lm_head\.weight$"),
    "frozen:mtp": re.compile(r"^mtp\."),
    "frozen:vision": re.compile(r"^model\.visual\."),
}
RESCALE_COSINE = 0.99
RESCALE_MIN_FRACTION = 0.9


def frozen_rule(tensor: str) -> str | None:
    for rule, pat in FROZEN.items():
        if pat.search(tensor):
            return rule
    return None


def is_whole_tensor_rescale(diff: RealizedDiff, original: torch.Tensor) -> bool:
    """A change that is (almost) a scalar multiple of the whole tensor."""
    numel = original.numel()
    if diff.n_changed < RESCALE_MIN_FRACTION * numel:
        return False
    d = torch.zeros(numel, dtype=torch.float32)
    d[diff.indices] = diff.new.float() - diff.old.float()
    w = original.reshape(-1).float().cpu()
    cos = torch.nn.functional.cosine_similarity(d, w, dim=0)
    return bool(cos.abs() >= RESCALE_COSINE)


def check_scope(patch: Patch, lifted: dict[str, str] | None = None) -> list[str]:
    """Scope-default violations before applying. ``lifted`` maps a rule name to its written rationale."""
    lifted = {k: v for k, v in (lifted or {}).items() if v and v.strip()}
    problems = []
    for t in patch.tensors():
        rule = frozen_rule(t)
        if rule and rule not in lifted:
            problems.append(f"{t} is frozen by default ({rule}); lift it with a written rationale")
    return problems
