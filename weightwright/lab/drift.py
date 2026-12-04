"""Drift: KL divergence between two model versions on fixed texts.

The model is switched between versions in place (bit-exact patch apply/revert), so only one copy is in memory.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from weightwright.lab.scoring import TFText


@torch.no_grad()
def kl_between(
    model: Any, texts: list[TFText], to_b: Callable[[], None], to_a: Callable[[], None]
) -> dict[str, Any]:
    """Mean per-token KL(B || A) over the scored part of each text, and top-1 agreement.

    The model must be at version A on entry; it is back at A on exit. ``to_b``/``to_a`` switch versions.
    """
    device = next(model.parameters()).device
    per_text, agree, n_tok = [], 0, 0
    for t in texts:
        ids = torch.tensor([t.token_ids], device=device)
        la = torch.log_softmax(model(input_ids=ids, use_cache=False).logits[0, t.start - 1 : -1].float(), -1)
        to_b()
        try:
            lb = torch.log_softmax(
                model(input_ids=ids, use_cache=False).logits[0, t.start - 1 : -1].float(), -1
            )
        finally:
            to_a()
        kl = (lb.exp() * (lb - la)).sum(-1)
        per_text.append(float(kl.mean()))
        agree += int((la.argmax(-1) == lb.argmax(-1)).sum())
        n_tok += int(kl.numel())
    n = len(per_text)
    mean = sum(per_text) / n
    se = (sum((x - mean) ** 2 for x in per_text) / (n - 1) / n) ** 0.5 if n > 1 else float("nan")
    return {"kl_mean": mean, "kl_se": se, "top1_agreement": agree / n_tok, "texts": n, "tokens": n_tok}
