"""Diagnostic primitives: critical tokens, component scoring by direct logit attribution, direction recovery,
closed-form repair candidates, and teacher-forced NLL (campaign step R4).

All outputs are compact and ranked, with effect sizes and standard errors, never raw tensors.

Direct logit attribution (DLA). The final logits are ``W_U · ((1 + γ) ⊙ h / rms(h))`` (Qwen3.5 RMSNorm). Holding
``rms(h)`` fixed, a component's output ``o`` adds ``W_U · ((1 + γ) ⊙ o) / rms(h)`` to the logits. At a critical
position (the model prefers a wrong token ``p`` over the reference ``r``) the component's score is its
contribution to ``logit[p] - logit[r]``: positive means it pushes toward the error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from weightwright.edits.patch import Intent
from weightwright.lab.capture import capture, component_weight_for


@dataclass
class TFText:
    """A teacher-forced text: token ids and the index where the scored part (e.g. the solution) starts."""

    id: str
    token_ids: list[int]
    start: int


def critical_positions(
    logits: torch.Tensor, ids: list[int], start: int, max_ref_logprob: float
) -> dict[str, Any]:
    """Positions t >= start where the model's top prediction for token t is not the reference token and the
    reference token's log-probability is below ``max_ref_logprob``. Returns index tensors on the logits device."""
    pred_logits = logits[start - 1 : len(ids) - 1]
    targets = torch.tensor(ids[start:], device=logits.device)
    logp = torch.log_softmax(pred_logits, -1)
    ref_lp = logp.gather(-1, targets[:, None])[:, 0]
    top = pred_logits.argmax(-1)
    crit = (top != targets) & (ref_lp < max_ref_logprob)
    rows = crit.nonzero().view(-1)
    return {
        "logit_rows": rows + start - 1,  # rows of `logits` (and of component outputs) that predict the token
        "ref": targets[rows],
        "pred": top[rows],
        "ref_logprob": ref_lp,
        "n_scored": int(targets.numel()),
    }


def _mean_se(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


@dataclass
class ScoreTable:
    rows: list[dict[str, Any]]
    n_texts: int
    n_critical: int
    n_scored: int
    how_to_read: str = (
        "score = mean push of the component toward the wrong token at critical positions, in logits "
        "(direct logit attribution). Large positive = likely cause. se is over texts."
    )
    critical_outputs: dict[str, torch.Tensor] = field(default_factory=dict, repr=False)
    critical_grads: torch.Tensor | None = field(default=None, repr=False)

    def top(self, k: int = 10) -> list[dict[str, Any]]:
        return self.rows[:k]


@torch.no_grad()
def score_components(
    model: Any,
    texts: list[TFText],
    max_ref_logprob: float = -1.0,
    keep_outputs_for: int = 3,
) -> ScoreTable:
    """Rank components by their direct logit attribution to the error at critical positions.

    Keeps the critical-position outputs of the ``keep_outputs_for`` top components (CPU, float32) for direction
    recovery.
    """
    unembed = model.lm_head.weight  # tied to embeddings
    gamma = 1.0 + model.model.norm.weight.float()
    per_text: dict[str, list[float]] = {}
    per_text_all: dict[str, list[float]] = {}
    outs_by_comp: dict[str, list[torch.Tensor]] = {}
    grads: list[torch.Tensor] = []
    n_crit = n_scored = 0
    for t in texts:
        cap = capture(model, t.token_ids)
        crit = critical_positions(cap.logits, t.token_ids, t.start, max_ref_logprob)
        n_scored += crit["n_scored"]
        rows = crit["logit_rows"]
        if rows.numel() == 0:
            continue
        n_crit += int(rows.numel())
        h = cap.final_resid[rows].float()
        inv_rms = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + model.model.norm.eps)
        g = (unembed[crit["pred"]].float() - unembed[crit["ref"]].float()) * gamma * inv_rms  # [n, hidden]
        grads.append(g.cpu())
        all_rows = torch.arange(t.start - 1, len(t.token_ids) - 1, device=cap.logits.device)
        for name, out in cap.outputs.items():
            o = out[rows].float()
            s = (o * g).sum(-1)
            per_text.setdefault(name, []).append(float(s.mean()))
            per_text_all.setdefault(name, []).append(float(out[all_rows].float().norm(dim=-1).mean()))
            outs_by_comp.setdefault(name, []).append(o.cpu())
    rows_out = []
    for name, vals in per_text.items():
        m, se = _mean_se(vals)
        rows_out.append(
            {
                "component": name,
                "score": m,
                "se": se,
                "z": m / se if se and se > 0 else float("nan"),
                "mean_output_norm": sum(per_text_all[name]) / len(per_text_all[name]),
            }
        )
    rows_out.sort(key=lambda r: r["score"], reverse=True)
    for i, r in enumerate(rows_out, start=1):
        r["rank"] = i
    keep = {r["component"]: torch.cat(outs_by_comp[r["component"]]) for r in rows_out[:keep_outputs_for]}
    return ScoreTable(
        rows_out,
        len(texts),
        n_crit,
        n_scored,
        critical_outputs=keep,
        critical_grads=torch.cat(grads) if grads else None,
    )


@torch.no_grad()
def recover_direction(outputs: torch.Tensor) -> dict[str, Any]:
    """Dominant direction of a component's outputs at critical positions (top right singular vector of the
    uncentered matrix, sign aligned with the mean). ``share`` = fraction of energy along it."""
    o = outputs.float()
    _, s, vh = torch.linalg.svd(o, full_matrices=False)
    d = vh[0]
    if float(d @ o.mean(0)) < 0:
        d = -d
    energy = s.pow(2)
    return {"direction": d, "share": float(energy[0] / energy.sum()), "singular_values": s[:5].tolist()}


@torch.no_grad()
def dla_weighted_direction(outputs: torch.Tensor, grads: torch.Tensor) -> dict[str, Any]:
    """Mean of a component's outputs weighted by how much each one pushes toward the error:
    ``d ∝ Σ_t max(s_t, 0) o_t`` with ``s_t = o_t · g_t``. It stays inside the span of the outputs (unlike an
    eigenvector of ``sym(Σ o gᵀ)``, which is pulled toward the gradient direction)."""
    o, g = outputs.float(), grads.float()
    s = (o * g).sum(-1).clamp(min=0)
    d = (s[:, None] * o).sum(0)
    return {"direction": d / d.norm(), "positive_share": float((s > 0).float().mean())}


@torch.no_grad()
def weight_outlier(weight: torch.Tensor) -> dict[str, Any]:
    """Weight-space signal: top singular vectors of a write matrix and how far the first stands out."""
    _, s, _ = torch.linalg.svd(weight.float(), full_matrices=False)
    return {"s1_over_s2": float(s[0] / s[1]), "top_singular_values": s[:5].tolist()}


@torch.no_grad()
def ablation_intent(model: Any, weights: Any, component: str, direction: torch.Tensor) -> Intent:
    """Closed-form repair (assisted mode): remove ``direction`` from everything the component writes.

    ``W ← W − d dᵀ W`` as a rank-1 intent: u = d, v = Wᵀd, scale = −1.
    """
    name = component_weight_for(model, component)
    w = weights[name].float()
    d = direction.float().to(w.device)
    d = d / d.norm()
    return Intent(name, "rank1", {"u": d.cpu(), "v": (w.T @ d).cpu(), "scale": torch.tensor(-1.0)})


def text_nll(model: Any, texts: list[TFText]) -> list[float]:
    """Mean negative log-likelihood (nats/token) of each text's scored part."""
    device = next(model.parameters()).device
    out = []
    with torch.inference_mode():
        for t in texts:
            ids = torch.tensor([t.token_ids], device=device)
            logits = model(input_ids=ids, use_cache=False).logits[0, t.start - 1 : -1].float()
            lp = torch.log_softmax(logits, -1).gather(-1, ids[0, t.start :, None])[:, 0]
            out.append(float(-lp.mean()))
    return out


def paired(a: list[float], b: list[float]) -> dict[str, float]:
    """Mean and SE of b − a over items."""
    d = [y - x for x, y in zip(a, b, strict=True)]
    m, se = _mean_se(d)
    return {"mean": m, "se": se, "n": len(d)}


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(a.detach().float().view(-1), b.detach().float().view(-1), dim=0)
    )


def score_components_total(
    model: Any,
    texts: list[TFText],
    max_ref_logprob: float = -1.0,
    keep_outputs_for: int = 3,
) -> ScoreTable:
    """Rank components by their **total** (direct + indirect) effect on the error at critical positions.

    For each component output ``o`` the score is ``o · ∂ℓ/∂o``, summed over critical positions, where ``ℓ`` is the
    NLL of the reference tokens there. To first order, it is how much the loss would drop if the component's
    output were removed (attribution patching to zero). The gradient flows through every later layer, so
    early-layer causes are visible, unlike direct logit attribution (``score_components``), which is also
    reported in the ``dla`` column.
    """
    from weightwright.lab.capture import component_modules

    device = next(model.parameters()).device
    mods = component_modules(model)
    unembed = model.lm_head.weight
    gamma = 1.0 + model.model.norm.weight.float()
    per_text: dict[str, list[float]] = {}
    per_text_dla: dict[str, list[float]] = {}
    outs_by_comp: dict[str, list[torch.Tensor]] = {}
    grads_dla: list[torch.Tensor] = []
    n_crit = n_scored = 0
    for t in texts:
        with torch.inference_mode():
            logits0 = (
                model(input_ids=torch.tensor([t.token_ids], device=device), use_cache=False).logits[0].float()
            )
        crit = critical_positions(logits0, t.token_ids, t.start, max_ref_logprob)
        n_scored += crit["n_scored"]
        rows = crit["logit_rows"]
        if rows.numel() == 0:
            continue
        n_crit += int(rows.numel())
        outs: dict[str, torch.Tensor] = {}
        final: dict[str, torch.Tensor] = {}
        hooks = []

        def keep(name: str, outs: dict = outs):
            def fn(_m, _inp, out):
                o = out[0] if isinstance(out, tuple) else out
                o.retain_grad()
                outs[name] = o

            return fn

        def embed_leaf(_m, _inp, out):
            return out.detach().requires_grad_(True)

        def norm_pre(_m, inp, final: dict = final):
            final["h"] = inp[0]

        hooks.append(model.model.embed_tokens.register_forward_hook(embed_leaf))
        hooks += [m.register_forward_hook(keep(n)) for n, m in mods.items()]
        hooks.append(model.model.norm.register_forward_pre_hook(norm_pre))
        try:
            with torch.enable_grad():
                logits = model(input_ids=torch.tensor([t.token_ids], device=device), use_cache=False).logits[
                    0
                ]
                lp = torch.log_softmax(logits[rows].float(), -1)
                loss = -lp.gather(-1, crit["ref"][:, None]).sum()
                loss.backward()
        finally:
            for h in hooks:
                h.remove()
        with torch.no_grad():
            h = final["h"][0, rows].float()
            inv_rms = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + model.model.norm.eps)
            g_dla = (unembed[crit["pred"]].float() - unembed[crit["ref"]].float()) * gamma * inv_rms
            grads_dla.append(g_dla.cpu())
            for name, o in outs.items():
                oc = o[0, rows].float()
                total = (oc * o.grad[0, rows].float()).sum(-1)
                per_text.setdefault(name, []).append(float(total.mean()))
                per_text_dla.setdefault(name, []).append(float((oc * g_dla).sum(-1).mean()))
                outs_by_comp.setdefault(name, []).append(oc.cpu())
        model.zero_grad(set_to_none=True)
    rows_out = []
    for name, vals in per_text.items():
        m, se = _mean_se(vals)
        dla_m, _ = _mean_se(per_text_dla[name])
        rows_out.append(
            {
                "component": name,
                "score": m,
                "se": se,
                "z": m / se if se and se > 0 else float("nan"),
                "dla": dla_m,
            }
        )
    rows_out.sort(key=lambda r: r["score"], reverse=True)
    for i, r in enumerate(rows_out, start=1):
        r["rank"] = i
    keep_out = {r["component"]: torch.cat(outs_by_comp[r["component"]]) for r in rows_out[:keep_outputs_for]}
    table = ScoreTable(
        rows_out,
        len(texts),
        n_crit,
        n_scored,
        critical_outputs=keep_out,
        critical_grads=torch.cat(grads_dla) if grads_dla else None,
    )
    table.how_to_read = (
        "score = first-order drop in the error loss (NLL of the reference tokens at critical positions) if the "
        "component's output were removed, through all later layers (attribution patching). dla = direct part only. "
        "Large positive score = likely cause. se is over texts."
    )
    return table
