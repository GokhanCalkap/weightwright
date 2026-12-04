"""Scales finer than one λ per tensor (M6 repair, editor request of 2026-11-10): a spectral split of a tensor's task
vector τ and row-wise scales, both for 2-D tensors.

``top = (r, α_top)``: the top-r singular directions of τ get α_top, the rest of τ gets the rule's α::

    θ = θ_b + α·(τ − τ_r) + α_top·τ_r        τ_r = rank-r truncation of τ

The directions come from the Gram matrix on the smaller side of τ (float64, ``eigh``): right singular vectors V when
the matrix has at least as many rows as columns (τ_r = τ V Vᵀ), else left singular vectors U (τ_r = U Uᵀ τ). The
projector does not depend on the sign of a vector, so the result is deterministic up to rounding.

``rows = (ids, α_rows)``: the listed rows get θ_b + α_rows·τ_row (the whole τ of that row, without the spectral
split); every other row follows the rule above. Meant for the embedding matrix (rows are token ids).

Everything runs on CPU in float32 over row chunks and is cast to the base's dtype, like the plain λ path, so a tensor
computed here is the same whether it is written to a checkpoint (``ww merge run``) or copied into a loaded model
(``ww repair probe``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from weightwright.errors import WwError


@dataclass
class Projector:
    side: str  # "right": τ_r = τ V Vᵀ; "left": τ_r = U (Uᵀ τ)
    vecs: Any  # V (n × r) or U (m × r), float32
    coef: Any | None  # left only: Uᵀ τ (r × n), float32
    sigma: list[float]  # the top-r singular values of τ
    energy_share: float  # their share of ‖τ‖²

    def info(self) -> dict:
        return {"side": self.side, "sigma": self.sigma, "energy_share": self.energy_share}


def _rows_per_chunk(w, chunk_elems: int) -> int:
    return max(1, chunk_elems // max(1, w[0].numel()))


def top_projector(wb, wf, r: int, chunk_elems: int = 1 << 24) -> Projector:
    """Top-r singular directions of τ = wf − wb (2-D, same shape; any stored dtype)."""
    import torch

    if wb.ndim != 2:
        raise WwError(f"'top' needs a 2-D tensor, got shape {tuple(wb.shape)}")
    m, n = wb.shape
    if not 1 <= r <= min(m, n):
        raise WwError(f"'top' r={r} outside 1..{min(m, n)} for shape {(m, n)}")
    if m >= n:
        gram = torch.zeros(n, n, dtype=torch.float64)
        rows = _rows_per_chunk(wb, chunk_elems)
        for s in range(0, m, rows):
            t = (wf[s : s + rows].float() - wb[s : s + rows].float()).double()
            gram += t.T @ t
        tau = None
    else:
        tau = wf.float() - wb.float()
        t64 = tau.double()
        gram = t64 @ t64.T
    evals, evecs = torch.linalg.eigh(gram)  # ascending
    total = float(evals.clamp_min(0).sum())
    top = evals[-r:].flip(0).clamp_min(0)
    vecs = evecs[:, -r:].flip(1).float().contiguous()
    share = float(top.sum()) / total if total > 0 else 0.0
    sigma = [float(x) for x in top.sqrt()]
    if tau is None:
        return Projector("right", vecs, None, sigma, share)
    return Projector("left", vecs, (vecs.T @ tau).contiguous(), sigma, share)


def merge_tensor(
    wb,
    wf,
    alpha: float,
    *,
    top: tuple[int, float] | None = None,
    rows: tuple[Any, float] | None = None,
    projector: Projector | None = None,
    chunk_elems: int = 1 << 24,
):
    """θ_b + scaled τ for one tensor, in the dtype of ``wb``. Returns ``(tensor, info)``; ``info`` is None for a
    plain λ. ``rows`` is ``(LongTensor of row indices, α_rows)``. ``projector``: a cached ``top_projector`` result."""
    import torch

    out_dtype = wb.dtype
    fine = wb.ndim == 2 and (top is not None or rows is not None)
    if not fine:
        if wb.ndim < 2 or wb.numel() <= chunk_elems:
            return torch.lerp(wb.float(), wf.float(), alpha).to(out_dtype), None
        out = torch.empty_like(wb)
        step = _rows_per_chunk(wb, chunk_elems)
        for s in range(0, wb.shape[0], step):
            out[s : s + step] = torch.lerp(wb[s : s + step].float(), wf[s : s + step].float(), alpha).to(
                out_dtype
            )
        return out, None

    info: dict[str, Any] = {}
    proj = None
    if top is not None:
        r, a_top = top
        proj = projector or top_projector(wb, wf, r, chunk_elems)
        if proj.vecs.shape[1] != r:
            raise WwError(f"cached projector has rank {proj.vecs.shape[1]}, asked {r}")
        info["top"] = {"r": r, "alpha": a_top, **proj.info()}
    ids = None
    if rows is not None:
        ids, a_rows = rows
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= wb.shape[0]):
            raise WwError(f"'rows' ids outside 0..{wb.shape[0] - 1}")
        info["rows"] = {"n": int(ids.numel()), "alpha": a_rows}
    out = torch.empty_like(wb)
    step = _rows_per_chunk(wb, chunk_elems)
    for s in range(0, wb.shape[0], step):
        b, f = wb[s : s + step].float(), wf[s : s + step].float()
        part = torch.lerp(b, f, alpha)
        if proj is not None and a_top != alpha:
            right = proj.side == "right"
            tr = ((f - b) @ proj.vecs) @ proj.vecs.T if right else proj.vecs[s : s + step] @ proj.coef
            part += (a_top - alpha) * tr
        if ids is not None:
            sel = ids[(ids >= s) & (ids < s + b.shape[0])] - s
            if sel.numel():
                part[sel] = torch.lerp(b[sel], f[sel], a_rows)
        out[s : s + step] = part.to(out_dtype)
    return out, info
