"""Where a fine-tune changed its base: per-tensor statistics of the task vector τ = θ_f − θ_b (the editor's "map",
weight side; ``docs/PLAN.md`` §5.4).

For every shared tensor: its size, ‖θ_b‖, ‖τ‖, the relative change ‖τ‖/‖θ_b‖, the largest |τ|, the share of
entries that changed, and cos(θ_b, τ) (negative: the fine-tune shrank the weights, positive: it grew them). For 2-D
tensors up to ``spectrum_max_elems`` also the spectrum of τ: the share of ‖τ‖² in the top 1 / 8 / 64 singular values
and the effective rank exp(H) of the normalized squared singular values (a low value means a low-rank change).
Aggregates sum the squares per decoder block, per block part (attention, MLP, norms) and per module type.

Read only, CPU, one tensor at a time (memory-mapped reads; large tensors in row chunks for the norms).
"""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from pathlib import Path

from weightwright.merge.checkpoint import CheckpointReader, layer_index
from weightwright.merge.pair import plan_pair

_BLOCK_PREFIX = re.compile(r"^text:layers\.\d+\.")


def module_name(key: str) -> str:
    """``text:layers.3.mlp.up_proj.weight`` -> ``mlp.up_proj.weight``; other keys unchanged."""
    return _BLOCK_PREFIX.sub("", key)


def block_part(key: str) -> str:
    m = module_name(key)
    if layer_index(key) is None:
        return "outside"
    if "attn" in m:
        return "attention"
    if "mlp" in m:
        return "mlp"
    if "norm" in m:
        return "norm"
    return "other"


def _tensor_stats(wb, wf, spectrum_max_elems: int, chunk_elems: int) -> dict:
    import torch

    rows = max(1, chunk_elems // max(1, wb[0].numel())) if wb.ndim >= 2 else wb.shape[0]
    sb = sd = dot = 0.0
    max_abs = 0.0
    changed = 0
    for s in range(0, wb.shape[0], rows):
        b = wb[s : s + rows].float()
        d = wf[s : s + rows].float() - b
        sb += float((b * b).sum())
        sd += float((d * d).sum())
        dot += float((b * d).sum())
        if d.numel():
            max_abs = max(max_abs, float(d.abs().max()))
        changed += int((d != 0).sum())
    nb, nd = math.sqrt(sb), math.sqrt(sd)
    out = {
        "norm_base": nb,
        "norm_delta": nd,
        "rel_delta": nd / nb if nb > 0 else None,
        "max_abs_delta": max_abs,
        "changed_share": changed / wb.numel() if wb.numel() else 0.0,
        "cos_base_delta": dot / (nb * nd) if nb > 0 and nd > 0 else None,
        "sq_base": sb,
        "sq_delta": sd,
    }
    if wb.ndim == 2 and wb.numel() <= spectrum_max_elems and nd > 0:
        d = wf.float() - wb.float()
        s = torch.linalg.svdvals(d).double()
        e = s * s
        tot = float(e.sum())
        p = e / tot
        p = p[p > 0]
        out.update(
            top1_energy=float(e[:1].sum()) / tot,
            top8_energy=float(e[:8].sum()) / tot,
            top64_energy=float(e[:64].sum()) / tot,
            effective_rank=float(torch.exp(-(p * p.log()).sum())),
            max_rank=min(wb.shape),
        )
    return out


def delta_stats(
    base_dir: str | Path,
    ft_dir: str | Path,
    *,
    spectrum: bool = True,
    spectrum_max_elems: int = 64 * 1024**2,
    chunk_elems: int = 1 << 24,
) -> dict:
    """Statistics of θ_f − θ_b for every shared tensor, plus aggregates. Padded vocabulary rows of the fine-tune are
    left out (the merge drops them too)."""
    t0 = time.monotonic()
    base, ft = CheckpointReader(base_dir), CheckpointReader(ft_dir)
    plan = plan_pair(base, ft)
    base_rows = {k: br for k, br, _ in plan.extra_vocab_rows}
    rows = []
    try:
        for key in sorted(plan.shared, key=lambda k: (layer_index(k) is None, layer_index(k) or 0, k)):
            wb = base.get(key)
            wf = ft.get(key)
            if key in base_rows:
                wf = wf[: base_rows[key]]
            st = _tensor_stats(wb, wf, spectrum_max_elems if spectrum else 0, chunk_elems)
            rows.append(
                {
                    "key": key,
                    "layer": layer_index(key),
                    "module": module_name(key),
                    "part": block_part(key),
                    "shape": list(wb.shape),
                    "numel": wb.numel(),
                    **st,
                }
            )
    finally:
        base.close()
        ft.close()

    def agg(group) -> list[dict]:
        acc: dict = defaultdict(lambda: {"sq_base": 0.0, "sq_delta": 0.0, "numel": 0, "tensors": 0})
        for r in rows:
            g = group(r)
            if g is None:
                continue
            a = acc[g]
            a["sq_base"] += r["sq_base"]
            a["sq_delta"] += r["sq_delta"]
            a["numel"] += r["numel"]
            a["tensors"] += 1
        out = []
        for g, a in acc.items():
            nb, nd = math.sqrt(a["sq_base"]), math.sqrt(a["sq_delta"])
            out.append(
                {
                    "group": g,
                    "norm_base": nb,
                    "norm_delta": nd,
                    "rel_delta": nd / nb if nb > 0 else None,
                    "rms_delta": math.sqrt(a["sq_delta"] / a["numel"]) if a["numel"] else 0.0,
                    "numel": a["numel"],
                    "tensors": a["tensors"],
                }
            )
        return sorted(out, key=lambda x: str(x["group"]))

    total_sq = sum(r["sq_delta"] for r in rows) or 1.0
    for r in rows:
        r["delta_energy_share"] = r["sq_delta"] / total_sq
    return {
        "kind": "delta-stats",
        "base": {"path": str(base.dir), "fetched": base.model_record()},
        "fine_tune": {"path": str(ft.dir), "fetched": ft.model_record()},
        "plan": plan.summary(),
        "layers": base.num_layers,
        "spectrum": spectrum,
        "tensors": rows,
        "by_layer": agg(lambda r: r["layer"]),
        "by_layer_part": agg(lambda r: None if r["layer"] is None else f"{r['layer']:02d}:{r['part']}"),
        "by_module": agg(lambda r: r["module"]),
        "by_part": agg(lambda r: r["part"]),
        "seconds": round(time.monotonic() - t0, 1),
        "note": "delta = fine-tune minus base; sq_* are sums of squares; energy share = share of the total ‖τ‖²",
    }


CSV_COLUMNS = [
    "key",
    "layer",
    "module",
    "part",
    "numel",
    "norm_base",
    "norm_delta",
    "rel_delta",
    "delta_energy_share",
    "max_abs_delta",
    "changed_share",
    "cos_base_delta",
    "top1_energy",
    "top8_energy",
    "top64_energy",
    "effective_rank",
    "max_rank",
]


def to_csv(stats: dict) -> str:
    lines = [",".join(CSV_COLUMNS)]
    for r in stats["tensors"]:
        cells = []
        for c in CSV_COLUMNS:
            v = r.get(c)
            cells.append("" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v)))
        lines.append(",".join(cells))
    return "\n".join(lines) + "\n"
