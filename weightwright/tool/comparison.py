"""``compare``: do two checkpoints match tensor by tensor, and where did the fine-tune change the base?"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from weightwright.errors import WwError
from weightwright.merge.pair import plan_pair
from weightwright.merge.stats import delta_stats, to_csv
from weightwright.tool.models import open_pair, tokenizer_notes


def compare(base: Any, fine_tune: Any, out: str | Path | None = None, *, spectrum: bool = False) -> dict:
    """Match the pair and measure the fine-tune's change per block and part. ``spectrum`` adds singular values of every
    matrix (slow on large models). ``out``: a new folder for ``compare.json`` and ``tensors.csv``."""
    if out is not None and Path(out).exists():
        raise WwError(f"{out} already exists", fix="choose a new folder")
    b, rb, f, rf = open_pair(base, fine_tune)
    pair = plan_pair(rb, rf)
    result = {
        "base": b.name,
        "fine_tune": f.name,
        "model_type": rb.config.get("model_type"),
        "blocks": rb.num_layers,
        "tied_embeddings": rb.tie_word_embeddings,
        "pair": pair.summary(),
        "problems": pair.problems(),
        "notes": tokenizer_notes(b, f),
    }
    if pair.shape_mismatch or not pair.shared:
        return result
    stats = delta_stats(b.path, f.path, spectrum=spectrum)
    total = sum(r["sq_delta"] for r in stats["tensors"])
    if total == 0:
        result["notes"].append("the two models have identical weights: there is nothing to repair")
    for m in ("base", "fine_tune"):
        stats[m] = {"name": result[m]}  # no local paths in files that may be shared
    result |= {
        "by_part": stats["by_part"],
        "by_block": stats["by_layer"],
        "by_block_part": stats["by_layer_part"],
        "changed_tensors": sum(r["sq_delta"] > 0 for r in stats["tensors"]),
    }
    if out is not None:
        folder = Path(out)
        folder.mkdir(parents=True)
        (folder / "compare.json").write_text(
            json.dumps({**result, "tensors": stats["tensors"]}, indent=2) + "\n", encoding="utf-8"
        )
        (folder / "tensors.csv").write_text(to_csv(stats), encoding="utf-8")
    return result
