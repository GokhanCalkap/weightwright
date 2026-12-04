"""Export an edited model as a full checkpoint folder (for vLLM, which loads weights from disk).

Unchanged files are copied; each safetensors shard is rewritten with the changed tensors replaced. The result's
file hashes are returned so a manifest can cite exactly what was served.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from weightwright.errors import WwError
from weightwright.provenance.hashing import sha256_file


def _shards(model_dir: Path) -> list[str]:
    idx = model_dir / "model.safetensors.index.json"
    if idx.is_file():
        return sorted(set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values()))
    return sorted(p.name for p in model_dir.glob("*.safetensors"))


def export_checkpoint(base_dir: str | Path, out_dir: str | Path, changed: Mapping[str, torch.Tensor]) -> dict:
    """Write ``out_dir`` = ``base_dir`` with the tensors in ``changed`` (checkpoint names) replaced."""
    base_dir, out_dir = Path(base_dir), Path(out_dir)
    if out_dir.exists():
        raise WwError(f"{out_dir} already exists", fix="export to a new folder (versions are immutable)")
    out_dir.mkdir(parents=True)
    shards = _shards(base_dir)
    for f in base_dir.iterdir():
        if f.is_file() and f.name not in shards and not f.name.startswith(".ww-"):
            shutil.copy2(f, out_dir / f.name)
    remaining = set(changed)
    for shard in shards:
        with safe_open(str(base_dir / shard), framework="pt") as fh:
            metadata = fh.metadata()
        tensors = load_file(str(base_dir / shard))
        for name in list(tensors):
            if name in changed:
                new = changed[name].detach().to("cpu")
                if new.shape != tensors[name].shape or new.dtype != tensors[name].dtype:
                    raise WwError(f"{name}: changed tensor has shape/dtype {new.shape}/{new.dtype}, "
                                  f"checkpoint has {tensors[name].shape}/{tensors[name].dtype}")  # fmt: skip
                tensors[name] = new.contiguous()
                remaining.discard(name)
        save_file(tensors, str(out_dir / shard), metadata=metadata)
    if remaining:
        shutil.rmtree(out_dir)
        raise WwError(f"tensors not found in the checkpoint: {sorted(remaining)[:5]}")
    files = {p.name: sha256_file(p) for p in sorted(out_dir.iterdir()) if p.is_file()}
    return {"path": str(out_dir), "changed_tensors": sorted(changed), "files": files}
