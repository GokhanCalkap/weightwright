"""Lazy reader for a safetensors checkpoint folder, with layout-free tensor keys.

Qwen3.5 checkpoints come in several layouts (``RESEARCH.md`` §15.2): the official image-text-to-text one keeps the
text model under ``model.language_model.*`` next to ``model.visual.*`` and ``mtp.*``; many fine-tunes are text-only
and use ``model.*``; some drop the MTP head. A key names the same weight in every layout:

    model.language_model.layers.3.mlp.up_proj.weight  ->  text:layers.3.mlp.up_proj.weight
    model.layers.3.mlp.up_proj.weight                 ->  text:layers.3.mlp.up_proj.weight
    model.visual.blocks.0.attn.qkv.weight             ->  visual:blocks.0.attn.qkv.weight
    lm_head.weight                                    ->  head:weight
    mtp.fc.weight                                     ->  mtp:fc.weight

Only the folder's own weight files are read (the index, or top-level ``*.safetensors``); sub-folders such as a
published LoRA adapter (``lora/``) or an extra MTP file (``mtp/``) are not part of the checkpoint.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from weightwright.errors import WwError

INDEX = "model.safetensors.index.json"
_LAYER_RE = re.compile(r"^text:layers\.(\d+)\.")


def canonical_key(name: str) -> str:
    if name.startswith("model.language_model."):
        return "text:" + name[len("model.language_model.") :]
    if name.startswith("model.visual."):
        return "visual:" + name[len("model.visual.") :]
    if name.startswith("model."):
        return "text:" + name[len("model.") :]
    if name.startswith("lm_head."):
        return "head:" + name[len("lm_head.") :]
    if name.startswith("mtp."):
        return "mtp:" + name[len("mtp.") :]
    return "other:" + name


def layer_index(key: str) -> int | None:
    """Decoder block index of a text tensor (``text:layers.N.…``), else None (embeddings, norm, head, MTP, vision)."""
    m = _LAYER_RE.match(key)
    return int(m.group(1)) if m else None


@dataclass(frozen=True)
class TensorInfo:
    name: str  # name in this checkpoint
    key: str
    file: str
    dtype: str  # safetensors dtype string, e.g. "BF16", "F32"
    shape: tuple[int, ...]

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n


_DTYPE_BYTES = {
    "F64": 8,
    "F32": 4,
    "BF16": 2,
    "F16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


def dtype_bytes(dtype: str) -> int:
    return _DTYPE_BYTES.get(dtype, 4)


def _read_header(path: Path) -> dict:
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        return json.loads(fh.read(n))


class CheckpointReader:
    """Header-only index of a checkpoint folder; tensors are read one at a time (memory-mapped)."""

    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir)
        if not self.dir.is_dir():
            raise WwError(f"checkpoint folder {self.dir} does not exist")
        idx = self.dir / INDEX
        if idx.is_file():
            files = sorted(set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values()))
        else:
            files = sorted(p.name for p in self.dir.glob("*.safetensors"))
        if not files:
            raise WwError(f"no safetensors weights in {self.dir}")
        self.files = files
        self.tensors: dict[str, TensorInfo] = {}  # by key
        for f in files:
            for name, meta in _read_header(self.dir / f).items():
                if name == "__metadata__":
                    continue
                key = canonical_key(name)
                if key in self.tensors:
                    raise WwError(
                        f"{self.dir}: {name} and {self.tensors[key].name} map to the same key {key}",
                        fix="the checkpoint mixes two layouts; check its weight files",
                    )
                self.tensors[key] = TensorInfo(name, key, f, meta["dtype"], tuple(meta["shape"]))
        self._handles: dict[str, object] = {}
        self.config = self._read_json("config.json")

    def _read_json(self, name: str) -> dict:
        p = self.dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    @property
    def tie_word_embeddings(self) -> bool:
        cfg = self.config
        if "tie_word_embeddings" in cfg:
            return bool(cfg["tie_word_embeddings"])
        return bool(cfg.get("text_config", {}).get("tie_word_embeddings", False))

    @property
    def num_layers(self) -> int:
        """Decoder blocks, from the weights (config layouts differ between checkpoints)."""
        idx = [i for i in (layer_index(k) for k in self.tensors) if i is not None]
        return max(idx) + 1 if idx else 0

    def keys(self) -> list[str]:
        return list(self.tensors)

    def get(self, key: str):
        """The tensor as stored (CPU, original dtype)."""
        from safetensors import safe_open

        info = self.tensors[key]
        fh = self._handles.get(info.file)
        if fh is None:
            fh = safe_open(str(self.dir / info.file), framework="pt")
            self._handles[info.file] = fh
        return fh.get_tensor(info.name)

    def iter_in_file_order(self) -> Iterator[TensorInfo]:
        order = {f: i for i, f in enumerate(self.files)}
        yield from sorted(self.tensors.values(), key=lambda t: (order[t.file], t.name))

    def close(self) -> None:
        self._handles.clear()

    def model_record(self) -> dict | None:
        """The ``ww model fetch`` record of this folder, if it is a fetched snapshot."""
        rec = self._read_json(".ww-model.json")
        if not rec:
            return None
        return {k: rec.get(k) for k in ("id", "repo_id", "revision", "licence")} | {
            "weight_sha256": {f: rec.get("files", {}).get(f, {}).get("sha256") for f in self.files}
        }
