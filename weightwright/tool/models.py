"""Find a model (a local folder or a Hugging Face repository) and refuse what cannot be edited, before any work."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from weightwright.errors import WwError
from weightwright.merge.checkpoint import INDEX, CheckpointReader, dtype_bytes
from weightwright.provenance.hashing import sha256_file

FLOAT_DTYPES = {"BF16", "F16", "F32", "F64"}
_HUB_ID = re.compile(r"^[\w.-]+/[\w.-]+(@[\w./-]+)?$")


@dataclass
class Model:
    """One checkpoint on disk and where it came from."""

    path: Path
    repo_id: str | None = None
    revision: str | None = None
    _hashes: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def name(self) -> str:
        return self.repo_id or self.path.resolve().name

    def weight_sha256(self) -> dict[str, str]:
        if not self._hashes:
            self._hashes = {f: sha256_file(self.path / f) for f in weight_files(self.path)}
        return self._hashes

    def identity(self) -> dict:
        """What a record says about this model. No local path: records are published with the model."""
        d: dict = {"repo_id": self.repo_id, "revision": self.revision}
        if self.repo_id is None:
            d = {"folder": self.name}
        return {**d, "weight_sha256": self.weight_sha256()}


def find_model(ref: str | Path | Model) -> Model:
    """``ref``: a folder, or ``owner/name`` / ``owner/name@revision`` on the Hugging Face Hub (downloaded into the
    normal Hugging Face cache)."""
    if isinstance(ref, Model):
        return ref
    path = Path(ref).expanduser()
    if path.is_dir():
        return Model(path)
    if not _HUB_ID.match(str(ref)) or path.exists():
        raise WwError(
            f"no model folder at {ref}",
            fix="give a folder with config.json and *.safetensors, or a Hugging Face id such as owner/name@revision",
        )
    from huggingface_hub import snapshot_download

    repo_id, _, revision = str(ref).partition("@")
    try:
        folder = snapshot_download(
            repo_id,
            revision=revision or None,
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja", "LICENSE*", "NOTICE*"],
            ignore_patterns=["*/*"],
        )
    except Exception as exc:
        raise WwError(
            f"could not download {ref} ({type(exc).__name__}: {str(exc).splitlines()[0]})",
            fix="check the id and your connection; for a gated model accept its terms and run `hf auth login`",
        ) from exc
    return Model(Path(folder), repo_id, Path(folder).name)


def weight_files(folder: Path) -> list[str]:
    index = folder / INDEX
    if index.is_file():
        return sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    return sorted(p.name for p in folder.glob("*.safetensors"))


def _check_files(folder: Path) -> None:
    if (folder / "adapter_config.json").is_file():
        raise WwError(
            f"{folder} is an adapter (LoRA), not a full model",
            fix="merge it into its base first (peft: merge_and_unload), save the result and use that folder",
        )
    files = weight_files(folder)
    if not files:
        other = sorted(p.name for p in folder.iterdir() if p.suffix in {".bin", ".gguf", ".pt", ".pth"})
        raise WwError(
            f"no safetensors weights in {folder}" + (f" (found {other[0]})" if other else ""),
            fix="save the model with transformers: model.save_pretrained(folder)",
        )
    missing = [f for f in files if not (folder / f).is_file()]
    if missing:
        raise WwError(f"{folder}: missing weight files {missing[:3]}", fix="download the model again")
    if not (folder / "config.json").is_file():
        raise WwError(f"{folder}: no config.json", fix="use a complete Hugging Face model folder")
    for f in files:
        size = (folder / f).stat().st_size
        with open(folder / f, "rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            try:
                header = json.loads(fh.read(n)) if n < size else None
            except ValueError:
                header = None
        ends = [t["data_offsets"][1] for k, t in (header or {}).items() if k != "__metadata__"]
        if header is None or size != 8 + n + max(ends, default=0):
            raise WwError(f"{folder / f} is damaged or incomplete", fix="download the file again")


def open_model(ref: str | Path | Model) -> tuple[Model, CheckpointReader]:
    """The model and a lazy reader of its tensors, after the checks that apply to every command."""
    m = find_model(ref)
    _check_files(m.path)
    reader = CheckpointReader(m.path)
    bad = sorted({t.dtype for t in reader.tensors.values()} - FLOAT_DTYPES)
    if bad or reader.config.get("quantization_config"):
        raise WwError(
            f"{m.name} is quantized or holds non-float tensors ({', '.join(bad) or 'quantization_config'})",
            fix="edit the full-precision model and quantize the result afterwards",
        )
    if reader.num_layers == 0:
        raise WwError(
            f"{m.name}: no decoder blocks named model.layers.N",
            fix="supported are decoder-only models with that naming (Llama, Mistral, Qwen, Gemma, SmolLM, ...)",
        )
    return m, reader


def open_pair(base, fine_tune) -> tuple[Model, CheckpointReader, Model, CheckpointReader]:
    b, rb = open_model(base)
    f, rf = open_model(fine_tune)
    kinds = [r.config.get("model_type") for r in (rb, rf)]
    if None not in kinds and kinds[0] != kinds[1]:
        raise WwError(
            f"different architectures: {b.name} is {kinds[0]}, {f.name} is {kinds[1]}",
            fix="the fine-tune must descend from this base model",
        )
    return b, rb, f, rf


def total_bytes(reader: CheckpointReader) -> int:
    return sum(t.numel * dtype_bytes(t.dtype) for t in reader.tensors.values())


def tokenizer_notes(base: Model, fine_tune: Model) -> list[str]:
    """Differences the user must know about: the edited model always takes the base's tokenizer and template."""

    def template(m: Model) -> str | None:
        jinja = m.path / "chat_template.jinja"
        if jinja.is_file():
            return jinja.read_text(encoding="utf-8").strip()
        cfg = m.path / "tokenizer_config.json"
        t = json.loads(cfg.read_text(encoding="utf-8")).get("chat_template") if cfg.is_file() else None
        return t.strip() if isinstance(t, str) else None

    def vocab(m: Model):
        p = m.path / "tokenizer.json"
        if not p.is_file():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        added = {t["content"]: t["id"] for t in d.get("added_tokens", [])}
        return d.get("model", {}).get("vocab"), added

    notes = []
    vb, vf = vocab(base), vocab(fine_tune)
    if vb and vf and vb != vf:
        notes.append("the tokenizers differ: token ids may mean different things, so results may be wrong")
    if template(base) != template(fine_tune):
        notes.append("the chat templates differ: the edited model uses the base's template")
    return notes
