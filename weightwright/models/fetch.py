"""Download a pinned model snapshot into the data directory and verify it.

Layout::

    models/<model id>/<revision>/...        the snapshot files (config, tokenizer, safetensors)
    models/<model id>/<revision>/.ww-model.json   record: source, revision, licence, SHA-256 of every file

Pinned file hashes from the registry must match, or the fetch fails. Every other file is hashed and recorded, so a
manifest can cite the exact bytes that were loaded.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

from weightwright import __version__
from weightwright.config.settings import Settings
from weightwright.errors import IntegrityError, WwError
from weightwright.models.registry import ModelEntry, get_model
from weightwright.provenance.events import utc_now
from weightwright.provenance.hashing import sha256_file

RECORD = ".ww-model.json"
# Text-model files only; the vision preprocessors are kept because the chat template and processor may load them.
ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "LICENSE", "README.md"]

Snapshotter = Callable[[str, str, Path], Path]


def hf_snapshot(repo_id: str, revision: str, local_dir: Path, ignore: tuple[str, ...] = ()) -> Path:
    """``ignore``: file patterns left out (a registry entry's ``ignore``, e.g. a second copy of the weights)."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(local_dir),
            allow_patterns=ALLOW_PATTERNS,
            ignore_patterns=list(ignore) or None,
        )
    )


def model_dir(settings: Settings, entry: ModelEntry) -> Path:
    if entry.provider != "huggingface" or not entry.revision:
        raise WwError(f"{entry.id} is not a downloadable open-weight model")
    return settings.models_dir / entry.id / entry.revision


def fetch_model(model_id: str, settings: Settings, snapshotter: Snapshotter | None = None) -> dict:
    entry = get_model(model_id)
    target = model_dir(settings, entry)
    target.mkdir(parents=True, exist_ok=True)
    if snapshotter is None:
        hf_snapshot(entry.repo_id, entry.revision, target, entry.ignore)
    else:
        snapshotter(entry.repo_id, entry.revision, target)
    files = {}
    for p in sorted(target.rglob("*")):
        if not p.is_file() or p.name == RECORD or ".cache" in p.relative_to(target).parts:
            continue
        files[p.relative_to(target).as_posix()] = {"sha256": sha256_file(p), "size": p.stat().st_size}
    for name, pin in entry.files.items():
        got = files.get(name)
        if got is None:
            raise IntegrityError(f"{model_id}: pinned file {name} was not downloaded")
        if got["sha256"] != pin["sha256"]:
            raise IntegrityError(
                f"{model_id}: {name} has sha256 {got['sha256']}, expected the pinned {pin['sha256']}",
                fix="delete the model folder and fetch again; if it persists, re-check the pin",
            )
    record = {
        "id": model_id,
        "repo_id": entry.repo_id,
        "revision": entry.revision,
        "licence": entry.licence,
        "path": str(target),
        "files": files,
        "pinned_files_verified": sorted(entry.files),
        "fetched_at": utc_now(),
        "tool_version": __version__,
    }
    (target / RECORD).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def load_model_record(settings: Settings, model_id: str, verify: bool = False) -> dict:
    """The fetch record. With ``verify`` every file is re-hashed (slow for large models)."""
    entry = get_model(model_id)
    path = model_dir(settings, entry) / RECORD
    if not path.is_file():
        raise WwError(f"model {model_id} has not been fetched", fix=f"run `ww model fetch {model_id}`")
    record = json.loads(path.read_text(encoding="utf-8"))
    if verify:
        base = path.parent
        for name, meta in record["files"].items():
            if sha256_file(base / name) != meta["sha256"]:
                raise IntegrityError(f"{model_id}: {name} changed since it was fetched")
    return record
