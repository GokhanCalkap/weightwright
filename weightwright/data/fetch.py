"""Fetch pinned datasets, verify their file hashes and write normalized items.

Layout in the data directory::

    datasets/<name>/items.jsonl     normalized items (see normalize.py)
    datasets/<name>/dataset.json    source, revision, licence, verified file hashes, id-list hash, counts
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

from weightwright import __version__
from weightwright.config.settings import Settings
from weightwright.data import normalize
from weightwright.errors import IntegrityError, WwError
from weightwright.provenance.events import utc_now
from weightwright.provenance.hashing import sha256_file, sha256_ids

SOURCES_PATH = Path(__file__).resolve().parent / "sources.json"
ITEMS = "items.jsonl"
RECORD = "dataset.json"

Downloader = Callable[[str, str, str, Path], Path]


@cache
def _sources() -> dict:
    return json.loads(SOURCES_PATH.read_text(encoding="utf-8"))


def list_sources() -> dict[str, dict]:
    return dict(_sources()["datasets"])


def get_source(name: str) -> dict:
    src = list_sources()
    if name not in src:
        raise WwError(f"unknown dataset {name!r}", fix=f"use one of: {', '.join(sorted(src))}")
    return src[name]


def hf_download(repo_id: str, filename: str, revision: str, cache_dir: Path) -> Path:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            repo_type="dataset",
            cache_dir=str(cache_dir),
        )
    )


def read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    if path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    raise WwError(f"unsupported dataset file type: {path.name}")


# Formats whose files are too large to load at once: normalized by streaming, may write side files into the
# dataset folder (LiveCodeBench test cases).
STREAMING_FORMATS = {"livecodebench"}


def _normalize_streaming(src: dict, f: dict, local: Path, out: Path) -> list[dict[str, Any]]:
    fmt = src["format"]
    if fmt == "livecodebench":
        from weightwright.bench.livecodebench import normalize_lcb_file

        return list(normalize_lcb_file(local, f["release"], out))
    raise WwError(f"unknown streaming dataset format {fmt!r}")


def _normalize(src: dict, file_path: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fmt = src["format"]
    if fmt == "ifeval":
        return list(normalize.normalize_ifeval(rows))
    if fmt == "mmlu_pro":
        return list(normalize.normalize_mmlu_pro(rows, src["split"]))
    if fmt == "gsm8k":
        return list(normalize.normalize_gsm8k(rows, src["split"]))
    if fmt == "hendrycks_math":
        subject = file_path.split("/", 1)[0]
        return list(normalize.normalize_hendrycks_math(rows, src["split"], subject))
    if fmt == "math500":
        return list(normalize.normalize_math500(rows))
    if fmt == "svamp":
        part = "train" if "train" in file_path.rsplit("/", 1)[-1] else "test"
        return list(normalize.normalize_svamp(rows, part))
    raise WwError(f"unknown dataset format {fmt!r}")


def dataset_dir(settings: Settings, name: str) -> Path:
    return settings.datasets_dir / name


def fetch_dataset(name: str, settings: Settings, downloader: Downloader | None = None) -> dict:
    """Download (or reuse the cached copy of) a pinned dataset and write its normalized items and record."""
    src = get_source(name)
    downloader = downloader or hf_download
    hf_cache = settings.cache_dir / "hf"
    files_record = []
    items: list[dict[str, Any]] = []
    out = dataset_dir(settings, name)
    out.mkdir(parents=True, exist_ok=True)
    for f in src["files"]:
        local = downloader(src["repo_id"], f["path"], src["revision"], hf_cache)
        digest = sha256_file(local)
        if digest != f["sha256"]:
            raise IntegrityError(
                f"{name}: {f['path']} has sha256 {digest}, expected the pinned {f['sha256']}",
                fix="the upstream file changed or the download is corrupt; delete the cache and re-fetch, "
                "or re-check the pin in data/sources.json",
            )
        files_record.append({"path": f["path"], "sha256": digest, "size": local.stat().st_size})
        if src["format"] in STREAMING_FORMATS:
            items += _normalize_streaming(src, f, local, out)
        else:
            items += _normalize(src, f["path"], read_rows(local))

    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise IntegrityError(f"{name}: duplicate item ids after normalization")

    items_path = out / ITEMS
    with open(items_path, "w", encoding="utf-8", newline="\n") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    record = {
        "name": name,
        "source": {
            k: src[k] for k in ("repo_id", "revision", "licence", "licence_source", "upstream", "split")
        },
        "intended_use": src.get("intended_use"),
        "files": files_record,
        "n_items": len(items),
        "ids_sha256": sha256_ids(ids),
        "items_sha256": sha256_file(items_path),
        "missing_answers": sum(1 for it in items if not it["answer"]),
        "fetched_at": utc_now(),
        "tool_version": __version__,
    }
    (out / RECORD).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def load_record(settings: Settings, name: str) -> dict:
    path = dataset_dir(settings, name) / RECORD
    if not path.is_file():
        raise WwError(f"dataset {name!r} has not been fetched", fix=f"run `ww data fetch {name}`")
    return json.loads(path.read_text(encoding="utf-8"))


def load_items(settings: Settings, name: str, verify: bool = True) -> list[dict[str, Any]]:
    """Load normalized items. With ``verify`` the file hash is checked against the dataset record first."""
    record = load_record(settings, name)
    path = dataset_dir(settings, name) / ITEMS
    if verify and sha256_file(path) != record["items_sha256"]:
        raise IntegrityError(
            f"dataset {name}: {ITEMS} does not match its recorded hash",
            fix=f"run `ww data fetch {name}` again",
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
