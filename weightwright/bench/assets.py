"""Pinned non-Hugging-Face files for the evaluation suite (``assets.json``): NLTK tokenizer data, EvalPlus releases.

Layout in the data directory::

    assets/<name>/<file>          the verified download
    assets/<unpack.into>          the unpacked copy (zip folder or gunzipped file)
    assets/<name>/asset.json      url, sha256, size, unpacked hash, fetch time
"""

from __future__ import annotations

import gzip
import json
import shutil
import urllib.request
import zipfile
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

from weightwright.config.settings import Settings
from weightwright.errors import IntegrityError, WwError
from weightwright.provenance.events import utc_now
from weightwright.provenance.hashing import sha256_file

ASSETS_PATH = Path(__file__).resolve().parent / "assets.json"
IMAGES_PATH = Path(__file__).resolve().parent / "images.json"
RECORD = "asset.json"

Downloader = Callable[[str, Path], None]


@cache
def _assets() -> dict:
    return json.loads(ASSETS_PATH.read_text(encoding="utf-8"))["assets"]


@cache
def _images() -> dict:
    return json.loads(IMAGES_PATH.read_text(encoding="utf-8"))["images"]


def get_asset(name: str) -> dict:
    a = _assets()
    if name not in a:
        raise WwError(f"unknown asset {name!r}", fix=f"use one of: {', '.join(sorted(a))}")
    return a[name]


def list_assets() -> dict[str, dict]:
    return dict(_assets())


def image(name: str) -> str:
    """The digest-pinned image reference for a grader (``images.json``)."""
    imgs = _images()
    if name not in imgs:
        raise WwError(f"unknown sandbox image {name!r}", fix=f"use one of: {', '.join(sorted(imgs))}")
    return imgs[name]["image"]


def list_images() -> dict[str, dict]:
    return dict(_images())


def assets_dir(settings: Settings) -> Path:
    return settings.data_dir / "assets"


def _http_download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "weightwright-asset-fetch"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
        shutil.copyfileobj(resp, fh)


def fetch_asset(name: str, settings: Settings, downloader: Downloader | None = None) -> dict[str, Any]:
    """Download (or reuse) a pinned asset, check its hash, unpack it and write its record."""
    a = get_asset(name)
    root = assets_dir(settings)
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    local = folder / a["url"].rsplit("/", 1)[-1]
    if not local.is_file() or sha256_file(local) != a["sha256"]:
        tmp = local.with_suffix(local.suffix + ".part")
        (downloader or _http_download)(a["url"], tmp)
        digest = sha256_file(tmp)
        if digest != a["sha256"]:
            tmp.unlink(missing_ok=True)
            raise IntegrityError(
                f"asset {name}: download has sha256 {digest}, expected the pinned {a['sha256']}",
                fix="the upstream file changed; re-check the pin in weightwright/bench/assets.json",
            )
        tmp.replace(local)
    record: dict[str, Any] = {
        "name": name,
        "url": a["url"],
        "sha256": a["sha256"],
        "size": local.stat().st_size,
        "licence": a.get("licence"),
        "fetched_at": utc_now(),
    }
    unpack = a.get("unpack")
    if unpack:
        target = root / unpack["into"]
        if unpack["kind"] == "zip":
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(local) as zf:
                for member in zf.namelist():  # refuse paths that leave the target folder
                    dest = (target / member).resolve()
                    if not str(dest).startswith(str(target.resolve())):
                        raise IntegrityError(f"asset {name}: zip member {member!r} escapes the target folder")
                zf.extractall(target)
        elif unpack["kind"] == "gunzip":
            target.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(local, "rb") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            digest = sha256_file(target)
            if unpack.get("sha256") and digest != unpack["sha256"]:
                raise IntegrityError(
                    f"asset {name}: unpacked file has sha256 {digest}, expected {unpack['sha256']}"
                )
            record["unpacked_sha256"] = digest
        else:
            raise WwError(f"asset {name}: unknown unpack kind {unpack['kind']!r}")
        record["unpacked"] = str(target)
    (folder / RECORD).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def asset_path(settings: Settings, name: str) -> Path:
    """Path of a fetched asset's unpacked copy (or of the download when it is not unpacked)."""
    a = get_asset(name)
    rec = assets_dir(settings) / name / RECORD
    if not rec.is_file():
        raise WwError(f"asset {name!r} has not been fetched", fix=f"run `ww suite fetch {name}`")
    if a.get("unpack"):
        return assets_dir(settings) / a["unpack"]["into"]
    return assets_dir(settings) / name / a["url"].rsplit("/", 1)[-1]


def nltk_data_dir(settings: Settings) -> Path:
    """Folder to put on ``NLTK_DATA`` (holds ``tokenizers/punkt_tab``)."""
    return asset_path(settings, "nltk-punkt-tab").parent
