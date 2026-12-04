"""Online re-check of registry pins against the Hugging Face Hub."""

from __future__ import annotations

from typing import Any

from weightwright.models.registry import ModelEntry


def _card_licence(info: Any) -> str | None:
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None)
    if card is None:
        return None
    lic = card.get("license") if hasattr(card, "get") else getattr(card, "license", None)
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    return lic


def check_entry(entry: ModelEntry, api: Any | None = None) -> dict:
    """Compare one registry entry with the Hub. Returns a result dict with a list of problems."""
    result: dict[str, Any] = {
        "id": entry.id,
        "repo_id": entry.repo_id,
        "revision": entry.revision,
        "problems": [],
    }
    if entry.provider != "huggingface":
        result["skipped"] = "not a Hugging Face model"
        return result
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    try:
        info = api.model_info(entry.repo_id, revision=entry.revision, files_metadata=True)
    except Exception as exc:
        result["problems"].append(
            f"cannot read {entry.repo_id}@{entry.revision}: {type(exc).__name__}: {exc}"
        )
        return result
    if getattr(info, "sha", None) != entry.revision:
        result["problems"].append(
            f"hub resolved revision {getattr(info, 'sha', None)}, expected {entry.revision}"
        )
    lic = _card_licence(info)
    result["hub_licence"] = lic
    if lic and lic.lower() != entry.licence.lower():
        result["problems"].append(f"licence on hub is {lic!r}, registry says {entry.licence!r}")
    siblings = {s.rfilename: s for s in (getattr(info, "siblings", None) or [])}
    for name, meta in entry.files.items():
        s = siblings.get(name)
        if s is None:
            result["problems"].append(f"file {name} not found on hub")
            continue
        lfs = getattr(s, "lfs", None)
        sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        if sha != meta["sha256"]:
            result["problems"].append(f"file {name}: hub sha256 {sha}, registry {meta['sha256']}")
        if getattr(s, "size", None) not in (None, meta.get("size")):
            result["problems"].append(f"file {name}: hub size {s.size}, registry {meta.get('size')}")
    try:
        latest = api.model_info(entry.repo_id).sha
        result["latest_revision"] = latest
        result["newer_revision_available"] = latest != entry.revision
    except Exception:
        result["latest_revision"] = None
    return result
