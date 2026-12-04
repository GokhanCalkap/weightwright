"""Model registry: pinned revisions, file hashes and licence flags.

Every model the tool may load or use as a teacher is listed in ``registry.json`` with a pinned revision and an
``output_use`` flag. The teacher gate (D21) refuses a teacher whose flag is ``unknown`` or ``forbidden``, and a
``gated`` teacher unless the user's authorization has been recorded.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from weightwright.errors import LicenceError, WwError

REGISTRY_PATH = Path(__file__).resolve().parent / "registry.json"
OUTPUT_USE = ("allowed", "gated", "forbidden", "unknown")
# reference: a related checkpoint used as material (a fine-tune to repair, a parent for the delta map); never loaded
# as a teacher.
ROLES = ("student", "teacher", "reference")
_SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ModelEntry:
    id: str
    provider: str
    licence: str
    output_use: str
    roles: tuple[str, ...]
    repo_id: str | None = None
    revision: str | None = None
    family: str | None = None
    notes: str = ""
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    ignore: tuple[str, ...] = ()  # file patterns of the repository that are not downloaded

    @property
    def pinned(self) -> bool:
        return self.provider != "huggingface" or bool(self.revision and _SHA1_RE.match(self.revision))


@cache
def _raw() -> dict:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def load_registry() -> dict[str, ModelEntry]:
    out: dict[str, ModelEntry] = {}
    for mid, e in _raw()["models"].items():
        out[mid] = ModelEntry(
            id=mid,
            provider=e["provider"],
            licence=e["licence"],
            output_use=e["output_use"],
            roles=tuple(e["roles"]),
            repo_id=e.get("repo_id"),
            revision=e.get("revision"),
            family=e.get("family"),
            notes=e.get("notes", ""),
            files=e.get("files", {}),
            ignore=tuple(e.get("ignore", ())),
        )
    return out


def registry_meta() -> dict:
    raw = _raw()
    return {"checked": raw["checked"], "check_source": raw["check_source"]}


def get_model(model_id: str) -> ModelEntry:
    reg = load_registry()
    if model_id not in reg:
        raise WwError(
            f"model {model_id!r} is not in the registry",
            fix=f"use one of: {', '.join(sorted(reg))}, or add a pinned entry to {REGISTRY_PATH.name}",
        )
    return reg[model_id]


def validate_registry(reg: dict[str, ModelEntry] | None = None) -> list[str]:
    """Static checks on the registry file. An empty list means it is well-formed."""
    problems: list[str] = []
    for mid, e in (reg or load_registry()).items():
        if e.output_use not in OUTPUT_USE:
            problems.append(f"{mid}: output_use {e.output_use!r} is not one of {OUTPUT_USE}")
        for role in e.roles:
            if role not in ROLES:
                problems.append(f"{mid}: role {role!r} is not one of {ROLES}")
        if e.provider == "huggingface":
            if not e.repo_id:
                problems.append(f"{mid}: missing repo_id")
            if not e.pinned:
                problems.append(f"{mid}: revision is not a pinned 40-character commit hash")
        for name, meta in e.files.items():
            if not _SHA256_RE.match(str(meta.get("sha256", ""))):
                problems.append(f"{mid}: file {name} has no valid sha256")
        if ("student" in e.roles or "reference" in e.roles) and e.provider != "huggingface":
            problems.append(f"{mid}: a student or reference must be a local open-weight model")
    return problems


def validate_authorization(record: dict | None) -> list[str]:
    """Check a user's authorization record for a gated teacher (D21). Empty list means it is complete."""
    if not record:
        return ["no authorization record"]
    problems = []
    if record.get("confirmed_by_user") is not True:
        problems.append("confirmed_by_user must be true")
    for key in ("statement", "date", "provider"):
        if not str(record.get(key, "")).strip():
            problems.append(f"missing {key}")
    return problems


def check_teacher(model_id: str, authorization: dict | None = None) -> ModelEntry:
    """Return the entry if the model may be used as a teacher, else raise ``LicenceError``."""
    e = get_model(model_id)
    if "teacher" not in e.roles:
        raise LicenceError(f"{model_id} is not registered for the teacher role")
    if e.output_use == "allowed":
        if not e.pinned:
            raise LicenceError(f"{model_id} has no pinned revision", fix="pin a revision in the registry")
        return e
    if e.output_use == "gated":
        problems = validate_authorization(authorization)
        if authorization and authorization.get("provider") != e.provider:
            problems.append(
                f"authorization is for provider {authorization.get('provider')!r}, not {e.provider!r}"
            )
        if problems:
            raise LicenceError(
                f"{model_id} is gated: its outputs may be used to improve another model only with the user's "
                f"prior written authorization from the provider ({'; '.join(problems)})",
                fix="use an open-weight teacher (default) or dataset references; or, if the user confirms they "
                "hold the provider's written authorization, record it and retry (D21)",
            )
        return e
    raise LicenceError(
        f"{model_id} may not be used as a teacher: output_use is {e.output_use!r}",
        fix="choose a teacher whose licence flag is 'allowed'",
    )
