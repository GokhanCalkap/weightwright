"""Licence audit of installed distributions (guide §9 rule 4: Apache-2.0-compatible dependencies only).

Verdicts:
- ``ok``: a permissive licence (MIT, BSD, Apache, ISC, PSF, Zlib, Unlicense, CC0, 0BSD, HPND, MIT-CMU).
- ``review``: weak copyleft (LGPL, MPL) or proprietary runtime libraries (NVIDIA CUDA) or unknown. Allowed only
  as unmodified runtime dependencies that Weightwright does not vendor; each one is recorded in
  ``docs/DEPENDENCIES.md``.
- ``blocked``: strong copyleft (GPL, AGPL, SSPL) without a permissive alternative in the same expression.
"""

from __future__ import annotations

import importlib.metadata as md
import re

_PERMISSIVE = re.compile(
    r"\b(mit|bsd|apache|isc|psf|python software foundation|zlib|unlicense|cc0|0bsd|hpnd|mit-cmu|"
    r"public domain|boost|bsl-1\.0|llvm-exception|wtfpl)\b",
    re.I,
)
_WEAK = re.compile(r"\b(lgpl|mpl|mozilla public|epl|cddl)\b", re.I)
_STRONG = re.compile(r"\b(a?gpl|gnu general public|gnu affero|sspl)\b", re.I)
_PROPRIETARY = re.compile(r"\b(nvidia|proprietary|other/proprietary)\b", re.I)


def licence_text(dist: md.Distribution) -> str:
    meta = dist.metadata
    parts = []
    expr = meta.get("License-Expression")
    if expr:
        parts.append(expr)
    lic = meta.get("License")
    if lic and len(lic) < 200 and lic.strip().upper() not in ("UNKNOWN", ""):
        parts.append(lic.strip())
    parts += [
        c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")
    ]
    return " | ".join(dict.fromkeys(parts)) or "UNKNOWN"


def classify(text: str) -> str:
    # LGPL contains "GPL": check the weak and permissive families before the strong one.
    strong = bool(_STRONG.search(text.replace("LGPL", "").replace("lgpl", "")))
    if _PERMISSIVE.search(text):
        if strong and " OR " not in text.upper():
            return "review"  # mixed licence text; a human reads it
        return "ok"
    if _WEAK.search(text) or _PROPRIETARY.search(text):
        return "review"
    if strong:
        return "blocked"
    return "review"


def audit_installed() -> list[dict]:
    rows = []
    seen = set()
    for dist in md.distributions():
        name = dist.metadata.get("Name") or "?"
        key = name.lower().replace("_", "-")
        if key in seen:
            continue
        seen.add(key)
        text = licence_text(dist)
        rows.append({"name": name, "version": dist.version, "licence": text, "verdict": classify(text)})
    return sorted(
        rows, key=lambda r: (r["verdict"] != "blocked", r["verdict"] != "review", r["name"].lower())
    )
