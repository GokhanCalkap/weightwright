"""The run manifest (``manifest.json``, ``docs/PLAN.md`` §3).

The manifest starts with the environment and the calibration-constants version. Later steps add the model,
datasets, seeds, sampling, budgets and teacher records through ``RunDir.update_manifest``.
"""

from __future__ import annotations

from typing import Any

from weightwright.config.tables import calibration_ref
from weightwright.provenance.environment import capture_environment
from weightwright.provenance.events import utc_now

MANIFEST_SCHEMA = 1
PHASES = ("A", "B", "dev")

# Sections a full Phase A manifest must fill before the run is finalized. Empty sections are allowed for
# "dev" runs (tests, dummy runs).
SECTIONS = ("model", "datasets", "seeds", "sampling", "budgets", "teachers", "authorizations", "quantization")


def build_manifest(run_id: str, kind: str, phase: str, deep_env: bool = False, **sections: Any) -> dict:
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    unknown = set(sections) - set(SECTIONS)
    if unknown:
        raise ValueError(f"unknown manifest sections: {sorted(unknown)}")
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "run_id": run_id,
        "kind": kind,
        "phase": phase,
        "created": utc_now(),
        "environment": capture_environment(deep=deep_env),
        "calibration": calibration_ref(),
    }
    for name in SECTIONS:
        manifest[name] = sections.get(name)
    return manifest


def missing_sections(manifest: dict) -> list[str]:
    """Sections that are still empty. A Phase A run must not be finalized with any of these missing."""
    return [name for name in SECTIONS if manifest.get(name) in (None, [], {})]
