"""Loaders for the packaged tables: the dated price table and the calibration constants."""

from __future__ import annotations

import datetime as dt
import json
from functools import cache
from pathlib import Path

from weightwright.provenance.hashing import sha256_file

_CONFIG_DIR = Path(__file__).resolve().parent
PRICES_PATH = _CONFIG_DIR / "prices.json"
CALIBRATION_PATH = _CONFIG_DIR.parent / "calibration.json"


@cache
def load_prices() -> dict:
    return json.loads(PRICES_PATH.read_text(encoding="utf-8"))


def price_table_age_days(provider: str, today: dt.date | None = None) -> int:
    as_of = dt.date.fromisoformat(load_prices()["providers"][provider]["as_of"])
    return ((today or dt.date.today()) - as_of).days


def price_table_is_stale(provider: str, today: dt.date | None = None) -> bool:
    return price_table_age_days(provider, today) > int(load_prices()["max_age_days"])


@cache
def load_calibration() -> dict:
    return json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))


def calibration_ref() -> dict:
    """What a manifest records about the calibration constants in use."""
    cal = load_calibration()
    return {"version": cal["version"], "status": cal["status"], "sha256": sha256_file(CALIBRATION_PATH)}
