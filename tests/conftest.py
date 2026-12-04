from __future__ import annotations

import os

import pytest

from weightwright.config.settings import load_settings


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Settings with an isolated data directory and config file."""
    monkeypatch.setenv("WEIGHTWRIGHT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("WEIGHTWRIGHT_CONFIG", str(tmp_path / "config.yaml"))
    s = load_settings()
    s.ensure()
    return s


def pytest_collection_modifyitems(config, items):
    if os.environ.get("WW_TEST_NETWORK") == "1":
        return
    skip = pytest.mark.skip(reason="network test; set WW_TEST_NETWORK=1 to run")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)
