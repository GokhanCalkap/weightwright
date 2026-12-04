"""Online checks of the pins. Skipped unless WW_TEST_NETWORK=1."""

from __future__ import annotations

import pytest

from weightwright.data import fetch
from weightwright.models.hub import check_entry
from weightwright.models.registry import load_registry


@pytest.mark.network
@pytest.mark.parametrize("model_id", ["qwen3.5-0.8b", "qwen3.5-2b"])
def test_test_model_pins_match_hub(model_id):
    result = check_entry(load_registry()[model_id])
    assert result["problems"] == []


@pytest.mark.network
def test_fetch_real_datasets(settings):
    for name in fetch.list_sources():
        rec = fetch.fetch_dataset(name, settings)
        assert rec["n_items"] > 0
