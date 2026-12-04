"""The fixed data plan of E2-mini (D31), made once and shared by every E2-mini run.

- ``gsm8k-train``: a 500-item **calibration** slice for the A/A noise run (milestone M4), held out of the
  development pool; the rest is the **dev** pool for discovery and validation.
- ``gsm8k-test``: the whole split (1,319 items) is the **sealed test**. It opens only at campaign end, through
  ``evaluate_sealed``, which logs the opening.
- ``math-train``: a fixed 200-item **guard** set (thinking off). Items whose reference answer could not be
  extracted are left out first. Guard items are never used for discovery.

The splits are deterministic (hash order with fixed seeds) and their id-list hashes go into every run manifest.
"""

from __future__ import annotations

from weightwright.config.settings import Settings
from weightwright.data.fetch import load_items, load_record
from weightwright.data.splits import SplitSet

CALIBRATION_N = 500
GUARD_N = 200
SPLIT_SEEDS = {
    "gsm8k-train": "E2-mini-calibration",
    "gsm8k-test": "E2-mini-test",
    "math-train": "E2-mini-guard",
}


def build_splits(pools: dict[str, list[dict]], items_sha256: dict[str, str]) -> dict[str, SplitSet]:
    """``pools``: dataset name -> normalized items. Pure function (tested)."""
    train_ids = [it["id"] for it in pools["gsm8k-train"]]
    test_ids = [it["id"] for it in pools["gsm8k-test"]]
    math_ids = [it["id"] for it in pools["math-train"] if (it.get("answer") or "").strip()]
    return {
        "gsm8k-train": SplitSet.create(
            train_ids,
            {"calibration": CALIBRATION_N},
            seed=SPLIT_SEEDS["gsm8k-train"],
            rest="dev",
            source={"dataset": "gsm8k-train", "items_sha256": items_sha256["gsm8k-train"]},
        ),
        "gsm8k-test": SplitSet.create(
            test_ids,
            {"test": len(test_ids)},
            seed=SPLIT_SEEDS["gsm8k-test"],
            sealed={"test"},
            rest=None,
            source={"dataset": "gsm8k-test", "items_sha256": items_sha256["gsm8k-test"]},
        ),
        "math-train": SplitSet.create(
            math_ids,
            {"guard": GUARD_N},
            seed=SPLIT_SEEDS["math-train"],
            rest=None,
            source={
                "dataset": "math-train",
                "items_sha256": items_sha256["math-train"],
                "excluded": "items with an empty reference answer",
            },
        ),
    }


def e2mini_splits(settings: Settings) -> tuple[dict[str, SplitSet], dict[str, list[dict]]]:
    """Load the three pools and build the E2-mini splits. Returns (splits, pools)."""
    names = list(SPLIT_SEEDS)
    pools = {n: load_items(settings, n) for n in names}
    hashes = {n: load_record(settings, n)["items_sha256"] for n in names}
    return build_splits(pools, hashes), pools
