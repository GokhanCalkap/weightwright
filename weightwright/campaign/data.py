"""Campaign data: the fixed E2-mini splits, per-round item slices, drift texts and reference texts.

Every campaign of one experiment uses the **same** round items: round r takes the next ``discovery_n`` +
``validation_n`` items of the development pool in a fixed hash order. So arms are compared on the same
discovery and validation items, and no campaign can pick easier items.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from weightwright.campaign.config import CampaignConfig
from weightwright.data.splits import SplitSet, hash_order
from weightwright.errors import IntegrityError, WwError

_CALC = re.compile(r"<<[^>]*>>")


def round_slices(dev_ids: list[str], cfg: CampaignConfig, r: int) -> dict[str, list[str]]:
    """Discovery and validation item ids of round ``r`` (1-based)."""
    if r < 1:
        raise WwError("rounds start at 1")
    order = hash_order(dev_ids, cfg.rounds_seed)
    size = cfg.discovery_n + cfg.validation_n
    start = (r - 1) * size
    if start + size > len(order):
        raise WwError(
            f"the development pool ({len(order)} items) has no fresh items for round {r}",
            fix="end the campaign; reusing items would overfit the validation set",
        )
    block = order[start : start + size]
    return {"discovery": block[: cfg.discovery_n], "validation": block[cfg.discovery_n :]}


def drift_ids(calibration_ids: list[str], guard_ids: list[str], cfg: CampaignConfig) -> list[str]:
    """Fixed texts for KL drift: ``drift_n`` items from each of the calibration slice and the guard set."""
    return (
        hash_order(calibration_ids, cfg.drift_seed)[: cfg.drift_n]
        + hash_order(guard_ids, cfg.drift_seed)[: cfg.drift_n]
    )


def reference_text(item: dict[str, Any]) -> str:
    """The dataset's reference solution as an answer text: GSM8K calculator notes (``<<48/2=24>>``) removed,
    and a final ``\\boxed{}`` added when the solution has none (GSM8K ends with ``#### 72`` instead)."""
    sol = _CALC.sub("", item.get("solution") or "").strip()
    if "\\boxed" in sol or not item.get("answer"):
        return sol
    return f"{sol}\n\nThe final answer is $\\boxed{{{item['answer']}}}$."


@dataclass
class CampaignData:
    splits: dict[str, SplitSet]
    items: dict[str, dict[str, dict[str, Any]]]  # pool -> id -> item

    @classmethod
    def load(cls, settings: Any, expected: dict[str, Any] | None = None) -> CampaignData:
        from weightwright.experiments.e2mini_data import e2mini_splits

        splits, pools = e2mini_splits(settings)
        data = cls(splits, {n: {it["id"]: it for it in pool} for n, pool in pools.items()})
        if expected:
            data.check(expected)
        return data

    def check(self, expected: dict[str, Any]) -> None:
        """``expected``: pool -> part -> sha256 (from the pre-registration)."""
        for pool, parts in expected.items():
            have = self.splits[pool].hashes()
            for part, sha in parts.items():
                if have.get(part) != sha:
                    raise IntegrityError(f"split {pool}/{part} differs from the pre-registered id hash")

    def dev_ids(self) -> list[str]:
        return self.splits["gsm8k-train"].ids("dev")

    def gsm(self, ids: list[str]) -> list[dict[str, Any]]:
        return [self.items["gsm8k-train"][i] for i in ids]

    def guard(self, cfg: CampaignConfig) -> list[dict[str, Any]]:
        ids = self.splits["math-train"].ids("guard")[: cfg.guard_n]
        return [self.items["math-train"][i] for i in ids]

    def drift(self, cfg: CampaignConfig) -> list[dict[str, Any]]:
        calib = self.splits["gsm8k-train"].ids("calibration")
        guard = self.splits["math-train"].ids("guard")
        pool = {**self.items["gsm8k-train"], **self.items["math-train"]}
        return [pool[i] for i in drift_ids(calib, guard, cfg)]
