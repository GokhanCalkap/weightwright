"""Dev and sealed id lists for the suite (``docs/PLAN.md`` §5.3). Sizes here are the M6.2 proposal; the E4 prereg
fixes them.

- ``lcb``: releases v1–v5 (880) cut in halves by hash order (``sealed`` 440, ``dev`` 440); v6 is ``sealed_v6``.
- ``mmlu-pro``: two disjoint stratified subsets of the test split, 1,000 each (``sealed``, ``dev``).
- ``ifeval``: 541 prompts cut by hash (``sealed`` 271, ``dev`` 270). Small: low power, noted in the prereg.
- ``gsm8k``: ``sealed`` = the whole test split (1,319; never opened so far); ``dev`` = 500 train items.
- ``humanevalplus``, ``mbppplus``: ``dev`` only (cheap check, not part of the sealed decision).

Files: ``weightwright/bench/splits/<task>.json`` (``SplitSet`` format with hashed id lists), written by
``ww suite splits --write`` once the data are fetched, and committed. Sealed parts cannot be read through
``SplitSet.ids``; ``SplitSet.unseal`` logs the opening in a run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from weightwright.bench.mmlupro import stratified
from weightwright.data.splits import SplitSet, make_split
from weightwright.errors import WwError

SPLIT_SEED = "m6-suite-v1"
SPLITS_DIR = Path(__file__).resolve().parent / "splits"
SIZES = {"lcb_sealed": 440, "mmlu_pro": 1000, "ifeval_sealed": 271, "gsm8k_dev": 500}


def build(task: str, items: list[dict[str, Any]], seed: str = SPLIT_SEED) -> SplitSet:
    """Deterministic split of one task's items (for ``gsm8k``: train and test items together)."""
    ids = [it["id"] for it in items]
    src = {"task": task, "seed": seed, "rule": __doc__.split("\n\n")[1] if __doc__ else ""}
    if task == "lcb":
        pool = [it["id"] for it in items if it["meta"]["release"] != "v6"]
        v6 = sorted(it["id"] for it in items if it["meta"]["release"] == "v6")
        parts = make_split(pool, {"sealed": SIZES["lcb_sealed"]}, seed, rest="dev")
        parts["sealed_v6"] = v6
        return SplitSet(seed=seed, parts=parts, sealed={"sealed", "sealed_v6"}, source=src)
    if task == "mmlu-pro":
        sealed = stratified(items, SIZES["mmlu_pro"], seed + ":sealed")
        dev = stratified(items, SIZES["mmlu_pro"], seed + ":dev", exclude=set(sealed))
        return SplitSet(seed=seed, parts={"sealed": sealed, "dev": dev}, sealed={"sealed"}, source=src)
    if task == "ifeval":
        parts = make_split(ids, {"sealed": SIZES["ifeval_sealed"]}, seed, rest="dev")
        return SplitSet(seed=seed, parts=parts, sealed={"sealed"}, source=src)
    if task == "gsm8k":
        test = sorted(i for i in ids if i.startswith("gsm8k/test/"))
        train = [i for i in ids if i.startswith("gsm8k/train/")]
        dev = make_split(train, {"dev": SIZES["gsm8k_dev"]}, seed, rest=None)["dev"]
        return SplitSet(seed=seed, parts={"sealed": test, "dev": dev}, sealed={"sealed"}, source=src)
    if task in ("humanevalplus", "mbppplus"):
        return SplitSet(seed=seed, parts={"dev": sorted(ids)}, sealed=set(), source=src)
    raise WwError(f"no split rule for task {task!r}")


def path(task: str) -> Path:
    return SPLITS_DIR / f"{task}.json"


def load(task: str) -> SplitSet:
    p = path(task)
    if not p.is_file():
        raise WwError(
            f"no split file for task {task!r}", fix="run `ww suite splits --write` and commit the files"
        )
    return SplitSet.load(p)
