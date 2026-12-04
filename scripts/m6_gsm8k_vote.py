"""Exploratory, read-only: what the saved GSM8K answers of finished runs say about ceilings (RESEARCH §21.9).

For every model of a run that answered GSM8K, with the strict grade (last ``\\boxed{}``) and the lenient one (the
box, else the last number):
- mean: the reported accuracy (mean over items of the per-item mean over the samples);
- vote: accuracy of the most frequent answer among an item's samples (ties: the answer seen first);
- any: share of items with at least one correct sample;
- all: share of items where every sample is correct.

Nothing is generated; no run is changed. Usage (WSL, the project's Python):
    python scripts/m6_gsm8k_vote.py RUN_ID [RUN_ID ...]
"""

from __future__ import annotations

import collections
import json
import sys
from fractions import Fraction
from pathlib import Path

from weightwright.bench import tasks as suite
from weightwright.config.settings import load_settings
from weightwright.domains import math as mathd
from weightwright.repair.candidate import lenient_pred


def canon(pred: str | None) -> str | None:
    """A key that groups equal answers written differently (``18``, ``18.0``, ``$18``)."""
    if pred is None:
        return None
    text = str(pred).strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    try:
        return str(round(float(Fraction(text)), 6))
    except (ValueError, ZeroDivisionError):
        return text.lower()


def stats(per: dict[str, list[str | None]], gold: dict[str, str]) -> list[float]:
    """[mean, vote, any, all] in percent over the items of ``per`` ({item id: one prediction per sample})."""
    mean = vote = any_ok = all_ok = 0.0
    for item, preds in per.items():
        ok = [bool(mathd.is_correct(p, gold[item])) for p in preds]
        mean += sum(ok) / len(ok)
        any_ok += any(ok)
        all_ok += all(ok)
        groups: dict[str, list[str]] = {}
        for p in preds:
            if p is not None:
                groups.setdefault(canon(p), []).append(p)
        if groups:
            best = max(
                groups.values(), key=len
            )  # dicts keep insertion order: ties go to the answer seen first
            vote += bool(mathd.is_correct(best[0], gold[item]))
    return [round(100 * x / len(per), 1) for x in (mean, vote, any_ok, all_ok)]


def main(run_ids: list[str]) -> None:
    settings = load_settings(None)
    gold = {it["id"]: it["answer"] for it in suite.load_task_items(settings, suite.get_task("gsm8k"))}
    for run_id in run_ids:
        out = Path(settings.runs_dir) / run_id / "outputs"
        print(f"== {run_id}")
        print(f"{'model':38s}  k | strict: mean  vote   any   all | lenient: mean  vote   any   all")
        for graded in sorted(out.glob("*__gsm8k_graded.jsonl")):
            key = graded.name[: -len("__gsm8k_graded.jsonl")]
            strict: dict[str, list[str | None]] = collections.defaultdict(list)
            for line in graded.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                strict[row["id"]].append(row.get("pred"))
            lenient: dict[str, list[str | None]] = collections.defaultdict(list)
            for line in (out / f"{key}__gsm8k.jsonl").read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                lenient[row["id"]].append(lenient_pred(row["text"]))
            k = len(next(iter(strict.values())))
            a, b = stats(strict, gold), stats(lenient, gold)
            print(
                f"{key:38s} {k:2d} |        {a[0]:5.1f} {a[1]:5.1f} {a[2]:5.1f} {a[3]:5.1f} |"
                f"         {b[0]:5.1f} {b[1]:5.1f} {b[2]:5.1f} {b[3]:5.1f}"
            )


if __name__ == "__main__":
    main(sys.argv[1:])
