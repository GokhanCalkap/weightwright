"""Paired statistics for before/after comparisons on the same items.

The unit of analysis is the **item**. With k samples per item, each item's score is the mean over its samples;
a comparison of two versions takes the per-item difference and its standard error over items. This handles the
correlation between samples of one item (they share the question) without any model.

Power: the gain a paired test detects with power ``1 - beta`` at two-sided level ``alpha`` is
``(z_{1-alpha/2} + z_{1-beta}) * sd(d) / sqrt(n)``, about ``2.8 * sd(d) / sqrt(n)`` (docs/RESEARCH.md §12.3).

For projections to other k, the A/A run gives the mean within-item Bernoulli variance ``E[p_i (1 - p_i)]``. Two
runs of the same model with independent seeds have ``Var(d_i) = 2 E[p_i (1 - p_i)] / k``. A real edit adds the
spread of its true per-item effects, so A/A projections are a lower bound on the noise of an edit comparison.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

Z = statistics.NormalDist()


def _sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else float("nan")


def item_scores(rows: Iterable[dict[str, Any]], key: str = "correct") -> dict[str, list[float]]:
    """Per-item list of sample values (bools become 0/1), keyed by item id."""
    out: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        out[r["id"]].append(float(r[key]))
    return dict(out)


def item_means(rows: Iterable[dict[str, Any]], key: str = "correct") -> dict[str, float]:
    return {i: sum(v) / len(v) for i, v in item_scores(rows, key).items()}


def clustered_mean(rows: Iterable[dict[str, Any]], key: str = "correct") -> dict[str, Any]:
    """Mean over items of the per-item sample mean, with the SE over items."""
    scores = item_scores(rows, key)
    means = [sum(v) / len(v) for v in scores.values()]
    n = len(means)
    ks = sorted({len(v) for v in scores.values()})
    if n == 0:
        return {"n_items": 0, "samples_per_item": ks, "mean": float("nan"), "se": float("nan")}
    return {
        "n_items": n,
        "samples_per_item": ks,
        "mean": sum(means) / n,
        "se": _sd(means) / math.sqrt(n),
    }


def paired(a: dict[str, float], b: dict[str, float], alpha: float = 0.05) -> dict[str, Any]:
    """Paired comparison of per-item scores; ``diff`` is b - a. Both sides must cover the same items."""
    if set(a) != set(b):
        raise ValueError(f"paired comparison needs the same items ({len(set(a) ^ set(b))} differ)")
    ids = sorted(a)
    d = [b[i] - a[i] for i in ids]
    n = len(d)
    mean_d = sum(d) / n if n else float("nan")
    sd_d = _sd(d)
    se = sd_d / math.sqrt(n) if n else float("nan")
    z = Z.inv_cdf(1 - alpha / 2)
    return {
        "n_items": n,
        "mean_a": sum(a[i] for i in ids) / n if n else float("nan"),
        "mean_b": sum(b[i] for i in ids) / n if n else float("nan"),
        "diff": mean_d,
        "sd_diff": sd_d,
        "se": se,
        "ci": [mean_d - z * se, mean_d + z * se],
        "ci_level": 1 - alpha,
        "z": mean_d / se if se and se > 0 else None,
        "items_changed": sum(x != 0 for x in d),
    }


def flip_rate(rows_a: Iterable[dict], rows_b: Iterable[dict], key: str = "correct") -> dict[str, Any]:
    """Share of answer pairs, matched by (item, sample slot), whose grade differs between two runs (``p_d``)."""
    ia = {(r["id"], r["slot"]): bool(r[key]) for r in rows_a}
    ib = {(r["id"], r["slot"]): bool(r[key]) for r in rows_b}
    if set(ia) != set(ib):
        raise ValueError("flip rate needs the same (item, slot) pairs in both runs")
    flips = [ia[k] != ib[k] for k in ia]
    up = sum((not ia[k]) and ib[k] for k in ia)
    n = len(flips)
    p = sum(flips) / n if n else float("nan")
    return {"pairs": n, "p_d": p, "wrong_to_right": up, "right_to_wrong": sum(flips) - up}


def within_item_variance(rows: Iterable[dict[str, Any]], key: str = "correct") -> dict[str, Any]:
    """Unbiased mean of ``p_i (1 - p_i)`` over items: ``k/(k-1) * p_hat (1 - p_hat)`` per item, k >= 2."""
    vals = []
    for v in item_scores(rows, key).values():
        k = len(v)
        if k < 2:
            continue
        p = sum(v) / k
        vals.append(k / (k - 1) * p * (1 - p))
    n = len(vals)
    return {
        "n_items": n,
        "mean_pq": sum(vals) / n if n else float("nan"),
        "se": _sd(vals) / math.sqrt(n) if n else float("nan"),
    }


def mde(sd_diff: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable paired difference (two-sided ``alpha``, given ``power``)."""
    return (Z.inv_cdf(1 - alpha / 2) + Z.inv_cdf(power)) * sd_diff / math.sqrt(n)


def projected_sd_diff(mean_pq: float, k: int) -> float:
    """sd of the per-item difference between two independent-seed runs of the same model, k samples each."""
    return math.sqrt(2 * mean_pq / k)


def power_table(
    mean_pq: float, ns: Iterable[int], ks: Iterable[int], alpha: float = 0.05, power: float = 0.8
) -> list[dict[str, Any]]:
    return [
        {"n_items": n, "k": k, "mde": mde(projected_sd_diff(mean_pq, k), n, alpha, power)}
        for n in ns
        for k in ks
    ]


def gain_breakdown(rows_a: Iterable[dict], rows_b: Iterable[dict]) -> dict[str, Any]:
    """Split the accuracy change (b - a) by answer pairs matched on (item, slot).

    - ``both_finished``: neither answer was cut; the change on finished answers ("quality");
    - ``cut_changed``: exactly one of the two answers was cut (obstacle removed or added);
    - ``both_cut``: both answers were cut.
    The three parts add up to the total. Each part is a per-item mean (over that item's slots, divided by all of
    its slots), so the SEs are over items, like ``paired``.
    """
    ia = {(r["id"], r["slot"]): r for r in rows_a}
    ib = {(r["id"], r["slot"]): r for r in rows_b}
    if set(ia) != set(ib):
        raise ValueError("gain breakdown needs the same (item, slot) pairs in both runs")
    parts = ("both_finished", "cut_changed", "both_cut")
    per_item: dict[str, dict[str, list[float]]] = defaultdict(lambda: {p: [] for p in (*parts, "total")})
    for key, ra in ia.items():
        rb = ib[key]
        delta = float(rb["correct"]) - float(ra["correct"])
        if not ra["cut"] and not rb["cut"]:
            part = "both_finished"
        elif ra["cut"] != rb["cut"]:
            part = "cut_changed"
        else:
            part = "both_cut"
        slot = per_item[key[0]]
        for p in parts:
            slot[p].append(delta if p == part else 0.0)
        slot["total"].append(delta)
    out: dict[str, Any] = {"n_items": len(per_item), "pairs": len(ia)}
    for p in (*parts, "total"):
        vals = [sum(v[p]) / len(v[p]) for v in per_item.values()]
        n = len(vals)
        out[p] = {
            "diff": sum(vals) / n if n else float("nan"),
            "se": _sd(vals) / math.sqrt(n) if n else float("nan"),
        }
    out["pair_counts"] = {
        "both_finished": sum(not ia[k]["cut"] and not ib[k]["cut"] for k in ia),
        "a_cut_b_finished": sum(ia[k]["cut"] and not ib[k]["cut"] for k in ia),
        "a_finished_b_cut": sum(not ia[k]["cut"] and ib[k]["cut"] for k in ia),
        "both_cut": sum(ia[k]["cut"] and ib[k]["cut"] for k in ia),
    }
    return out
