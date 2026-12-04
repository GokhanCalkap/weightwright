from __future__ import annotations

import math
import random

import pytest

from weightwright.eval import stats


def _rows(table, cut=None):
    """table: id -> list of 0/1 per slot."""
    cut = cut or {}
    return [
        {"id": i, "slot": s, "correct": bool(v), "cut": bool(cut.get(i, [0] * len(vals))[s])}
        for i, vals in table.items()
        for s, v in enumerate(vals)
    ]


def test_clustered_mean_uses_items_as_units():
    rows = _rows({"a": [1, 1, 1, 1], "b": [0, 0, 0, 0]})
    m = stats.clustered_mean(rows)
    assert m["n_items"] == 2 and m["samples_per_item"] == [4]
    assert m["mean"] == 0.5
    assert m["se"] == pytest.approx(math.sqrt(0.5) / math.sqrt(2))  # sd of item means [1, 0] / sqrt(2)


def test_paired_difference_and_ci():
    a = {"x": 0.0, "y": 0.5, "z": 1.0, "w": 0.25}
    b = {"x": 0.5, "y": 0.5, "z": 1.0, "w": 0.75}
    p = stats.paired(a, b)
    assert p["diff"] == pytest.approx(0.25)
    d = [0.5, 0.0, 0.0, 0.5]
    sd = math.sqrt(sum((x - 0.25) ** 2 for x in d) / 3)
    assert p["sd_diff"] == pytest.approx(sd)
    assert p["se"] == pytest.approx(sd / 2)
    assert p["ci"][0] == pytest.approx(0.25 - 1.959964 * sd / 2, abs=1e-5)
    assert p["items_changed"] == 2
    with pytest.raises(ValueError):
        stats.paired(a, {"x": 1.0})


def test_flip_rate_matches_by_item_and_slot():
    a = _rows({"x": [1, 0], "y": [1, 1]})
    b = _rows({"x": [0, 0], "y": [1, 0]})
    f = stats.flip_rate(a, b)
    assert f == {"pairs": 4, "p_d": 0.5, "wrong_to_right": 0, "right_to_wrong": 2}
    with pytest.raises(ValueError):
        stats.flip_rate(a, _rows({"x": [1, 0]}))


def test_within_item_variance_is_unbiased():
    rng = random.Random(0)
    ps = [rng.random() for _ in range(3000)]
    table = {f"q{i}": [int(rng.random() < p) for _ in range(4)] for i, p in enumerate(ps)}
    est = stats.within_item_variance(_rows(table))
    true = sum(p * (1 - p) for p in ps) / len(ps)
    assert est["mean_pq"] == pytest.approx(true, abs=4 * est["se"])


def test_projection_matches_simulated_aa_noise():
    rng = random.Random(1)
    ps = [rng.random() for _ in range(4000)]
    k = 4
    a = {f"q{i}": sum(rng.random() < p for _ in range(k)) / k for i, p in enumerate(ps)}
    b = {f"q{i}": sum(rng.random() < p for _ in range(k)) / k for i, p in enumerate(ps)}
    measured = stats.paired(a, b)["sd_diff"]
    pq = sum(p * (1 - p) for p in ps) / len(ps)
    assert measured == pytest.approx(stats.projected_sd_diff(pq, k), rel=0.05)


def test_mde_formula():
    # 2.8 * sqrt(p_d / n) from docs/RESEARCH.md §12.3: sd of a single-answer difference is sqrt(p_d) when the
    # mean difference is 0.
    assert stats.mde(math.sqrt(0.25), 1319) == pytest.approx(2.8 * math.sqrt(0.25 / 1319), rel=0.01)
    t = stats.power_table(0.2, [100, 400], [1, 4])
    assert len(t) == 4
    assert t[0]["mde"] / t[2]["mde"] == pytest.approx(2.0)  # 4x items -> half the MDE
    assert t[0]["mde"] / t[1]["mde"] == pytest.approx(2.0)  # 4x samples -> half (A/A model)


def test_gain_breakdown_parts_add_up():
    a = _rows({"x": [0, 0, 1], "y": [0, 1, 0]}, cut={"x": [1, 0, 0], "y": [0, 0, 1]})
    b = _rows({"x": [1, 1, 1], "y": [0, 0, 1]}, cut={"x": [0, 0, 0], "y": [0, 0, 1]})
    g = stats.gain_breakdown(a, b)
    # x slot0: cut->finished correct (+1, cut_changed); x slot1: finished 0->1 (+1, both_finished)
    # y slot1: finished 1->0 (-1, both_finished); y slot2: both cut 0->1 (+1, both_cut)
    assert g["pair_counts"] == {
        "both_finished": 4,
        "a_cut_b_finished": 1,
        "a_finished_b_cut": 0,
        "both_cut": 1,
    }
    assert g["cut_changed"]["diff"] == pytest.approx((1 / 3 + 0) / 2)
    assert g["both_finished"]["diff"] == pytest.approx((1 / 3 - 1 / 3) / 2)
    assert g["both_cut"]["diff"] == pytest.approx((0 + 1 / 3) / 2)
    parts = sum(g[p]["diff"] for p in ("both_finished", "cut_changed", "both_cut"))
    assert parts == pytest.approx(g["total"]["diff"])
    total = stats.paired(stats.item_means(a), stats.item_means(b))["diff"]
    assert g["total"]["diff"] == pytest.approx(total)
