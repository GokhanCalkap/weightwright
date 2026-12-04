"""E2-mini final analysis: per-item gain parts, pooling over campaigns and the pre-registered decision rule."""

from __future__ import annotations

import pytest

from weightwright.eval import stats
from weightwright.experiments.e2mini import decide, final_analysis, item_parts, pooled


def rows(spec: dict[str, list[tuple[bool, bool]]]) -> list[dict]:
    """spec: item -> [(correct, cut) per slot]."""
    return [
        {"id": i, "slot": s, "correct": c, "cut": cut}
        for i, v in spec.items()
        for s, (c, cut) in enumerate(v)
    ]


def test_item_parts_add_up_and_match_gain_breakdown():
    a = rows({"x": [(False, False), (False, True)], "y": [(True, False), (False, True)]})
    b = rows({"x": [(True, False), (True, False)], "y": [(True, False), (False, True)]})
    parts = item_parts(a, b)
    assert parts["x"] == {"both_finished": 0.5, "cut_changed": 0.5, "both_cut": 0.0, "total": 1.0}
    assert parts["y"]["total"] == 0.0
    gb = stats.gain_breakdown(a, b)
    for p in ("both_finished", "cut_changed", "both_cut", "total"):
        assert gb[p]["diff"] == pytest.approx(sum(v[p] for v in parts.values()) / 2)


def test_pooled_is_mean_over_campaigns():
    p1 = {
        "x": {"both_finished": 1.0, "cut_changed": 0.0, "both_cut": 0.0, "total": 1.0},
        "y": {"both_finished": 0.0, "cut_changed": 0.0, "both_cut": 0.0, "total": 0.0},
    }
    p2 = {k: {q: 0.0 for q in v} for k, v in p1.items()}
    out = pooled([p1, p2], 0.05)
    assert out["total"]["diff"] == pytest.approx(0.25) and out["total"]["n_items"] == 2


def _arm(total: tuple[float, float], fin: tuple[float, float]) -> dict:
    def s(m, se):
        return {"diff": m, "se": se, "ci": [m - 1.96 * se, m + 1.96 * se]}

    return {"total": s(*total), "both_finished": s(*fin), "cut_changed": s(0, 0.01), "both_cut": s(0, 0.0)}


@pytest.mark.parametrize(
    ("editor", "blind", "want"),
    [
        (_arm((0.04, 0.01), (0.03, 0.01)), _arm((0.0, 0.01), (0.0, 0.01)), "GO"),
        (_arm((0.04, 0.01), (0.03, 0.01)), _arm((0.05, 0.01), (0.04, 0.01)), "BLIND_AT_LEAST_AS_GOOD"),
        (_arm((0.04, 0.01), (0.005, 0.01)), _arm((0.0, 0.01), (0.0, 0.01)), "OBSTACLE_ONLY"),
        (_arm((0.01, 0.01), (0.01, 0.01)), _arm((0.0, 0.01), (0.0, 0.01)), "NO_SIGNIFICANT_GAIN"),
    ],
)
def test_decision_rule(editor, blind, want):
    assert decide({"editor": editor, "blind": blind})["decision"] == want


def test_decision_incomplete_without_blind():
    assert decide({"editor": _arm((0.04, 0.01), (0.03, 0.01))})["decision"] == "INCOMPLETE"


def test_final_analysis_end_to_end():
    items = [f"i{n}" for n in range(60)]
    base_a = rows({i: [(n % 2 == 0, False)] * 2 for n, i in enumerate(items)})
    base_b = rows({i: [(n % 2 == 0, False)] * 2 for n, i in enumerate(items)})
    better = rows({i: [(n % 2 == 0 or n % 3 == 0, False)] * 2 for n, i in enumerate(items)})
    finals = {
        "editor-1": {"arm": "editor", "rows": better},
        "editor-2": {"arm": "editor", "rows": better},
        "blind-1": {"arm": "blind", "rows": base_a},
        "blind-2": {"arm": "blind", "rows": base_a},
    }
    out = final_analysis(base_a, base_b, finals, 0.05)
    assert out["base"]["aa_ci_includes_zero"]
    assert out["arms"]["editor"]["campaigns"] == 2
    assert out["arms"]["editor"]["total"]["diff"] == pytest.approx(10 / 60)
    assert out["arms"]["blind"]["total"]["diff"] == 0
    assert out["editor_minus_blind"]["diff"] == pytest.approx(10 / 60)
    assert out["decision"]["decision"] == "GO"


def test_prereg_parses_and_matches_the_code():
    from pathlib import Path

    import yaml

    from weightwright.campaign.config import CampaignConfig

    root = Path(__file__).resolve().parents[1]
    shelved = root / "archive" / "prereg" / "E2-mini.yaml"
    if not shelved.exists():
        pytest.skip(
            "the shelved E2-mini prereg is not part of this copy (archive/ is left out of the public release)"
        )
    d = yaml.safe_load(shelved.read_text(encoding="utf-8"))
    cfg = CampaignConfig.from_dict(d["campaign"])
    assert cfg.validation_n == cfg.halving[-1][1]
    assert set(d["final"]["min_campaigns"]) == {"editor", "blind", "closedform"}
    m4 = yaml.safe_load((root / "prereg" / "M4-AA.yaml").read_text(encoding="utf-8"))["splits"]
    assert d["split_hashes"]["gsm8k-train"]["calibration"] == m4["gsm8k-train"]["sha256"]
    assert d["split_hashes"]["gsm8k-test"]["test"] == m4["gsm8k-test"]["test"]["sha256"]
    assert d["split_hashes"]["math-train"]["guard"] == m4["math-train"]["sha256"]
    assert (root / d["arms"]["editor"]["brief"]).is_file()
