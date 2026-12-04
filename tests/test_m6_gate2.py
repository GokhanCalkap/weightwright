"""M6 gate 2, block 1: prereg matches the code, the halves, the gate, the selection, the merge table and the report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from weightwright.bench import splits
from weightwright.errors import WwError
from weightwright.experiments import m6_gate2 as g
from weightwright.provenance.hashing import sha256_ids

ROOT = Path(__file__).resolve().parents[1]
MAT = g.get_material("llama-coding")
BASE, FT = MAT.base, MAT.experts[0].model_id
N = {"ifeval": 270, "humanevalplus": 82, "mbppplus": 189}


def _cfg(name: str = "M6-gate2-llama-coding") -> dict:
    return yaml.safe_load((ROOT / "prereg" / f"{name}.yaml").read_text(encoding="utf-8"))


def test_prereg_matches_code_and_item_hashes():
    cfg = _cfg()
    g.check_prereg(MAT, cfg)
    assert len(cfg["seed_indices"]) == 16 and cfg["gate"]["loss_min"] == 0.03
    ids = g.selected_ids(MAT)
    assert set(cfg["item_ids_sha256"]) == set(MAT.tasks) == set(ids)
    for t, v in ids.items():
        assert sha256_ids(v) == cfg["item_ids_sha256"][t] and len(v) == N[t]
    for t, h in cfg["half_b_ids_sha256"].items():
        assert sha256_ids(g.halves(t)[1]) == h
    bad = {**cfg, "gate": {**cfg["gate"], "loss_min": 0.05}}
    with pytest.raises(RuntimeError, match="gate"):
        g.check_prereg(MAT, bad)


def test_halves_are_disjoint_and_cover_the_task():
    for t, n in g.HALF_A.items():
        a, b = g.halves(t)
        assert len(a) == n and not set(a) & set(b)
        assert sorted(a + b) == sorted(splits.load(t).ids("dev"))


def test_material_tasks():
    assert MAT.tasks == ["ifeval", "humanevalplus", "mbppplus"]
    assert MAT.tasks_of(MAT.experts[0]) == MAT.tasks and MAT.kind == "m6-gate2-llama-coding"
    with pytest.raises(WwError):
        g.get_material("nope")


def _scores(acc: dict[str, dict[str, float]], scale: int = 1, seed: int = 0) -> dict:
    """Synthetic paired item scores: a shared latent difficulty per item, 16 samples per item."""
    rng = np.random.default_rng(seed)
    out: dict = {m: {} for m in acc}
    for t, n in N.items():
        u = rng.random(n * scale)
        for m, a in acc.items():
            if t in a:
                p = np.clip(a[t] + (0.5 - u) * 0.8, 0, 1)
                out[m][t] = rng.binomial(16, p) / 16
    return out


def _n(scores: dict) -> dict[str, int]:
    return {t: len(v) for by_task in scores.values() for t, v in by_task.items()}


B = {"ifeval": 0.68, "humanevalplus": 0.50, "mbppplus": 0.55}


def test_gate_qualifies_and_names_its_reasons():
    e = MAT.experts[0]
    trade = {"ifeval": 0.50, "humanevalplus": 0.60, "mbppplus": 0.62}
    s = _scores({BASE: B, FT: trade}, scale=4)
    out = g.gate(g.boot_means(s, 2000, 1), BASE, e, _n(s))
    assert out["qualifies"] and out["reasons"] == []
    assert out["gain"]["clear"] and out["loss"]["clear"] and out["loss"]["at_least_min"]
    assert set(out["gain_per_task"]) == set(e.gain_tasks)
    # pooled gain weights the tasks by their items
    w = out["gain_per_task"]
    pooled = (w["humanevalplus"]["value"] * 82 + w["mbppplus"]["value"] * 189) / 271
    assert abs(pooled - out["gain"]["value"]) < 1e-9

    same = _scores({BASE: B, FT: dict(B)}, scale=4)
    out = g.gate(g.boot_means(same, 2000, 1), BASE, e, _n(same))
    assert not out["qualifies"] and set(out["reasons"]) == {"gain_not_clear", "damage_not_clear"}

    damage_only = _scores({BASE: B, FT: {**B, "ifeval": 0.50}}, scale=4)
    out = g.gate(g.boot_means(damage_only, 2000, 1), BASE, e, _n(damage_only))
    assert not out["qualifies"] and out["reasons"] == ["gain_not_clear"]

    small = _scores({BASE: B, FT: {"ifeval": 0.665, "humanevalplus": 0.60, "mbppplus": 0.62}}, scale=40)
    out = g.gate(g.boot_means(small, 500, 1), BASE, e, _n(small))
    assert out["loss"]["clear"] and not out["loss"]["at_least_min"]
    assert not out["qualifies"] and out["reasons"] == ["damage_below_min"]


def test_select_takes_the_first_qualifying_expert():
    gates = [{"expert": "coding", "qualifies": False}, {"expert": "math", "qualifies": True}]
    assert g.select(gates) == "math"
    assert (
        g.select([{"expert": "coding", "qualifies": True}, {"expert": "math", "qualifies": True}]) == "coding"
    )
    assert g.select([{"expert": "coding", "qualifies": False}]) is None


def test_boot_draws_of_a_task_do_not_depend_on_the_other_models():
    ft = {"ifeval": 0.50, "humanevalplus": 0.60, "mbppplus": 0.62}
    s2 = _scores({BASE: B, FT: ft})
    s3 = {**s2, "wise-ft-0.5": {"ifeval": s2[BASE]["ifeval"].copy()}}
    a, b = g.boot_means(s2, 300, 7), g.boot_means(s3, 300, 7)
    for m in (BASE, FT):
        for t in N:
            assert np.array_equal(a[m][t], b[m][t])
    assert "humanevalplus" not in b["wise-ft-0.5"]


def test_score_arrays_average_samples_and_check_counts():
    items = {"ifeval": [{"id": "a"}, {"id": "b"}]}
    rows = [{"id": i, "correct": c} for i, cs in (("a", [1] * 8 + [0] * 8), ("b", [1] * 16)) for c in cs]
    s = g.score_arrays({"m": {"ifeval": rows}}, items, 16)
    assert s["m"]["ifeval"].tolist() == [0.5, 1.0]
    with pytest.raises(WwError, match="samples per item"):
        g.score_arrays({"m": {"ifeval": rows[:-1]}}, items, 16)
    with pytest.raises(WwError, match="1 of 2 items"):
        g.score_arrays({"m": {"ifeval": rows[:16]}}, items, 16)


def test_merge_table_shares():
    ft = {"ifeval": 0.50, "humanevalplus": 0.62, "mbppplus": 0.67}
    mid = {t: (B[t] + ft[t]) / 2 for t in B}
    s = _scores({BASE: B, FT: ft, "mid": mid, "like-base": dict(B)}, scale=8)
    bm = g.boot_means(s, 1000, 3)
    tab = g.merge_table(bm, BASE, MAT.experts[0], ["mid", "like-base"], _n(s))
    assert abs(tab["mid"]["gain_kept"] - 0.5) < 0.15 and abs(tab["mid"]["loss_recovered"] - 0.5) < 0.15
    assert abs(tab["like-base"]["gain_kept"]) < 0.15 and abs(tab["like-base"]["loss_recovered"] - 1) < 0.15
    lo, hi = tab["mid"]["gain_kept_ci95"]
    assert lo < tab["mid"]["gain_kept"] < hi and tab["mid"]["draws_without_gap"] == 0
    same = _scores({BASE: B, FT: dict(B), "m": dict(B)})
    tab = g.merge_table(g.boot_means(same, 200, 3), BASE, MAT.experts[0], ["m"], _n(same))
    assert "NaN" not in json.dumps(tab, allow_nan=False)  # no gap in many draws: shares are None, never NaN


def _diag(models: list[str]) -> dict:
    graded = [{"cut": False, "loop_fired_at_tokens": None, "n_tokens": 10, "base_pass": True}]
    raw = [{"text": "```python\npass\n```"}, {"text": "no code"}]
    one = g.diagnostics({"humanevalplus": graded, "ifeval": graded}, {"humanevalplus": raw})
    assert one["humanevalplus"]["no_code_fence_share"] == 0.5 and "no_code_fence_share" not in one["ifeval"]
    return {m: one for m in models}


def test_results_serialize_and_report_renders_in_every_path():
    """The end of a long run must not crash: stop, stage 2 and the smoke all go through json and the report."""
    cfg = _cfg()
    ft = {"ifeval": 0.50, "humanevalplus": 0.62, "mbppplus": 0.67}
    tele = {"all": {"temp_c_max": 80, "temp_c_mean": 70, "power_w_max": 140, "power_w_mean": 100,
                    "hw_thermal_slowdown_share": 0.0, "sw_thermal_slowdown_share": 0.3, "samples": 3}}  # fmt: skip
    stop = g.analyze(MAT, _scores({BASE: B, FT: dict(B)}), [])
    assert stop["outcome"] == "not_measurable" and stop["stage2"] is None
    s = _scores({BASE: B, FT: ft, "wise-ft-0.3": B, "wise-ft-0.5": ft}, scale=4)
    first = g.analyze(MAT, {k: s[k] for k in (BASE, FT)}, [])
    full = g.analyze(MAT, s, ["wise-ft-0.3", "wise-ft-0.5"])
    assert first["outcome"] == full["outcome"] == "measurable" and first["stage2"] is None
    assert first["stage1"] == full["stage1"]  # the gate's numbers do not move when the merges are added
    assert set(full["stage2"]["merges"]) == {"wise-ft-0.3", "wise-ft-0.5"}
    for res in (stop, full):
        res.update(diagnostics=_diag(list(res["accuracy"])), telemetry=tele, attempts=2)
        res["outcome_meaning"] = cfg["outcomes"][res["outcome"]]
        res["evaluation_seconds"] = {"x__ifeval": 12.3}
        assert "NaN" not in json.dumps(res, allow_nan=False)
        report = "\n".join(g.report_lines(MAT, res))
        assert f"**Outcome: {res['outcome']}**" in report and "Stage 1: gate" in report
    assert "Stage 2" in "\n".join(g.report_lines(MAT, full))
    assert "Stage 2" not in "\n".join(g.report_lines(MAT, stop))
    smoke = {"accuracy": stop["accuracy"], "diagnostics": _diag([BASE]), "telemetry": tele}
    report = "\n".join(g.report_lines(MAT, smoke))
    assert "Outcome" not in report and "Accuracy" in report


def test_smoke_ids_are_a_subset_of_the_run_items():
    ids, smoke = g.selected_ids(MAT), g.smoke_ids(MAT)
    for t in MAT.tasks:
        assert len(smoke[t]) == g.SMOKE_ITEMS and set(smoke[t]) <= set(ids[t])


def test_cli_lists_the_experiment():
    from weightwright.cli import EXPERIMENTS

    for name in (
        "m6-gate2-llama-coding",
        "m6-gate2-llama-coding-smoke",
        "m6-gate2-gemma",
        "m6-gate2-gemma-smoke",
    ):
        module, func, _ = EXPERIMENTS[name]
        assert module == "m6_gate2" and callable(getattr(g, func))


# ---- the Gemma material: two experts, GSM8K with the lenient grader ---------------------------------------------
GEMMA = g.get_material("gemma")


def test_gemma_prereg_matches_code_and_item_hashes():
    cfg = _cfg("M6-gate2-gemma")
    g.check_prereg(GEMMA, cfg)
    ids = g.selected_ids(GEMMA)
    assert set(cfg["item_ids_sha256"]) == set(GEMMA.tasks) == set(ids)
    for t, v in ids.items():
        assert sha256_ids(v) == cfg["item_ids_sha256"][t]
    assert len(ids["gsm8k"]) == 660
    # the coding halves and IFEval are the Llama material's items
    llama = _cfg()["item_ids_sha256"]
    assert all(cfg["item_ids_sha256"][t] == h for t, h in llama.items())
    from weightwright.bench import tasks as suite

    mode = suite.get_mode(GEMMA.mode)
    assert cfg["sampling"] == mode.sampling and mode.sampling["stop_token_ids"] == [1, 107]
    assert mode.max_tokens == 4096 and not mode.thinking


def test_gemma_tasks_and_preference_order():
    coding, math = GEMMA.experts
    assert (coding.key, math.key) == ("coding", "math")
    assert GEMMA.tasks == ["ifeval", "humanevalplus", "mbppplus", "gsm8k"]
    assert GEMMA.tasks_of(coding) == ["ifeval", "humanevalplus", "mbppplus"]
    assert GEMMA.tasks_of(math) == ["ifeval", "gsm8k"]
    smoke = g.smoke_ids(GEMMA)
    assert all(i.startswith("gsm8k/train/") for i in smoke["gsm8k"])  # the smoke leaves the test split closed


def test_lenient_array_counts_an_unboxed_last_number():
    items = [{"id": "a", "answer": "12"}, {"id": "b", "answer": "7"}]
    rows = [{"id": "a", "text": "so the answer is 12"}] * 2
    rows += [{"id": "b", "text": "\\boxed{7}"}, {"id": "b", "text": "it is 8"}]
    assert g.lenient_array(rows, items, 2).tolist() == [1.0, 0.5]
    with pytest.raises(WwError):
        g.lenient_array(rows[:3], items, 2)


def test_gemma_analysis_selects_coding_first_then_math():
    n = {"ifeval": 270, "humanevalplus": 82, "mbppplus": 189, "gsm8k": 660}
    base = {"ifeval": 0.68, "humanevalplus": 0.45, "mbppplus": 0.50, "gsm8k": 0.55, g.LENIENT: 0.60}
    cod, mth = (e.model_id for e in GEMMA.experts)

    def scores(acc: dict, seed: int = 0) -> dict:
        rng = np.random.default_rng(seed)
        out: dict = {m: {} for m in acc}
        for t in [*n, g.LENIENT]:
            u = rng.random(4 * n.get(t, n["gsm8k"]))
            for m, a in acc.items():
                if t in a:
                    out[m][t] = rng.binomial(16, np.clip(a[t] + (0.5 - u) * 0.8, 0, 1)) / 16
        return out

    good_coding = {"ifeval": 0.50, "humanevalplus": 0.56, "mbppplus": 0.60}
    good_math = {"ifeval": 0.52, "gsm8k": 0.66, g.LENIENT: 0.62}
    flat_coding = {"ifeval": 0.50, "humanevalplus": 0.45, "mbppplus": 0.50}
    both = g.analyze(GEMMA, scores({GEMMA.base: base, cod: good_coding, mth: good_math}), [])
    assert both["outcome"] == "measurable" and both["stage1"]["selected"] == "coding"
    merged = {"wise-ft-0.3": good_math, "wise-ft-0.5": good_math}
    s = scores({GEMMA.base: base, cod: flat_coding, mth: good_math, **merged})
    only_math = g.analyze(GEMMA, {k: s[k] for k in (GEMMA.base, cod, mth)}, [])
    assert only_math["stage1"]["selected"] == "math" and only_math["stage2"] is None
    math_gate = only_math["stage1"]["gates"][1]
    assert math_gate["gain_lenient"]["value"] < math_gate["gain"]["value"]  # part of the gain is format
    none = g.analyze(GEMMA, scores({GEMMA.base: base, cod: flat_coding, mth: {**base}}), [])
    assert none["outcome"] == "not_measurable" and none["stage1"]["selected"] is None
    full = g.analyze(GEMMA, s, list(merged))
    # the gates' numbers do not move when the merges are added
    assert full["stage2"]["expert"] == "math" and full["stage1"] == only_math["stage1"]
    for res in (both, only_math, none, full):
        assert "NaN" not in json.dumps(res, allow_nan=False)
        report = "\n".join(g.report_lines(GEMMA, res))
        assert "lenient grader" in report and f"**Outcome: {res['outcome']}**" in report
