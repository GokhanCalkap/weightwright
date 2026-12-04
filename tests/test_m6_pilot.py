"""M6 pilot: the prereg matches the code, the stage 1 gate, the stage 2 repair verdict, and GPU telemetry."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import yaml

from weightwright import sysinfo
from weightwright.experiments import m6_pilot as p

ROOT = Path(__file__).resolve().parents[1]


def test_prereg_matches_code():
    cfg = yaml.safe_load((ROOT / "prereg" / "M6-pilot.yaml").read_text(encoding="utf-8"))
    p.check_prereg(cfg)
    assert set(cfg["item_ids_sha256"]) == set(p.ORDER)


def _scores(acc: dict[str, dict[str, float]], n: int = 400, seed: int = 0) -> dict:
    """Synthetic paired scores: every model shares a latent item difficulty, so differences are paired."""
    rng = np.random.default_rng(seed)
    out: dict = {m: {} for m in acc}
    for t in [*p.CODING, *p.GENERAL]:
        u = rng.random(n)
        for m, a in acc.items():
            out[m][t] = (u < a.get(t, 0.6)).astype(float)
    return out


def _bm(acc, **kw):
    return p.boot_means(_scores(acc, **kw), draws=2000, seed=1)


def test_gate_qualifies_clear_tradeoff_and_stops_otherwise():
    base = {t: 0.6 for t in [*p.CODING, *p.GENERAL]}
    trade = {**{t: 0.75 for t in p.CODING}, **{t: 0.45 for t in p.GENERAL}}
    same = dict(base)
    g = p.gate(_bm({"b": base, "ft": trade, "ft2": same}), "b", ["ft", "ft2"])
    assert g["qualified"] == ["ft"] and g["chosen"] == "ft"
    assert g["per_fine_tune"]["ft"]["gain"]["passed_via"] == "domain"
    assert abs(g["per_fine_tune"]["ft"]["gain"]["value"] - 0.15) < 0.03
    g2 = p.gate(_bm({"b": base, "ft2": same}), "b", ["ft2"])
    assert g2["chosen"] is None


def test_gate_classes_small_tradeoff_and_no_clear_tradeoff():
    base = {t: 0.6 for t in [*p.CODING, *p.GENERAL]}
    small = {**{t: 0.66 for t in p.CODING}, **{t: 0.54 for t in p.GENERAL}}  # clear but below 8 points
    g = p.gate(_bm({"b": base, "s": small, "same": dict(base)}), "b", ["s", "same"])
    assert g["per_fine_tune"]["s"]["class"] == "small_tradeoff"
    assert g["per_fine_tune"]["same"]["class"] == "no_clear_tradeoff"
    assert g["chosen"] is None and g["outcome"] == "stop_small_tradeoff"
    g2 = p.gate(_bm({"b": base, "same": dict(base)}), "b", ["same"])
    assert g2["outcome"] == "stop_no_clear_tradeoff"
    gain_only = {**{t: 0.75 for t in p.CODING}, **{t: 0.6 for t in p.GENERAL}}
    g3 = p.gate(_bm({"b": base, "g": gain_only}), "b", ["g"])
    assert g3["per_fine_tune"]["g"]["class"] == "no_clear_tradeoff"
    trade = {**{t: 0.75 for t in p.CODING}, **{t: 0.45 for t in p.GENERAL}}
    g4 = p.gate(_bm({"b": base, "t": trade}), "b", ["t"])
    assert g4["per_fine_tune"]["t"]["class"] == "qualifies" and g4["outcome"] is None


def test_repair_draws_without_gap_never_give_nan():
    """Draws where the fine-tune's gap is zero or negative count against both decisions instead of giving NaN."""
    draws = 120

    def const(v: float) -> np.ndarray:
        return np.full(draws, v)

    def bm_with(no_gap: int) -> dict:
        gap = const(0.10)
        gap[:no_gap] = 0.0
        return {
            "b": {"c": const(0.5), "c:obs": np.array(0.5), "g": const(0.6), "g:obs": np.array(0.6)},
            "ft": {"c": 0.5 + gap, "c:obs": np.array(0.6), "g": const(0.5), "g:obs": np.array(0.5)},
            "m": {"c": const(0.59), "c:obs": np.array(0.59), "g": const(0.59), "g:obs": np.array(0.59)},
        }

    r = p.repair(bm_with(6), "b", "ft", ["m"], ["c"], ["g"])  # 5 % of draws: more than the 1.67 % quantile
    m = r["merges"]["m"]
    assert m["draws_without_gap"] == 6 and m["sum_lower"] is None and m["sum_upper"] is None
    assert m["gain_kept"] > 0.5 and m["loss_recovered"] > 0.5 and not m["hope"]
    assert r["verdict"] == "undetermined"
    assert "NaN" not in json.dumps(r) and "Infinity" not in json.dumps(r)
    m1 = p.repair(bm_with(1), "b", "ft", ["m"], ["c"], ["g"])["merges"]["m"]  # one draw: bounds stay finite
    assert m1["draws_without_gap"] == 1 and m1["sum_lower"] is not None and m1["hope"]


def test_results_serialize_and_report_renders_for_stop_and_stage2():
    """The end of a long run must not crash: results go through json and report_lines in both paths."""
    cfg = yaml.safe_load((ROOT / "prereg" / "M6-pilot.yaml").read_text(encoding="utf-8"))
    base = {t: 0.6 for t in [*p.CODING, *p.GENERAL]}
    ft = {**{t: 0.8 for t in p.CODING}, **{t: 0.4 for t in p.GENERAL}}
    good = {**{t: 0.78 for t in p.CODING}, **{t: 0.58 for t in p.GENERAL}}
    rows = [{"id": "x", "cut": False, "loop_fired_at_tokens": None, "n_tokens": 10}]
    diag = {m: {t: rows for t in [*p.CODING, *p.GENERAL]} for m in ("b", "ft")}
    scores = _scores({"b": base, "same": dict(base)})
    stop = {
        "accuracy": p._accuracies(scores),
        "diagnostics": p.diagnostics(diag),
        "stage1": p.gate(p.boot_means(scores, 500, 1), "b", ["same"]),
        "stage2": None,
    }
    stop["conclusion"] = stop["stage1"]["outcome"]
    stop["outcome_meaning"] = cfg["outcomes"][stop["conclusion"]]
    scores2 = _scores({"b": base, "ft": ft, "good": good}, n=600)
    bm = p.boot_means(scores2, 500, 1)
    g = p.gate(bm, "b", ["ft"])
    r = p.repair(bm, "b", "ft", ["good"], g["per_fine_tune"]["ft"]["gain"]["metric_tasks"],
                 g["per_fine_tune"]["ft"]["loss"]["metric_tasks"])  # fmt: skip
    full = {"accuracy": p._accuracies(scores2), "diagnostics": p.diagnostics(diag), "stage1": g,
            "stage2": {"fine_tune": "ft", **r}, "conclusion": r["verdict"],
            "telemetry": {"all": {"temp_c_max": 80, "temp_c_mean": 70, "power_w_max": 140, "power_w_mean": 100,
                                  "hw_thermal_slowdown_share": 0.0, "sw_thermal_slowdown_share": 0.0,
                                  "samples": 3}}}  # fmt: skip
    full["outcome_meaning"] = cfg["outcomes"][full["conclusion"]]
    for res in (stop, full):
        text = json.dumps(res, allow_nan=False)
        assert "NaN" not in text
        report = "\n".join(p.report_lines(res))
        assert "**Conclusion:**" in report and "Meaning and next step" in report
    assert stop["conclusion"] == "stop_no_clear_tradeoff" and full["conclusion"] == "hope"


def test_diagnostics():
    rows = [
        {"id": "a", "cut": True, "loop_fired_at_tokens": 900, "n_tokens": 8192},
        {"id": "b", "cut": False, "loop_fired_at_tokens": None, "n_tokens": 100},
    ]
    d = p.diagnostics({"m": {"lcb": rows}})["m"]["lcb"]
    assert d == {"cut_share": 0.5, "loop_share": 0.5, "mean_tokens": 4146.0}


def test_gate_task_clause_catches_concentrated_damage():
    base = {t: 0.6 for t in [*p.CODING, *p.GENERAL]}
    ft = {**{t: 0.75 for t in p.CODING}, **base, "ifeval": 0.35}  # general domain -0.083 only via one task
    ft = {**ft, **{t: 0.75 for t in p.CODING}, "mmlu-pro": 0.62, "gsm8k": 0.63}  # domain loss about 0.06
    g = p.gate(_bm({"b": base, "ft": ft}), "b", ["ft"])
    loss = g["per_fine_tune"]["ft"]["loss"]
    assert loss["passed_via"] == "tasks" and loss["metric_tasks"] == ["ifeval"]


def test_repair_verdicts():
    base = {t: 0.6 for t in [*p.CODING, *p.GENERAL]}
    ft = {**{t: 0.8 for t in p.CODING}, **{t: 0.4 for t in p.GENERAL}}
    line = {**{t: 0.7 for t in p.CODING}, **{t: 0.5 for t in p.GENERAL}}  # midpoint: kept + recovered = 1
    good = {**{t: 0.78 for t in p.CODING}, **{t: 0.58 for t in p.GENERAL}}
    bm = _bm({"b": base, "ft": ft, "line": line, "good": good}, n=600)
    r = p.repair(bm, "b", "ft", ["line", "good"], p.CODING, p.GENERAL)
    assert r["merges"]["good"]["hope"] and not r["merges"]["line"]["hope"]
    assert r["verdict"] == "hope"
    r2 = p.repair(bm, "b", "ft", ["line"], p.CODING, p.GENERAL)
    assert abs(r2["merges"]["line"]["sum"] - 1.0) < 0.12
    assert r2["verdict"] == "no_repair_by_simple_merges"


def test_telemetry_parse_and_summary():
    line = "2026/11/08 05:00:00.000, 71.5, 12, 98.20, 140.00, 99, 11500, 2400, 13000, Not Active, Active, Not Active"
    t = sysinfo.parse_telemetry(line)
    assert t["temp_c"] == 71.5 and t["power_w"] == 98.2 and t["memory_used_mib"] == 11500
    assert t["sw_thermal_slowdown"] == "Active"
    na = sysinfo.parse_telemetry("x, [N/A], N/A, 9.1, [N/A]")
    assert na["temp_c"] is None and na["power_w"] == 9.1 and na["power_limit_w"] is None
    s = sysinfo.summarize_telemetry([t, {**t, "temp_c": 60.0, "sw_thermal_slowdown": "Not Active"}])
    assert s["temp_c_max"] == 71.5 and s["temp_c_mean"] == 65.8 and s["sw_thermal_slowdown_share"] == 0.5


def test_gpu_sampler_writes_labelled_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(sysinfo, "gpu_telemetry", lambda: {"temp_c": 50.0, "power_w": 20.0})
    path = tmp_path / "telemetry" / "gpu.jsonl"
    with sysinfo.GpuSampler(path, every_s=0.01) as s:
        s.mark("a")
        time.sleep(0.1)
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert rows and {"label", "unix", "temp_c"} <= set(rows[-1])
    assert s.summary("a")["samples"] >= 1 and s.summary()["temp_c_max"] == 50.0
