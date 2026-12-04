"""M6 Llama pilot: prereg matches the code, item selection, the gate, the repair verdict, per-item sample means, and
the Llama prompt details (fixed date, no double BOS)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from weightwright.bench import tasks as suite
from weightwright.errors import WwError
from weightwright.experiments import m6_llama as p
from weightwright.provenance.hashing import sha256_ids

ROOT = Path(__file__).resolve().parents[1]


def _cfg() -> dict:
    return yaml.safe_load((ROOT / "prereg" / "M6-llama.yaml").read_text(encoding="utf-8"))


def test_prereg_matches_code_and_item_hashes():
    cfg = _cfg()
    p.check_prereg(cfg)
    assert cfg["version"] == 2 and len(cfg["seed_indices"]) == 8
    ids = p.selected_ids()
    assert set(cfg["item_ids_sha256"]) == set(p.ORDER) == set(ids)
    for t, v in ids.items():
        assert sha256_ids(v) == cfg["item_ids_sha256"][t]
    assert len(ids["gsm8k"]) == 660 and len(ids["ifeval"]) == 270


def test_gsm8k_half_a_is_inside_the_test_split_and_disjoint_from_dev():
    from weightwright.bench import splits

    s = splits.load("gsm8k")
    half = set(p.gsm8k_half_a())
    assert half <= set(s.parts["sealed"])
    assert not half & set(s.ids("dev"))


def _scores(acc: dict[str, dict[str, float]], n: int = 600, seed: int = 0) -> dict:
    """Synthetic paired item scores (shared latent difficulty)."""
    rng = np.random.default_rng(seed)
    out: dict = {m: {} for m in acc}
    for t in p.ORDER:
        u = rng.random(n)
        for m, a in acc.items():
            out[m][t] = (u < a.get(t, 0.6)).astype(float)
    return out


def _bm(acc, **kw):
    return p.boot_means(_scores(acc, **kw), draws=2000, seed=1)


BASE = {"gsm8k": 0.72, "ifeval": 0.67}


def test_gate_classes():
    trade = {"gsm8k": 0.80, "ifeval": 0.53}
    g = p.gate(_bm({"b": BASE, "ft": trade}), "b", "ft")
    assert g["class"] == "qualifies" and g["outcome"] is None
    assert abs(g["gain"]["value"] - 0.08) < 0.01 and abs(g["loss"]["value"] - 0.14) < 0.01
    small = {"gsm8k": 0.75, "ifeval": 0.635}  # clear (paired, shared difficulty) but below 4 / 5 points
    g = p.gate(_bm({"b": BASE, "ft": small}, n=3000), "b", "ft")
    assert g["class"] == "small_tradeoff" and g["outcome"] == "stop_small_tradeoff"
    g = p.gate(_bm({"b": BASE, "ft": dict(BASE)}), "b", "ft")
    assert g["class"] == "no_clear_tradeoff" and g["outcome"] == "stop_no_clear_tradeoff"
    gain_only = {"gsm8k": 0.82, "ifeval": 0.67}
    assert p.gate(_bm({"b": BASE, "ft": gain_only}), "b", "ft")["class"] == "no_clear_tradeoff"


def test_repair_verdicts():
    ft = {"gsm8k": 0.80, "ifeval": 0.53}
    good = {"gsm8k": 0.79, "ifeval": 0.66}  # keeps ~0.9, recovers ~0.9: well above the line
    line = {"gsm8k": 0.76, "ifeval": 0.60}  # halfway on the line
    r = p.repair(_bm({"b": BASE, "ft": ft, "good": good, "line": line}, n=2000), "b", "ft", ["good", "line"])
    assert r["verdict"] == "hope" and r["merges"]["good"]["hope"] and not r["merges"]["line"]["hope"]
    assert abs(r["merges"]["line"]["sum"] - 1.0) < 0.1
    base_like = dict(BASE)  # recovers all, keeps nothing: sum about 1, never hope
    r = p.repair(_bm({"b": BASE, "ft": ft, "m": base_like}, n=2000), "b", "ft", ["m"])
    assert r["verdict"] == "no_repair_by_simple_merges" and not r["merges"]["m"]["hope"]


def test_repair_without_gap_is_never_hope_and_never_nan():
    r = p.repair(_bm({"b": BASE, "ft": dict(BASE), "m": dict(BASE)}), "b", "ft", ["m"])
    m = r["merges"]["m"]
    assert r["verdict"] == "undetermined" and not m["hope"]
    assert m["sum_lower"] is None and m["sum_upper"] is None and m["draws_without_gap"] == 2000


def test_score_arrays_average_samples_and_check_counts():
    items = {"gsm8k": [{"id": "a"}, {"id": "b"}]}
    k = len(p.SEED_INDICES)
    half = [1] * (k // 2) + [0] * (k - k // 2)
    rows = [{"id": i, "correct": c} for i, cs in (("a", half), ("b", [1] * k)) for c in cs]
    s = p.score_arrays({"m": {"gsm8k": rows}}, items)
    assert s["m"]["gsm8k"].tolist() == [0.5, 1.0]
    with pytest.raises(WwError, match="samples per item"):
        p.score_arrays({"m": {"gsm8k": rows[:-1]}}, items)


def test_results_serialize_and_report_renders_for_smoke_stop_and_stage2():
    """The end of a long run must not crash: results go through json and report_lines in every path (an earlier
    smoke run crashed here because it has no gate)."""
    import json

    cfg = _cfg()
    rows = [{"id": "x", "cut": False, "loop_fired_at_tokens": None, "n_tokens": 10, "pred": None}]
    diag = {m: {t: rows for t in p.ORDER} for m in ("b", "ft")}
    tele = {"all": {"temp_c_max": 80, "temp_c_mean": 70, "power_w_max": 140, "power_w_mean": 100,
                    "hw_thermal_slowdown_share": 0.0, "sw_thermal_slowdown_share": 0.3, "samples": 3}}  # fmt: skip
    ft = {"gsm8k": 0.80, "ifeval": 0.53}
    good = {"gsm8k": 0.79, "ifeval": 0.66}
    s_same = _scores({"b": BASE, "ft": dict(BASE)})
    s_full = _scores({"b": BASE, "ft": ft, "good": good}, n=2000)
    smoke = {"accuracy": p._accuracies(s_same), "diagnostics": p.diagnostics(diag), "stage1": None, "stage2": None,
             "conclusion": "dev smoke", "evaluation_seconds": {"b__gsm8k": 12.3}, "telemetry": tele}  # fmt: skip
    g = p.gate(p.boot_means(s_same, 500, 1), "b", "ft")
    stop = {"accuracy": p._accuracies(s_same), "diagnostics": p.diagnostics(diag), "stage1": g, "stage2": None,
            "conclusion": g["outcome"]}  # fmt: skip
    stop["outcome_meaning"] = cfg["outcomes"][stop["conclusion"]]
    bm = p.boot_means(s_full, 500, 1)
    r = p.repair(bm, "b", "ft", ["good"])
    full = {"accuracy": p._accuracies(s_full), "diagnostics": p.diagnostics(diag), "stage1": p.gate(bm, "b", "ft"),
            "stage2": r, "conclusion": r["verdict"], "telemetry": tele}  # fmt: skip
    full["outcome_meaning"] = cfg["outcomes"][full["conclusion"]]
    for res in (smoke, stop, full):
        assert "NaN" not in json.dumps(res, allow_nan=False)
        report = "\n".join(p.report_lines(res))
        assert "**Conclusion:**" in report
    assert "Stage 1 gate" not in "\n".join(p.report_lines(smoke))
    assert stop["conclusion"] == "stop_no_clear_tradeoff" and full["conclusion"] == "hope"


class _Tok:
    """Minimal tokenizer: a template that writes a BOS and a date, and an encoder that may add a BOS itself."""

    bos_token = "<|begin_of_text|>"
    bos_token_id = 1

    def __init__(self, adds_bos: bool):
        self.adds_bos = adds_bos

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, date_string="today", **kw):
        return f"{self.bos_token}[{date_string}]{messages[0]['content']}"

    def __call__(self, text):
        class R:
            input_ids = [1, 7] if self.adds_bos else [7]

        return R()


def test_llama_prompt_has_fixed_date_and_single_bos():
    mode = suite.get_mode("llama32-instruct")
    assert mode.template_kwargs == {"date_string": "26 Jul 2024"} and not mode.thinking
    item = {"id": "x", "question": "Q"}
    text = suite.chat_prompt(_Tok(adds_bos=True), suite.get_task("ifeval"), item, mode)
    assert text == "[26 Jul 2024]Q"
    text = suite.chat_prompt(_Tok(adds_bos=False), suite.get_task("ifeval"), item, mode)
    assert text.startswith("<|begin_of_text|>")
