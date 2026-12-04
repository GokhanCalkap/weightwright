from __future__ import annotations

import random

import pytest
import yaml

from weightwright.config.settings import repo_root
from weightwright.data.splits import SplitSet
from weightwright.domains.pack import GSM8K_NO_THINKING as GSM
from weightwright.errors import SealedError, WwError
from weightwright.eval import evaluate as ev
from weightwright.experiments import e2mini_data, m4
from weightwright.provenance.run import RunDir


def _worker_rows(ids, k, rng, p=0.6):
    rows = []
    for i in ids:
        for s in range(k):
            ok = rng.random() < p
            text = "\\boxed{7}" if ok else "\\boxed{8}"
            rows.append(
                {"id": i, "sample": s, "seed": 1000 + s, "text": text, "n_tokens": 50, "finish": "stop"}
            )
    return rows


def _graded(ids, k, seed, seed_indices):
    rows = _worker_rows(ids, k, random.Random(seed))
    return ev.grade_rows(GSM, rows, dict.fromkeys(ids, "7"), seed_indices)


def test_grade_rows_and_summarize():
    ids = [f"q{i}" for i in range(20)]
    g = _graded(ids, 4, 0, [4, 5, 6, 7])
    assert len(g) == 80
    assert {r["seed_index"] for r in g} == {4, 5, 6, 7} and {r["slot"] for r in g} == {0, 1, 2, 3}
    s = ev.summarize(g)
    assert s["answers"] == 80 and s["accuracy"]["n_items"] == 20
    assert s["cut_share"]["mean"] == 0 and s["finished_answers"] == 80
    assert s["format"]["no_boxed_finished"] == 0 and s["tokens"]["median"] == 50
    with pytest.raises(WwError):
        ev.grade_rows(GSM, _worker_rows(["zz"], 1, random.Random(0)), {"q0": "7"}, [0])


def test_eval_job_seeds_follow_seed_indices():
    class Tok:
        def apply_chat_template(self, msgs, **kw):
            return msgs[0]["content"]

    from weightwright.domains.math import seed_of

    job = ev.eval_job(GSM, Tok(), "/m", [{"id": "q1", "question": "Q"}], [4, 5])
    assert job["items"][0]["seeds"] == [seed_of("q1", 4), seed_of("q1", 5)]
    assert job["loop_mode"] == "shadow" and job["max_tokens"] == 8192 and job["seed_indices"] == [4, 5]
    assert job["sampling"] == GSM.sampling
    with pytest.raises(WwError):
        ev.eval_job(GSM, Tok(), "/m", [], [1, 1])


def test_evaluate_sealed_logs_the_opening_first(tmp_path, monkeypatch):
    run = RunDir.create(tmp_path, kind="t")
    splits = SplitSet.create(["a", "b", "c"], {"test": 3}, seed="s", sealed={"test"}, rest=None)
    with pytest.raises(SealedError):
        splits.ids("test")
    seen = {}

    def fake_evaluate(run_, name, pack, tok, path, items, seed_indices, engine=None):
        seen["events"] = (run_.path / "events.log").read_text(encoding="utf-8")
        seen["items"] = [it["id"] for it in items]
        return []

    monkeypatch.setattr(ev, "evaluate", fake_evaluate)
    items = {i: {"id": i, "question": "q", "answer": "1"} for i in "abc"}
    ev.evaluate_sealed(run, "final", splits, "test", "campaign end", GSM, None, "/m", items, [0])
    assert "sealed_split_opened" in seen["events"]
    assert sorted(seen["items"]) == ["a", "b", "c"]


def test_aa_compare_on_identical_models_is_within_noise():
    ids = [f"q{i}" for i in range(400)]
    a = _graded(ids, 4, 1, [0, 1, 2, 3])
    b = _graded(ids, 4, 2, [4, 5, 6, 7])
    c = m4.aa_compare(a, b, [400, 1319])
    assert c["flip"]["pairs"] == 1600
    assert 0.35 < c["flip"]["p_d"] < 0.6  # 2 p (1 - p) = 0.48 for p = 0.6
    assert abs(c["paired"]["diff"]) < 4 * c["paired"]["se"]
    assert c["within_item_variance_pooled"]["mean_pq"] == pytest.approx(0.24, abs=0.03)
    assert c["measured_mde"]["1319"] < c["measured_mde"]["400"]
    assert c["gain_breakdown"]["cut_changed"]["diff"] == 0


def test_determinism_and_reference_check():
    ids = ["q0", "q1"]
    a = _graded(ids, 2, 1, [0, 1])
    texts = {(r["id"], r["slot"]): "t" for r in a}
    d = m4.determinism(texts, dict(texts), a, a)
    assert d["identical_text_share"] == 1.0 and d["flip"]["p_d"] == 0
    ref = {"accuracy": 0.566, "se": 0.0313, "consistent_if_abs_z_le": 2}
    r = m4.reference_check({"mean": 0.60, "se": 0.01}, ref)
    assert r["consistent"] and r["z"] == pytest.approx(0.034 / (0.01**2 + 0.0313**2) ** 0.5)
    assert not m4.reference_check({"mean": 0.40, "se": 0.01}, ref)["consistent"]


def test_report_renders_from_results():
    ids = [f"q{i}" for i in range(30)]
    a, b, r = (_graded(ids, 4, s, [0, 1, 2, 3]) for s in (1, 2, 3))
    texts = {(x["id"], x["slot"]): "t" for x in a}
    ref = {"accuracy": 0.566, "se": 0.0313, "consistent_if_abs_z_le": 2}
    from weightwright.eval import stats
    from weightwright.experiments.m2 import early_stop_calibration

    results = {
        "calibration": {
            "summary_a": ev.summarize(a),
            "summary_b": ev.summarize(b),
            "summary_replay": ev.summarize(r),
            "aa": m4.aa_compare(a, b, [30, 1319]),
            "determinism": m4.determinism(texts, texts, a, r),
            "reference_check": m4.reference_check(stats.clustered_mean(a + b), ref),
        },
        "guard": {
            "summary_a": ev.summarize(a),
            "summary_b": ev.summarize(b),
            "aa": m4.aa_compare(a, b, [30]),
        },
        "early_stop_shadow": early_stop_calibration([{**g, "sample": g["slot"]} for g in a], 8192),
        "harness_checks": {"x": True},
    }
    text = "\n".join(m4.report_lines(results))
    assert "A/A difference" in text and "| 1319 |" in text and "Guard set" in text


def test_e2mini_splits_are_disjoint_and_fixed():
    pools = {
        "gsm8k-train": [{"id": f"gsm8k/train/{i:05d}", "answer": "1"} for i in range(800)],
        "gsm8k-test": [{"id": f"gsm8k/test/{i:05d}", "answer": "1"} for i in range(50)],
        "math-train": [{"id": f"math/train/x/{i:05d}", "answer": "" if i < 5 else "1"} for i in range(300)],
    }
    hashes = dict.fromkeys(pools, "h")
    s = e2mini_data.build_splits(pools, hashes)
    tr = s["gsm8k-train"]
    assert tr.sizes() == {"calibration": 500, "dev": 300}
    assert not set(tr.ids("calibration")) & set(tr.ids("dev"))
    with pytest.raises(SealedError):
        s["gsm8k-test"].ids("test")
    guard = s["math-train"].ids("guard")
    assert len(guard) == 200 and not {f"math/train/x/{i:05d}" for i in range(5)} & set(guard)
    assert e2mini_data.build_splits(pools, hashes)["gsm8k-train"].hashes() == tr.hashes()


def test_repo_prereg_m4_aa_parses_and_matches_the_packs():
    root = repo_root()
    cfg = yaml.safe_load((root / "prereg" / "M4-AA.yaml").read_text(encoding="utf-8"))
    m4._check_pack(GSM, cfg["calibration"])
    m4._check_pack(m4.MATH_GUARD_NO_THINKING, cfg["guard"])
    sc, sg = cfg["seeds"]["calibration"], cfg["seeds"]["guard"]
    assert sc["a"] == sc["replay"] == [0, 1, 2, 3] and sc["b"] == [4, 5, 6, 7]
    assert not set(sg["a"]) & set(sg["b"])
    assert cfg["splits"]["gsm8k-train"]["n"] == e2mini_data.CALIBRATION_N
    assert cfg["splits"]["math-train"]["n"] == e2mini_data.GUARD_N
