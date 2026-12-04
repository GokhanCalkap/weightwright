from __future__ import annotations

import subprocess

import pytest

from weightwright.errors import WwError
from weightwright.experiments import m2


def test_parity_metrics_and_verdict():
    t = {"a": {"token_logprobs": [-1.0, -2.0], "top1_ids": [5, 6], "kl_top20": [0.001, 0.002]}}
    v = {"a": {"token_logprobs": [-1.02, -1.96], "top1_ids": [5, 7]}}
    m = m2.parity_metrics(t, v)
    assert m["tokens"] == 2
    assert m["mean_abs_dlogprob"] == pytest.approx(0.03)
    assert m["mean_signed_dlogprob"] == pytest.approx(0.01)
    assert m["top1_agreement"] == 0.5
    assert m["kl_top20_approx_mean"] == pytest.approx(0.0015)
    verdict = m2.parity_verdict(
        m,
        {"mean_abs_dlogprob": "<= 0.05", "top1_agreement": ">= 0.97", "abs_mean_signed_dlogprob": "<= 0.02"},
    )
    assert not verdict["passed"]
    assert verdict["checks"] == {
        "mean_abs_dlogprob": True,
        "top1_agreement": False,
        "abs_mean_signed_dlogprob": True,
    }


def test_parity_metrics_rejects_length_mismatch():
    with pytest.raises(ValueError):
        m2.parity_metrics(
            {"a": {"token_logprobs": [0.0], "top1_ids": [1]}},
            {"a": {"token_logprobs": [0.0, 0.0], "top1_ids": [1, 1]}},
        )


LOOP = " ".join(["wait let me check this again"] * 20)


def _row(i, text, n_tokens, finish, fired=None):
    return {"id": f"q{i}", "sample": 0, "seed": i, "text": text, "n_tokens": n_tokens, "finish": finish,
            "loop_fired_at_tokens": fired}  # fmt: skip


def test_grade_pilot_and_calibration():
    rows = [
        _row(0, "<think>ok</think> \\boxed{4}", 100, "stop"),  # correct, finished
        _row(1, "<think>" + LOOP + " wai", 1000, "length", fired=300),  # true stop
        _row(2, "<think>" + LOOP + "</think> \\boxed{5}", 400, "stop", fired=350),  # false stop (finished)
        _row(3, "<think>" + LOOP + " wai", 1000, "length"),  # missed loop
        _row(4, "<think>long but no loop " + " ".join(f"w{i}" for i in range(300)), 1000, "length"),
    ]
    gold = {"q0": "4", "q1": "4", "q2": "5", "q3": "1", "q4": "2"}
    graded = m2.grade_rows(rows, gold, max_tokens=1000)
    assert [g["correct"] for g in graded] == [True, False, True, False, False]
    assert [g["cut"] for g in graded] == [False, True, False, True, True]
    assert [g["loop_end"] for g in graded] == [False, True, False, True, False]

    met = m2.pilot_metrics(graded, 1000)
    assert met["cut_share"]["mean"] == pytest.approx(0.6)
    assert met["loop_end_share"]["mean"] == pytest.approx(0.4)
    assert met["accuracy"]["mean"] == pytest.approx(0.4)
    assert met["failures"]["cut_at_max_tokens"] == 3

    cal = m2.early_stop_calibration(graded, 1000)
    assert (cal["fired"], cal["true_stop"], cal["false_stop"], cal["missed_loops"]) == (2, 1, 1, 1)
    assert cal["false_stop_correct"] == 1
    assert cal["saved_tokens"] == 700
    assert cal["false_stop_per_finished"] == pytest.approx(0.5)


def test_select_is_deterministic():
    items = [{"id": f"x{i}"} for i in range(50)]
    a = m2.select(items, 5, "s")
    assert a == m2.select(list(reversed(items)), 5, "s")
    assert len({it["id"] for it in a}) == 5


def test_mean_se():
    r = m2.mean_se([1.0, 0.0, 1.0, 0.0])
    assert r["mean"] == 0.5 and r["se"] == pytest.approx(0.2887, abs=1e-3)


# ---- pre-registration lock -------------------------------------------------------------------------------------


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_prereg_lock_requires_commit(tmp_path, monkeypatch):
    from weightwright.protocol import prereg

    monkeypatch.setattr(prereg, "repo_root", lambda: tmp_path)
    (tmp_path / "prereg").mkdir()
    f = tmp_path / "prereg" / "X.yaml"
    f.write_text("id: X\nthreshold: 0.5\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "init")
    with pytest.raises(WwError, match="not committed"):
        prereg.lock_prereg("X")
    _git(tmp_path, "add", "prereg/X.yaml")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "prereg")
    rec = prereg.lock_prereg("X")
    assert rec["content"]["threshold"] == 0.5 and len(rec["commit"]) == 40 and len(rec["sha256"]) == 64
    f.write_text("id: X\nthreshold: 0.1\n", encoding="utf-8")
    with pytest.raises(WwError, match="uncommitted"):
        prereg.lock_prereg("X")
    with pytest.raises(WwError, match="no pre-registration"):
        prereg.lock_prereg("missing")


def test_repo_prereg_m2_parses():
    import yaml

    from weightwright.config.settings import repo_root

    data = yaml.safe_load((repo_root() / "prereg" / "M2.yaml").read_text(encoding="utf-8"))
    exps = data["experiments"]
    assert exps["pilot_loops"]["sampling"] == m2.mathd.SAMPLING_THINKING_EXP8
    assert m2.num(exps["pilot_loops"]["reproduced_if"].split(">=")[1]) == 0.5
    assert set(exps["parity"]["pass_if"]) == {
        "mean_abs_dlogprob",
        "top1_agreement",
        "abs_mean_signed_dlogprob",
    }


def test_repo_prereg_a2_versions_parse():
    import yaml

    from weightwright.config.settings import repo_root

    v1 = yaml.safe_load((repo_root() / "prereg" / "M3-A2.yaml").read_text(encoding="utf-8"))
    v2 = yaml.safe_load((repo_root() / "prereg" / "M3-A2v2.yaml").read_text(encoding="utf-8"))
    assert v1["version"] == 1 and v2["version"] == 2
    assert v2["diagnosis"]["method"] == "total"
    assert set(v2["planting"]["layers"]).isdisjoint(v1["planting"]["layers"])  # unseen layers
    assert v2["planting"]["random_seed_base"] != 1234 and v2["planting"]["token"] != " banana"
    gc = v2["secondary_generation_check"]["condition"]
    assert gc["layer"] in v2["planting"]["layers"]
