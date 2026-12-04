"""Editor-driven repair tools for the M6 Llama material: lenient grading, comparison with the pilot's models,
report, workspace budget and scripts (no GPU, no model)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from weightwright.errors import WwError
from weightwright.experiments import m6_llama as ml
from weightwright.repair import candidate as rc


def test_lenient_pred():
    assert rc.lenient_pred("so the answer is \\boxed{42}. Then 7") == "42"
    assert rc.lenient_pred("Total: 1,250 dollars.") == "1250"
    assert rc.lenient_pred("it drops to -3 and then 4.5") == "4.5"
    assert rc.lenient_pred("no digits here") is None


def test_lenient_scores_check_counts():
    items = [{"id": "a", "answer": "3"}, {"id": "b", "answer": "10"}]
    rows = (
        [{"id": "a", "text": "3"}] * 8
        + [{"id": "b", "text": "\\boxed{10}"}] * 4
        + [{"id": "b", "text": "9"}] * 4
    )
    s = rc.lenient_scores(rows, items)
    assert s.tolist() == [1.0, 0.5]
    with pytest.raises(WwError):
        rc.lenient_scores(rows[:-1], items)


def _synthetic(n: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    level = {
        ml.BASE: (0.71, 0.69),
        ml.FINE_TUNE: (0.79, 0.57),
        "wise-ft-0.3": (0.81, 0.66),
        "wise-ft-0.5": (0.83, 0.63),
        "wise-ft-0.7": (0.82, 0.62),
        "lines-0.3": (0.82, 0.63),
        "lines-0.5": (0.82, 0.62),
        "cand-x": (0.84, 0.70),
    }
    scores = {
        m: {
            "gsm8k": np.clip(rng.normal(g, 0.2, n), 0, 1),
            "ifeval": np.clip(rng.normal(i, 0.2, n), 0, 1),
        }
        for m, (g, i) in level.items()
    }
    lenient = {m: np.clip(s["gsm8k"] + 0.02, 0, 1) for m, s in scores.items()}
    return scores, lenient


def test_compare_and_target_check():
    scores, lenient = _synthetic()
    c = rc.compare(scores, lenient, "cand-x")
    d = c["diffs"]["gsm8k"]["wise-ft-0.5"]
    assert d["value"] == pytest.approx(
        scores["cand-x"]["gsm8k"].mean() - scores["wise-ft-0.5"]["gsm8k"].mean()
    )
    assert d["ci95"][0] < d["value"] < d["ci95"][1]
    assert set(c["diffs"]["ifeval"]) == set(rc.REFERENCES) and set(c["lenient_diffs"]) == set(rc.REFERENCES)
    s = c["shares"]
    assert s["sum"] == pytest.approx(s["gain_kept"] + s["loss_recovered"])
    assert s["sum_ci95"][0] is not None and s["sum_ci95"][0] < s["sum"] < s["sum_ci95"][1]
    acc = {m: {t: float(v.mean()) for t, v in by.items()} for m, by in scores.items()}
    tc = rc.target_check(acc, "cand-x")
    assert tc["both_reached"] == (
        acc["cand-x"]["gsm8k"] >= acc["wise-ft-0.5"]["gsm8k"]
        and acc["cand-x"]["ifeval"] >= acc[ml.BASE]["ifeval"]
    )
    # Without IFEval there are no shares and no target check.
    only_g = {m: {"gsm8k": v["gsm8k"]} for m, v in scores.items()}
    assert rc.compare(only_g, lenient, "cand-x")["shares"] is None
    assert rc.target_check({m: {"gsm8k": 0.5} for m in scores}, "cand-x") is None


def test_report_renders():
    scores, lenient = _synthetic()
    acc = {m: {t: float(v.mean()) for t, v in by.items()} for m, by in scores.items()}
    diag = {"cut_share": 0.0, "loop_share": 0.01, "mean_tokens": 240.0}
    r = {
        "candidate": "x",
        "candidate_key": "cand-x",
        "editor": "test-editor",
        "tasks": ["gsm8k", "ifeval"],
        "accuracy": acc,
        "lenient_gsm8k": {m: float(v.mean()) for m, v in lenient.items()},
        "comparison": rc.compare(scores, lenient, "cand-x"),
        "target_check": rc.target_check(acc, "cand-x"),
        "diagnostics": {"cand-x": {"gsm8k": {**diag, "no_answer_share": 0.02}, "ifeval": diag}},
        "evaluation_seconds": {"cand-x__gsm8k": 1200.0},
        "telemetry": {"all": {"temp_c_max": 88, "temp_c_mean": 85, "hw_thermal_slowdown_share": 0.0}},
        "workspace": {"id": "ws", "budget": 2, "used_before": []},
    }
    sec = {"method": "scales", "params": {"default": 0.3, "rules": [{"alpha": 1, "layers": [3]}]}}
    text = "\n".join(rc.report_lines(r, sec))
    assert "Development run, not evidence" in text and "**cand-x**" in text
    assert "gsm8k lenient" in text and "candidate 1 of 2" in text and "default 0.3, 1 rules" in text
    json.dumps(r, default=float)  # results serialize


def test_side_effect_guard_and_report():
    rng = np.random.default_rng(3)
    n = 300
    scores = {m: {"mmlu-pro": rng.random(n), "humanevalplus": rng.random(n)} for m in rc.REFERENCES}
    scores["cand-x"] = {
        "mmlu-pro": np.clip(scores[ml.BASE]["mmlu-pro"] - 0.10, 0, 1),  # clearly below the base
        "humanevalplus": scores[ml.BASE]["humanevalplus"].copy(),  # equal to the base
    }
    c = rc.compare(scores, {}, "cand-x")
    assert c["shares"] is None and c["lenient_diffs"] == {}
    g = rc.side_effect_guard(c, rc.SIDE_TASKS)
    assert g["mmlu-pro"]["flag"] is True and g["mmlu-pro"]["ci95"][1] < rc.SIDE_LIMIT
    assert g["humanevalplus"]["flag"] is False and g["humanevalplus"]["value"] == pytest.approx(0.0)
    diag = {"cut_share": 0.0, "loop_share": 0.0, "mean_tokens": 100.0}
    r = {
        "candidate": "x",
        "candidate_key": "cand-x",
        "editor": "e",
        "tasks": rc.SIDE_TASKS,
        "accuracy": {m: {t: float(v.mean()) for t, v in by.items()} for m, by in scores.items()},
        "comparison": c,
        "side_effect_guard": g,
        "target_check": None,
        "diagnostics": {"cand-x": {t: diag for t in rc.SIDE_TASKS}},
        "workspace": {"id": "ws", "budget": 2, "used_before": ["a", "b"], "counts_against_budget": False},
    }
    text = "\n".join(rc.report_lines(r))
    assert text.startswith("**Side-effect guard: SIDE EFFECT on mmlu-pro**")
    assert "outside the candidate budget" in text and "gsm8k lenient" not in text
    r["side_effect_guard"] = {t: {**v, "flag": False} for t, v in g.items()}
    assert "\n".join(rc.report_lines(r)).startswith("**Side-effect guard: no flag**")
    json.dumps(r, default=float)


def test_side_effect_run_has_fixed_tasks(tmp_path):
    pytest.importorskip("torch")  # run_candidate imports torch before it checks its arguments
    from weightwright.config.settings import Settings

    settings = Settings(data_dir=tmp_path, data_dir_source="flag", config_file=tmp_path / "c.toml")
    with pytest.raises(WwError, match="fixed tasks"):
        rc.run_candidate(settings, tmp_path, "ok", tasks=["gsm8k"], side_effects=True)


def _fake_run(root, name, ws_id, status=None, finalized=True):
    p = root / f"20261110T000000Z-m6-llama-candidate-{name}"
    p.mkdir(parents=True)
    (p / "manifest.json").write_text(json.dumps({"model": {"workspace": {"id": ws_id}}}), encoding="utf-8")
    (p / "results.json").write_text(json.dumps({"status": status} if status else {"x": 1}), encoding="utf-8")
    if finalized:
        (p / "checksums.sha256").write_text("", encoding="utf-8")


def test_budget_counts_only_finished_runs(tmp_path):
    from weightwright.config.settings import Settings

    settings = Settings(data_dir=tmp_path, data_dir_source="flag", config_file=tmp_path / "c.toml")
    runs = settings.runs_dir
    _fake_run(runs, "aaaaaa", "ws1")
    _fake_run(runs, "bbbbbb", "ws1", status="failed")
    _fake_run(runs, "cccccc", "ws1", finalized=False)
    _fake_run(runs, "dddddd", "ws2")
    assert rc.used_candidates(settings, "ws1") == ["20261110T000000Z-m6-llama-candidate-aaaaaa"]


def test_set_budget_and_scripts(tmp_path):
    from weightwright.repair.workspace import _scripts, set_budget

    ws = tmp_path / "ws"
    ws.mkdir()
    with pytest.raises(WwError):
        set_budget(ws, 3, "x")
    (ws / rc.WORKSPACE_FILE).write_text(
        json.dumps({"id": "ws", "budget": 2, "history": []}), encoding="utf-8"
    )
    meta = set_budget(ws, 4, "operator: two more")
    assert meta["budget"] == 4 and meta["history"][-1]["reason"] == "operator: two more"
    assert rc.read_workspace(ws)["budget"] == 4
    with pytest.raises(WwError):
        set_budget(ws, 0, "x")
    sc = _scripts(ws, "ws", "/home/u/data")
    assert set(sc) == {
        "build.sh",
        "eval.sh",
        "watch.sh",
        "status.sh",
        "result.sh",
        "py.sh",
        "probe.sh",
        "genprobe.sh",
        "sidefx.sh",
        "sidefx-result.sh",
        "final.sh",
        "final-result.sh",
    }
    assert "exp m6-llama-final" in sc["final.sh"] and "repair-final" in sc["final.sh"]
    assert "m6-llama-final-??????" in sc["final-result.sh"]
    assert "--method scales" in sc["build.sh"] and "--allow-extra-vocab-rows" in sc["build.sh"]
    assert "--workspace" in sc["eval.sh"] and "EDITOR.txt" in sc["eval.sh"]
    assert "repair probe" in sc["probe.sh"] and "repair-probe-$NAME" in sc["probe.sh"]
    assert "repair genprobe" in sc["genprobe.sh"] and "tr -d '\\r'" in sc["genprobe.sh"]
    assert sc["genprobe.sh"].count("\\\n") == 1 and "\r" not in sc["genprobe.sh"]  # one line continuation
    assert "repair side-effects" in sc["sidefx.sh"] and "repair-sidefx-$NAME" in sc["sidefx.sh"]
    assert sc["sidefx.sh"].count("\\\n") == 1 and "\r" not in sc["sidefx.sh"]
    assert "m6-llama-side-effects" in sc["sidefx-result.sh"] and "\r" not in sc["sidefx-result.sh"]
    assert all(t.startswith("#!/usr/bin/env bash") for t in sc.values())


def test_scripts_point_at_this_checkout():
    from pathlib import PurePosixPath, PureWindowsPath

    from weightwright.config.settings import repo_root
    from weightwright.repair.workspace import _scripts, repo_wsl, wsl_path

    assert wsl_path(PureWindowsPath(r"C:\path\to\repo")) == "/mnt/c/path/to/repo"
    assert wsl_path(PurePosixPath("/mnt/d/x/repo")) == "/mnt/d/x/repo"
    here = repo_wsl()
    assert here.endswith("/" + repo_root().name) and "\\" not in here and ":" not in here
    sc = _scripts(PurePosixPath("/mnt/c/path/to/campaigns/ws"), "ws", "/home/u/data")
    assert all(f'REPO="{here}"\n' in t for t in sc.values())


def test_add_tools_keeps_existing_files(tmp_path):
    from weightwright.config.settings import Settings
    from weightwright.repair.workspace import TOOLS_FILE, add_tools

    settings = Settings(data_dir=tmp_path / "data", data_dir_source="flag", config_file=tmp_path / "c.toml")
    ws = tmp_path / "ws"
    (ws / "scripts").mkdir(parents=True)
    (ws / "scripts" / "eval.sh").write_text("old\n", encoding="utf-8")
    (ws / rc.WORKSPACE_FILE).write_text(
        json.dumps({"id": "ws", "budget": 2, "files": {}, "history": []}), encoding="utf-8"
    )
    meta = add_tools(settings, ws, "editor asked for the probe")
    added = meta["history"][-1]["added"]
    assert "scripts/probe.sh" in added and TOOLS_FILE in added and "scripts/eval.sh" not in added
    assert (ws / "scripts" / "eval.sh").read_text(encoding="utf-8") == "old\n"
    assert set(added) <= set(meta["files"]) and meta["budget"] == 2
    assert "top" in (ws / TOOLS_FILE).read_text(encoding="utf-8")
    assert add_tools(settings, ws, "again")["history"][-1]["added"] == []
    with pytest.raises(WwError):
        add_tools(settings, tmp_path, "x")


def test_candidate_name_and_tasks_are_checked(tmp_path):
    pytest.importorskip("torch")  # run_candidate imports torch before it checks its arguments
    from weightwright.config.settings import Settings

    settings = Settings(data_dir=tmp_path, data_dir_source="flag", config_file=tmp_path / "c.toml")
    with pytest.raises(WwError, match="unknown tasks"):
        rc.run_candidate(settings, tmp_path, "ok", tasks=["lcb"])
    with pytest.raises(WwError, match="bad candidate name"):
        rc.run_candidate(settings, tmp_path, "Bad_Name")
