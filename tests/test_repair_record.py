"""Closing an editor round: the transcript and the workspace become a finalized, verifiable record run."""

from __future__ import annotations

import json

import pytest

from weightwright.config.settings import Settings
from weightwright.errors import WwError
from weightwright.provenance.run import verify_run
from weightwright.repair import candidate as rc
from weightwright.repair import record


def _fake_run(root, name, kind, ws_id, failed=False, finalized=True):
    p = root / f"20261110T000000Z-{kind}-{name}"
    p.mkdir(parents=True)
    (p / "manifest.json").write_text(
        json.dumps({"kind": kind, "model": {"workspace": {"id": ws_id}}}), encoding="utf-8"
    )
    (p / "results.json").write_text(
        json.dumps({"status": "failed"} if failed else {"x": 1}), encoding="utf-8"
    )
    if finalized:
        (p / "checksums.sha256").write_text("", encoding="utf-8")
    return p.name


def test_close_round_stores_everything_once(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", data_dir_source="flag", config_file=tmp_path / "c.toml")
    ws = tmp_path / "round-1"
    (ws / "candidates" / "a").mkdir(parents=True)
    (ws / "candidates" / "a" / "spec.json").write_text("{}", encoding="utf-8")
    (ws / "NOTES.md").write_text("# notes\n", encoding="utf-8")
    (ws / "EDITOR.txt").write_text("editor-model-1\n", encoding="utf-8")
    (ws / rc.WORKSPACE_FILE).write_text(
        json.dumps({"id": "round-1", "budget": 2, "history": [{"reason": "created"}]}), encoding="utf-8"
    )
    transcript = tmp_path / "session.jsonl"
    transcript.write_text('{"type": "user"}\n', encoding="utf-8")
    side = tmp_path / "session"
    (side / "sub").mkdir(parents=True)
    (side / "sub" / "agent.jsonl").write_text("{}\n", encoding="utf-8")
    runs = settings.runs_dir
    cand = _fake_run(runs, "aaaaaa", "m6-llama-candidate", "round-1")
    bad = _fake_run(runs, "bbbbbb", "m6-llama-genprobe", "round-1", failed=True)
    _fake_run(runs, "cccccc", "m6-llama-candidate", "other-round")
    _fake_run(runs, "dddddd", "m6-llama-side-effects", "round-1", finalized=False)
    final = _fake_run(runs, "eeeeee", "m6-llama-final", None)

    with pytest.raises(WwError, match="not finalized"):
        record.close_round(settings, ws, transcript, related_runs=["20261110T000000Z-nope-ffffff"])
    with pytest.raises(WwError, match="no transcript"):
        record.close_round(settings, ws, tmp_path / "missing.jsonl")
    run, res = record.close_round(
        settings, ws, transcript, session_dir=side, related_runs=[final], note="closed by the operator"
    )
    assert verify_run(run.path).ok and run.manifest["kind"] == record.KIND
    assert (run.path / "editor_transcript.jsonl").read_bytes() == transcript.read_bytes()
    assert (run.path / "workspace" / "candidates" / "a" / "spec.json").is_file()
    assert (run.path / "workspace" / rc.WORKSPACE_FILE).is_file()
    assert (run.path / "editor_session" / "sub" / "agent.jsonl").is_file()
    assert res["files"] == {"workspace": 4, "editor_session": 1, "editor_memory": 0}
    assert res["editor"] == "editor-model-1"
    assert [(r["run_id"], r["failed"]) for r in res["runs"]] == [(cand, False), (bad, True)]
    assert res["related_runs"] == [{"run_id": final, "kind": "m6-llama-final"}]
    report = (run.path / "report.md").read_text(encoding="utf-8")
    assert cand in report and "closed by the operator" in report and "related" in report
    meta = rc.read_workspace(ws)
    assert meta["history"][-1]["closed_by"] == run.run_id and meta["budget"] == 2
    with pytest.raises(WwError, match="already closed"):
        record.close_round(settings, ws, transcript)
