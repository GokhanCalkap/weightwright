from __future__ import annotations

import json

import pytest

from weightwright.errors import IntegrityError, WwError
from weightwright.provenance.dummy import make_dummy_run
from weightwright.provenance.hashing import sha256_file
from weightwright.provenance.run import CHECKSUMS, RunDir, verify_run


@pytest.fixture
def finalized(settings):
    run, fingerprint = make_dummy_run(settings.runs_dir)
    return run, fingerprint


def test_dummy_run_verifies(finalized):
    run, fingerprint = finalized
    report = verify_run(run.path)
    assert report.ok, report.problems
    assert report.fingerprint == fingerprint == sha256_file(run.path / CHECKSUMS)
    assert report.files_checked >= 6


def test_manifest_records_environment(finalized):
    run, _ = finalized
    m = run.manifest
    assert m["run_id"] == run.run_id
    assert m["phase"] == "dev"
    assert m["environment"]["python"]["version"]
    assert "packages" in m["environment"]
    assert m["calibration"]["status"] in ("uncalibrated", "partial", "calibrated")
    assert len(m["calibration"]["sha256"]) == 64


def test_events_cover_every_written_file(finalized):
    run, _ = finalized
    events = run.events.entries()
    assert events[0]["event"] == "run_created"
    assert events[-1]["event"] == "run_finalized"
    written = {e["data"]["path"] for e in events if e["event"] in ("file_written", "file_overwritten")}
    assert {"manifest.json", "results.json", "report.md"} <= written


def test_tampered_file_is_detected(finalized):
    run, _ = finalized
    results = run.path / "results.json"
    data = json.loads(results.read_text(encoding="utf-8"))
    data["metrics"]["accuracy"]["mean"] = 1.0
    results.write_text(json.dumps(data), encoding="utf-8")
    report = verify_run(run.path)
    assert not report.ok
    assert any("modified file: results.json" in p for p in report.problems)


def test_appended_output_is_detected(finalized):
    run, _ = finalized
    with open(run.path / "outputs" / "answers.jsonl", "a", encoding="utf-8") as f:
        f.write('{"item": "fake"}\n')
    assert any("outputs/answers.jsonl" in p for p in verify_run(run.path).problems)


def test_extra_and_missing_files_are_detected(finalized):
    run, _ = finalized
    (run.path / "outputs" / "smuggled.jsonl").write_text("{}\n", encoding="utf-8")
    (run.path / "report.md").unlink()
    problems = verify_run(run.path).problems
    assert any("extra file" in p and "smuggled" in p for p in problems)
    assert any("missing file: report.md" in p for p in problems)


def test_edited_event_log_is_detected(finalized):
    run, _ = finalized
    log = run.path / "events.log"
    lines = log.read_text(encoding="utf-8").splitlines()
    e = json.loads(lines[1])
    e["data"]["sha256"] = "0" * 64
    lines[1] = json.dumps(e, sort_keys=True)
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    problems = verify_run(run.path).problems
    assert any("events.log" in p for p in problems)


def test_missing_checksums_fails(settings):
    run = RunDir.create(settings.runs_dir, kind="open")
    report = verify_run(run.path)
    assert not report.ok
    assert "missing" in report.problems[0]


def test_finalized_run_is_read_only(finalized):
    run, _ = finalized
    with pytest.raises(IntegrityError):
        run.write_text("late.txt", "x")
    with pytest.raises(IntegrityError):
        run.log("late_event")
    with pytest.raises(IntegrityError):
        run.finalize()


def test_paths_must_stay_inside_run(settings):
    run = RunDir.create(settings.runs_dir, kind="paths")
    for bad in ("../escape.txt", "/abs.txt", "events.log", "checksums.sha256"):
        with pytest.raises(WwError):
            run.write_text(bad, "x")


def test_phase_a_requires_full_manifest(settings):
    run = RunDir.create(settings.runs_dir, kind="phase-a", phase="A")
    with pytest.raises(WwError, match="missing manifest sections"):
        run.finalize()
    run.update_manifest(
        model={"repo_id": "x", "revision": "y"},
        datasets=[{"name": "d"}],
        seeds=[0],
        sampling={"temperature": 0.6},
        budgets={"generations": 1},
        teachers=[{"id": "dataset-reference"}],
        authorizations=[{"none_needed": True}],
        quantization={"format": "bf16"},
    )
    run.finalize()
    assert verify_run(run.path).ok


def test_delete_external_logs_hash_first(settings, tmp_path):
    run = RunDir.create(settings.runs_dir, kind="ladder")
    model = tmp_path / "model-q8.gguf"
    model.write_bytes(b"fake weights")
    digest = sha256_file(model)
    assert (
        run.delete_external(model, source="built from bf16 with llama.cpp", reason="ladder step done")
        == digest
    )
    assert not model.exists()
    ev = run.events.entries()[-1]
    assert ev["event"] == "file_deleted"
    assert ev["data"]["sha256"] == digest
    assert ev["data"]["source"]


def test_invalid_kind_rejected(settings):
    with pytest.raises(WwError):
        RunDir.create(settings.runs_dir, kind="Bad Kind")


def test_failure_guard_records_and_finalizes(settings):
    run = RunDir.create(settings.runs_dir, kind="fails", phase="A")
    with pytest.raises(ZeroDivisionError), run.failure_guard():
        run.write_text("partial.txt", "started\n")
        _ = 1 / 0
    assert run.finalized
    assert run.read_json("results.json")["status"] == "failed"
    ev = [e["event"] for e in run.events.entries()]
    assert "run_failed" in ev and ev[-1] == "run_finalized"
    assert verify_run(run.path).ok
