from __future__ import annotations

import json

import pytest

from weightwright.errors import IntegrityError, WwError
from weightwright.provenance.proof import add_run, verify_proof
from weightwright.provenance.run import RunDir

SECTIONS = {
    "model": {"id": "m"},
    "datasets": [{"name": "d"}],
    "seeds": [{"rule": "x"}],
    "sampling": {"t": 1},
    "budgets": {"g": 1},
    "teachers": [{"type": "none"}],
    "authorizations": [{"type": "none_needed"}],
    "quantization": {"format": "bf16"},
}


def _phase_a_run(root, failed=False):
    run = RunDir.create(root, kind="exp", phase="A", **SECTIONS)
    run.write_text("prereg.yaml", "id: X\n")
    run.write_json("prereg.json", {"name": "X", "path": "prereg/X.yaml", "sha256": "0" * 64, "commit": "c"})
    run.write_json("results.json", {"status": "failed"} if failed else {"a2_passed": False})
    run.write_text("report.md", "# r\n")
    run.append_jsonl("outputs/big.jsonl", {"text": "large raw file stays in the data dir"})
    run.finalize()
    return run


def test_add_and_verify(tmp_path):
    runs, proof = tmp_path / "runs", tmp_path / "proof"
    r1, r2 = _phase_a_run(runs), _phase_a_run(runs, failed=True)
    e1 = add_run(r1.path, proof)
    e2 = add_run(r2.path, proof)
    assert e1["status"] == "finished" and e2["status"] == "failed"
    assert e1["outcome"] == "fail" and e2["outcome"].startswith("no result")
    assert "outputs/big.jsonl" in e1["files_in_data_dir"]
    assert not (proof / r1.run_id / "outputs").exists()
    assert e1["prereg"]["name"] == "X"
    index = json.loads((proof / "index.json").read_text(encoding="utf-8"))
    assert set(index["runs"]) == {r1.run_id, r2.run_id}
    rep = verify_proof(proof)
    assert rep.ok and rep.runs_checked == 2
    add_run(r1.path, proof)  # idempotent
    assert verify_proof(proof).ok


def test_verify_catches_tampering(tmp_path):
    proof = tmp_path / "proof"
    r = _phase_a_run(tmp_path / "runs")
    add_run(r.path, proof)
    (proof / r.run_id / "report.md").write_text("# edited\n", encoding="utf-8")
    (proof / r.run_id / "extra.txt").write_text("x", encoding="utf-8")
    (proof / "stray").mkdir()
    rep = verify_proof(proof)
    assert not rep.ok
    text = "\n".join(rep.problems)
    assert "report.md does not match" in text and "extra file extra.txt" in text and "stray" in text


def test_add_refuses_bad_runs(tmp_path):
    proof = tmp_path / "proof"
    dev = RunDir.create(tmp_path / "runs", kind="dev")
    dev.finalize()
    with pytest.raises(WwError, match="not a Phase A run"):
        add_run(dev.path, proof)
    r = _phase_a_run(tmp_path / "runs")
    (r.path / "report.md").write_text("changed", encoding="utf-8")
    with pytest.raises(IntegrityError):
        add_run(r.path, proof)
