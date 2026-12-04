from __future__ import annotations

import json

import pytest

from weightwright import doctor, sysinfo
from weightwright.cli import PLANNED, main


def test_parse_wsl_version_localized():
    assert sysinfo.parse_wsl_version("WSL sürümü: 2.6.3.0\nÇekirdek sürümü: 6.6.87.2-1") == (2, 6, 3, 0)
    assert sysinfo.parse_wsl_version("WSL version: 2.7.1.0") == (2, 7, 1, 0)
    assert sysinfo.parse_wsl_version("nothing") is None


def test_decode_utf16_output():
    raw = "WSL sürümü: 2.6.3.0\r\n".encode("utf-16-le")
    assert "2.6.3.0" in sysinfo.decode_output(raw)
    assert sysinfo.decode_output(b"plain") == "plain"


def test_version_at_least():
    assert sysinfo.version_at_least("2.7.0.0", "2.7.0")
    assert sysinfo.version_at_least("2.10.1", "2.7.0")
    assert not sysinfo.version_at_least("2.6.3.0", "2.7.0")
    assert not sysinfo.version_at_least(None, "2.7.0")


def test_check_wsl_old_version_warns(monkeypatch):
    monkeypatch.setattr(sysinfo, "is_windows", lambda: True)
    c = doctor.check_wsl(probe=lambda: {"version": "2.6.3.0", "raw": ""})
    assert c.status == "warn" and "wsl --update" in c.fix
    assert doctor.check_wsl(probe=lambda: {"version": "2.7.0.0", "raw": ""}).status == "ok"


def test_check_gpu():
    assert doctor.check_gpu(require=True, probe=lambda: None).status == "fail"
    assert doctor.check_gpu(require=False, probe=lambda: None).status == "warn"
    gpu = {
        "name": "Test GPU",
        "driver_version": "1",
        "memory.total": "12227",
        "clocks.max.memory": "14001",
        "temperature.gpu": "40",
    }
    assert doctor.check_gpu(require=True, probe=lambda: [gpu]).status == "ok"


def test_engines_optional_until_gpu_mode():
    versions = dict.fromkeys(doctor.GPU_ENGINES)
    assert {c.status for c in doctor.check_engines(False, versions)} == {"skip"}
    assert {c.status for c in doctor.check_engines(True, versions)} == {"fail"}


def test_summary_picks_first_fix():
    checks = [
        doctor.Check("a", "ok", ""),
        doctor.Check("b", "warn", "w", "fix b"),
        doctor.Check("c", "fail", "f", "fix c"),
    ]
    s = doctor.summarize(checks)
    assert not s["ok"] and s["first_fix"]["name"] == "c"


def _run(argv, capsys):
    code = main([*argv, "--json"])
    out = capsys.readouterr().out
    return code, json.loads(out)


def test_cli_doctor_runs(settings, capsys):
    code, out = _run(["doctor"], capsys)
    assert out["command"] == "doctor"
    assert code == (0 if out["ok"] else 1)
    names = {c["name"] for c in out["data"]["checks"]}
    assert {"python", "data_dir", "disk", "registry", "gpu"} <= names


def test_cli_dummy_run_then_verify(settings, capsys):
    code, out = _run(["dev", "dummy-run"], capsys)
    assert code == 0
    run_id = out["data"]["run_id"]
    assert out["next"] == f"ww verify {run_id}"
    code, out = _run(["verify", run_id], capsys)
    assert code == 0 and out["ok"]
    code, out = _run(["verify", "--all"], capsys)
    assert code == 0 and len(out["data"]["runs"]) == 1


def test_cli_verify_fails_on_tamper(settings, capsys):
    _, out = _run(["dev", "dummy-run"], capsys)
    path = settings.runs_dir / out["data"]["run_id"] / "report.md"
    path.write_text("# edited by hand\n", encoding="utf-8")
    code, out = _run(["verify", "--all"], capsys)
    assert code == 1 and not out["ok"]
    assert any("modified file: report.md" in p for p in out["data"]["runs"][0]["problems"])


def test_cli_errors_explain_fix(settings, capsys):
    code, out = _run(["verify", "no-such-run"], capsys)
    assert code == 1 and out["data"]["fix"]


def test_cli_registry_and_data_list(settings, capsys):
    code, out = _run(["registry"], capsys)
    assert code == 0 and out["data"]["problems"] == []
    code, out = _run(["data", "list"], capsys)
    assert code == 0 and out["next"] == "ww data fetch all"


@pytest.mark.parametrize("name", sorted(PLANNED))
def test_planned_commands_name_their_milestone(settings, capsys, name):
    code, out = _run([name], capsys)
    assert code == 2
    assert out["data"]["planned_milestone"] == PLANNED[name][0]


def test_human_output_has_json_and_next(settings, capsys):
    main(["version"])
    out = capsys.readouterr().out
    assert "```json" in out and "Next:" in out
