from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from weightwright.config.settings import data_dir_warnings, load_settings, write_config_value
from weightwright.config.tables import load_calibration, price_table_is_stale
from weightwright.errors import LicenceError, WwError
from weightwright.models.registry import (
    check_teacher,
    get_model,
    load_registry,
    validate_authorization,
    validate_registry,
)


def test_data_dir_resolution_order(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    monkeypatch.setenv("WEIGHTWRIGHT_CONFIG", str(cfg))
    monkeypatch.delenv("WEIGHTWRIGHT_DATA_DIR", raising=False)
    assert load_settings().data_dir_source == "default"

    write_config_value("data_dir", str(tmp_path / "from-config"), cfg)
    s = load_settings()
    assert (s.data_dir_source, s.data_dir.name) == ("config", "from-config")

    monkeypatch.setenv("WEIGHTWRIGHT_DATA_DIR", str(tmp_path / "from-env"))
    s = load_settings()
    assert (s.data_dir_source, s.data_dir.name) == ("env", "from-env")

    s = load_settings(tmp_path / "from-flag")
    assert (s.data_dir_source, s.data_dir.name) == ("flag", "from-flag")


def test_data_dir_warnings(tmp_path):
    assert data_dir_warnings(tmp_path / "data", repo=tmp_path / "repo", wsl=False) == []
    assert data_dir_warnings(tmp_path / "OneDrive" / "data", wsl=False)
    assert data_dir_warnings(tmp_path / "repo" / "data", repo=tmp_path / "repo", wsl=False)
    assert any("/mnt/" in w for w in data_dir_warnings(Path("/mnt/c/data"), wsl=True))


def test_registry_is_valid_and_pinned():
    reg = load_registry()
    assert validate_registry(reg) == []
    m = get_model("qwen3.5-0.8b")
    assert m.revision == "2fc06364715b967f1860aea9cf38778875588b17"
    assert get_model("qwen3.5-2b").revision == "15852e8c16360a2fea060d615a32b45270f8a8fc"
    assert "student" in m.roles and m.licence == "apache-2.0"
    with pytest.raises(WwError):
        get_model("no-such-model")


def test_m6_material_registered():
    # docs/PLAN.md §5.2: the student and its fine-tunes are pinned, with every weight file hashed.
    student = get_model("qwen3.5-4b")
    assert "student" in student.roles and student.revision.startswith("851bf6e8")
    for mid in ("qwen3.5-4b-base", "aztec-coder-4b", "smirki-terminal-v1", "qwopus3.5-4b-coder", "tmax-4b"):
        e = get_model(mid)
        assert e.roles == ("reference",) and e.pinned
        assert any(name.endswith(".safetensors") for name in e.files)
    # Trained on Claude outputs: not cleared until the operator decides (D21).
    assert get_model("qwopus3.5-4b-coder").output_use == "unknown"


def test_open_teacher_allowed():
    assert check_teacher("qwen3.5-4b").output_use == "allowed"


def test_claude_teacher_gated_without_authorization():
    with pytest.raises(LicenceError, match="gated"):
        check_teacher("claude-opus-5-5")
    with pytest.raises(LicenceError):
        check_teacher(
            "claude-opus-5-5",
            {"confirmed_by_user": False, "statement": "x", "date": "d", "provider": "anthropic"},
        )
    with pytest.raises(LicenceError, match="provider"):
        check_teacher(
            "claude-opus-5-5",
            {"confirmed_by_user": True, "statement": "s", "date": "2026-11-05", "provider": "openai"},
        )


def test_claude_teacher_allowed_with_recorded_authorization():
    auth = {
        "confirmed_by_user": True,
        "provider": "anthropic",
        "date": "2026-11-05",
        "statement": "I hold Anthropic's prior written authorization to use Claude outputs to develop another model.",
    }
    assert validate_authorization(auth) == []
    assert check_teacher("claude-opus-5-5", auth).provider == "anthropic"


def test_unknown_and_forbidden_flags_refused(monkeypatch):
    import weightwright.models.registry as r

    reg = load_registry()
    bad = {
        "x-unknown": r.ModelEntry("x-unknown", "huggingface", "?", "unknown", ("teacher",), "a/b", "0" * 40),
        "x-forbidden": r.ModelEntry(
            "x-forbidden", "huggingface", "?", "forbidden", ("teacher",), "a/b", "0" * 40
        ),
    }
    monkeypatch.setattr(r, "load_registry", lambda: {**reg, **bad})
    for mid in bad:
        with pytest.raises(LicenceError):
            check_teacher(mid)


def test_student_only_model_cannot_teach(monkeypatch):
    import weightwright.models.registry as r

    entry = r.ModelEntry("s", "huggingface", "apache-2.0", "allowed", ("student",), "a/b", "0" * 40)
    monkeypatch.setattr(r, "load_registry", lambda: {"s": entry})
    with pytest.raises(LicenceError, match="teacher role"):
        check_teacher("s")


def test_validate_registry_catches_problems():
    from weightwright.models.registry import ModelEntry

    bad = {
        "a": ModelEntry("a", "huggingface", "mit", "maybe", ("teacher",), "x/y", "main"),
        "b": ModelEntry("b", "anthropic", "terms", "gated", ("student",)),
        "c": ModelEntry(
            "c", "huggingface", "mit", "allowed", ("student",), "x/y", "0" * 40, files={"f": {"sha256": "z"}}
        ),
        "d": ModelEntry("d", "huggingface", "mit", "allowed", ("judge",), "x/y", "0" * 40),
    }
    problems = validate_registry(bad)
    assert any("output_use" in p for p in problems)
    assert any("pinned" in p for p in problems)
    assert any("reference must be" in p for p in problems)
    assert any("sha256" in p for p in problems)
    assert any("role 'judge'" in p for p in problems)


def test_price_table_staleness():
    assert not price_table_is_stale("anthropic", today=dt.date(2026, 10, 7))
    assert price_table_is_stale("anthropic", today=dt.date(2027, 6, 1))


def test_calibration_constants_link_to_runs():
    cal = load_calibration()
    assert cal["status"] in ("uncalibrated", "partial", "calibrated")
    assert cal["constants"]["min_analysis_precision"]["value"] == "bf16"
    for name, c in cal["constants"].items():
        if c["status"] in ("measured", "rule-met-not-enabled"):
            assert c["measured_by"], name
            for ref in c["measured_by"]:
                assert len(ref["fingerprint"]) == 64 and ref["run_id"], name
