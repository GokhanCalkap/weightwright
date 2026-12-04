"""M6 Llama final: the prereg matches the code, the held-out items are the untouched halves, the criteria and outcome
classes, the analysis and report on synthetic answers, and the resume logic of an interrupted run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from weightwright.errors import WwError
from weightwright.experiments import m6_llama as ml
from weightwright.experiments import m6_llama_final as f
from weightwright.provenance.hashing import sha256_ids
from weightwright.provenance.run import RunDir

ROOT = Path(__file__).resolve().parents[1]


def _cfg() -> dict:
    return yaml.safe_load((ROOT / "prereg" / "M6-llama-final.yaml").read_text(encoding="utf-8"))


def test_prereg_matches_code_and_item_hashes():
    cfg = _cfg()
    f.check_prereg(cfg)
    ids = f.selected_ids()
    assert set(cfg["item_ids_sha256"]) == set(f.TASKS) == set(ids)
    for t, v in ids.items():
        assert sha256_ids(v) == cfg["item_ids_sha256"][t]
    assert len(ids["gsm8k"]) == 659 and len(ids["ifeval"]) == 271
    assert f.seed_indices() == {"gsm8k": list(range(8)), "ifeval": list(range(16))}
    assert cfg["model_order"][0] == f.CAND and set(cfg["outcomes"]) == set(f.OUTCOMES)
    bad = {**cfg, "samples": {"gsm8k": 8, "ifeval": 8}}
    with pytest.raises(RuntimeError, match="samples"):
        f.check_prereg(bad)


def test_held_out_items_are_the_untouched_halves():
    from weightwright.bench import splits

    test = set(splits.load("gsm8k").parts["sealed"])
    half_a, half_b = set(ml.gsm8k_half_a()), set(f.gsm8k_half_b())
    assert not half_a & half_b and half_a | half_b == test
    ifeval = splits.load("ifeval")
    assert not set(f.selected_ids()["ifeval"]) & set(ifeval.ids("dev"))
    assert set(f.selected_ids()["ifeval"]) == set(ifeval.parts["sealed"])


def test_control_spec_scales():
    m = f._control_method()
    want = {
        "text:layers.5.self_attn.q_proj.weight": 0.0,
        "text:layers.11.mlp.gate_proj.weight": 0.0,
        "text:layers.12.mlp.down_proj.weight": 0.5,
        "text:layers.23.self_attn.o_proj.weight": 0.5,
        "text:layers.25.mlp.up_proj.weight": 0.0,
        "text:layers.25.self_attn.o_proj.weight": 0.5,
        "text:embed_tokens.weight": 0.5,
    }
    assert {k: m.coefficient(k, 28) for k in want} == want
    assert json.loads(json.dumps(m.params()))["rules"][1]["match"] == "mlp\\."


def _bm(means: dict[str, dict[str, float]], sd: float = 0.004, draws: int = 4000) -> dict:
    """Bootstrap-like draws around given means (independent noise per model)."""
    rng = np.random.default_rng(1)
    out: dict = {}
    for m, by in means.items():
        out[m] = {}
        for k, v in by.items():
            out[m][k] = v + sd * rng.standard_normal(draws)
            out[m][k + ":obs"] = np.array(v)
    return out


def _means(cand_g: float, cand_i: float) -> dict:
    return {
        f.BASE: {"gsm8k": 0.71, "ifeval": 0.69},
        f.FINE_TUNE: {"gsm8k": 0.79, "ifeval": 0.57},
        f.W03: {"gsm8k": 0.81, "ifeval": 0.66},
        f.W05: {"gsm8k": 0.83, "ifeval": 0.63},
        f.CONTROL: {"gsm8k": 0.80, "ifeval": 0.67},
        f.CAND: {"gsm8k": cand_g, "ifeval": cand_i},
    }


def test_criteria_and_outcome_classes():
    c = f.criteria(_bm(_means(0.81, 0.68)))
    assert c["P1"]["holds"] and c["P2"]["holds"] and c["P3"]["holds"] and c["outcome"] == "positive"
    assert c["P1"]["value"] == pytest.approx(0.05) and c["P1"]["ci95"][0] < 0.05 < c["P1"]["ci95"][1]
    # P1 fails: not above WiSE-FT 0.5 on IFEval.
    assert f.criteria(_bm(_means(0.81, 0.63)))["outcome"] == "negative"
    # First half of P3 fails: not above the base on GSM8K strict.
    c = f.criteria(_bm(_means(0.71, 0.68)))
    assert not c["P3"]["vs_base"]["holds"] and c["outcome"] == "negative"
    # P2 fails only (above WiSE-FT 0.5 but more than 3 points below the base): mixed.
    c = f.criteria(_bm(_means(0.81, 0.645)))
    assert c["P1"]["holds"] and not c["P2"]["holds"] and c["P3"]["holds"] and c["outcome"] == "mixed"
    # Second half of P3 fails only (clearly more than 2 points below WiSE-FT 0.3): mixed.
    c = f.criteria(_bm(_means(0.77, 0.68)))
    assert c["P3"]["vs_base"]["holds"] and not c["P3"]["vs_wise_ft_0.3"]["holds"] and c["outcome"] == "mixed"
    # A difference whose interval includes zero does not hold for P1.
    c = f.criteria(_bm(_means(0.81, 0.632), sd=0.01))
    assert c["P1"]["value"] > 0 and not c["P1"]["holds"]


def _synthetic(n_g: int = 40, n_i: int = 30):
    rng = np.random.default_rng(5)
    items = {
        "gsm8k": [{"id": f"g{i}", "answer": str(i + 2)} for i in range(n_g)],
        "ifeval": [{"id": f"i{i}"} for i in range(n_i)],
    }
    kinds = ["punctuation:no_comma", "detectable_format:json_format", "length_constraints:number_words"]
    p_g = {f.CAND: 0.82, f.BASE: 0.6, f.W05: 0.84, f.W03: 0.8, f.CONTROL: 0.8, f.FINE_TUNE: 0.8}
    p_i = {f.CAND: 0.75, f.BASE: 0.75, f.W05: 0.5, f.W03: 0.7, f.CONTROL: 0.7, f.FINE_TUNE: 0.3}
    graded: dict = {}
    raw: dict = {}
    for m in f.MODEL_ORDER:
        g_rows, r_rows, i_rows = [], [], []
        for it in items["gsm8k"]:
            for s in range(f.SAMPLES["gsm8k"]):
                ok = bool(rng.random() < p_g[m])
                boxed = bool(rng.random() < 0.9)
                ans = it["answer"] if ok else "1"
                text = f"so \\boxed{{{ans}}}" if boxed else f"the answer is {ans}"
                g_rows.append(
                    {
                        "id": it["id"],
                        "slot": s,
                        "correct": ok and boxed,
                        "pred": ans if boxed else None,
                        "cut": False,
                        "loop_fired_at_tokens": None,
                        "n_tokens": 150,
                    }
                )
                r_rows.append({"id": it["id"], "sample": s, "text": text})
        for j, it in enumerate(items["ifeval"]):
            ids = [kinds[j % 3], kinds[(j + 1) % 3]] if j % 2 else [kinds[j % 3]]
            for s in range(f.SAMPLES["ifeval"]):
                inst = [bool(rng.random() < p_i[m] ** 0.5) for _ in ids]
                i_rows.append(
                    {
                        "id": it["id"],
                        "slot": s,
                        "correct": all(inst),
                        "inst_strict": inst,
                        "instruction_ids": ids,
                        "cut": s == 0 and j == 0,
                        "loop_fired_at_tokens": 900 if s == 1 and j == 0 else None,
                        "n_tokens": 300,
                    }
                )
        graded[m] = {"gsm8k": g_rows, "ifeval": i_rows}
        raw[m] = r_rows
    return graded, raw, items


def test_analyze_and_report():
    graded, raw, items = _synthetic()
    r = f.analyze(graded, raw, items)
    assert r["outcome"] in f.OUTCOMES and list(r["accuracy"]) == f.MODEL_ORDER
    acc = r["accuracy"][f.CAND]
    assert acc[f.LENIENT] >= acc["gsm8k"]  # the lenient grader also takes unboxed answers
    d = r["candidate_minus"][f.W05]["ifeval"]
    assert d == {k: r["criteria"]["P1"][k] for k in d}  # the criterion is the reported difference
    assert d["value"] == pytest.approx(acc["ifeval"] - r["accuracy"][f.W05]["ifeval"])
    assert set(r["shares"]) == {f.CAND, f.W03, f.W05}
    s = r["shares"][f.CAND]
    assert s["sum"] == pytest.approx(s["gain_kept"] + s["loss_recovered"])
    diag = r["diagnostics"][f.BASE]
    assert 0.8 < diag["gsm8k"]["boxed_share"] < 1 and diag["gsm8k"]["accuracy_when_boxed"] < 0.8
    assert diag["ifeval"]["cut_share"] == pytest.approx(1 / (30 * 16))
    table = r["ifeval_by_instruction"]
    assert set(table) == {
        "punctuation:no_comma",
        "detectable_format:json_format",
        "length_constraints:number_words",
    }
    assert sum(row["n"] for row in table.values()) == 45  # 15 prompts with one instruction, 15 with two
    aim = r["owner_aim"]
    assert aim["both_reached"] == (
        aim["gsm8k"] >= aim["gsm8k_reference_wise_ft_0.5"] and aim["ifeval"] >= aim["ifeval_reference_base"]
    )
    r.update(outcome_meaning="meaning", evaluation_seconds={"a__gsm8k": 100.0}, attempts=2)
    r["telemetry"] = {"all": {"temp_c_max": 88, "temp_c_mean": 80.0, "samples": 9}}
    text = "\n".join(f.report_lines(r))
    assert text.startswith(f"**Outcome: {r['outcome']}**") and "P1, damage repaired" in text
    assert "Operator's aim" in text and "punctuation:no_comma" in text and "attempts: 2" in text
    json.dumps(r)  # results serialize
    with pytest.raises(WwError, match="samples per item"):
        short = {m: {t: rows[:-1] for t, rows in by.items()} for m, by in graded.items()}
        f.analyze(short, raw, items)
    with pytest.raises(WwError, match="expected"):
        f.analyze({m: graded[m] for m in reversed(f.MODEL_ORDER)}, raw, items)


class _Sampler:
    def mark(self, label: str) -> None:
        self.label = label

    def summary(self, label: str | None = None) -> dict:
        return {"samples": 0}


def test_evaluate_model_resumes(tmp_path, monkeypatch):
    from weightwright import sysinfo
    from weightwright.bench import tasks as suite

    calls: list[tuple[str, float]] = []
    fail_on: set[str] = {"m__ifeval"}

    def fake_evaluate_task(run, name, task, mode, tok, path, items, seeds, settings, eng):
        calls.append((name, eng["gpu_memory_utilization"]))
        job = run.path / f"prompts/{name}.job.json"
        if not job.exists():
            run.write_json(f"prompts/{name}.job.json", {"engine": dict(eng), "items": len(items)})
        rel = f"outputs/{name}_graded.jsonl"
        assert not (run.path / rel).exists()
        run.append_jsonl(rel, {"id": items[0]["id"], "correct": True})
        if name in fail_on:
            raise WwError("worker died")
        for it in items[1:]:
            run.append_jsonl(rel, {"id": it["id"], "correct": False})
        run.log("grading_finished", name=name, task=task.name)
        return [], {}

    shares = iter([0.8, 0.7, 0.6, 0.5])
    monkeypatch.setattr(ml, "_tokenizer", lambda path: object())
    monkeypatch.setattr(
        ml, "_engine", lambda: {"gpu_memory_utilization": next(shares), "_gpu_used_by_others_mib": 1300}
    )
    monkeypatch.setattr(suite, "evaluate_task", fake_evaluate_task)
    monkeypatch.setattr(sysinfo, "memory_snapshot", lambda: {})
    run = RunDir.create(tmp_path, kind=f.KIND, phase="dev")
    items = {t: [{"id": f"{t}{i}"} for i in range(3)] for t in f.TASKS}
    args = (run, None, _Sampler(), "m", "path", items, f.seed_indices())
    with pytest.raises(WwError, match="worker died"), f._keep_open(run):
        f.evaluate_model(*args)
    assert not run.finalized and calls == [("m__gsm8k", 0.8), ("m__ifeval", 0.7)]
    events = [e["event"] for e in run.events.entries()]
    assert events.count("run_interrupted") == 1 and f._finished(run) == {"m__gsm8k"}

    fail_on.clear()
    out = f.evaluate_model(*args)
    # GSM8K is read back, IFEval runs again with the memory share of its first job file.
    assert calls[2:] == [("m__ifeval", 0.7)]
    assert [len(out[t]) for t in f.TASKS] == [3, 3] and out["ifeval"][0]["correct"] is True
    events = [e["event"] for e in run.events.entries()]
    assert events.count("evaluation_reused") == 1 and events.count("partial_grading_removed") == 1
    started = [e["data"] for e in run.events.entries() if e["event"] == "evaluation_started"]
    assert [s["resumed"] for s in started] == [False, False, True]
    assert f.evaluate_model(*args) == out and len(calls) == 3  # a third pass reuses both


def _fake_final(root: Path, tag: str, kind: str = f.KIND, sha: str = "abc", done: bool = False, failed=False):
    p = root / f"20261110T12000{tag}Z-{kind}-{tag * 6}"
    p.mkdir(parents=True)
    (p / "manifest.json").write_text(json.dumps({"kind": kind}), encoding="utf-8")
    (p / "prereg.json").write_text(json.dumps({"sha256": sha}), encoding="utf-8")
    (p / "events.log").write_text("", encoding="utf-8")
    if done:
        res = {"status": "failed"} if failed else {"outcome": "mixed"}
        (p / "results.json").write_text(json.dumps(res), encoding="utf-8")
        (p / "checksums.sha256").write_text("", encoding="utf-8")
    return p


def test_openings_are_logged_once(tmp_path):
    run = RunDir.create(tmp_path, kind=f.KIND, phase="dev")
    items = {t: [{"id": i} for i in ids] for t, ids in f.selected_ids().items()}
    f._log_openings(run, items)
    f._log_openings(run, items)  # a continued run
    opened = [e["data"] for e in run.events.entries() if e["event"] == "sealed_split_opened"]
    assert (
        len(opened) == 2 and "half B" in opened[0]["reason"] and "IFEval sealed half" in opened[1]["reason"]
    )
    with pytest.raises(WwError, match="not part of the sealed split"):
        f._log_openings(RunDir.create(tmp_path, kind=f.KIND, phase="dev"), {**items, "gsm8k": [{"id": "x"}]})


def test_find_open_run(tmp_path):
    from weightwright.config.settings import Settings

    settings = Settings(data_dir=tmp_path, data_dir_source="flag", config_file=tmp_path / "c.toml")
    runs = Path(settings.runs_dir)
    assert f.find_open_run(settings, "abc") is None
    _fake_final(runs, "1", kind=f.SMOKE_KIND)  # a smoke run is not the final
    _fake_final(runs, "2", done=True, failed=True)  # a closed failed attempt does not block
    assert f.find_open_run(settings, "abc") is None
    p = _fake_final(runs, "3")
    assert f.find_open_run(settings, "abc").path == p
    with pytest.raises(WwError, match="another prereg version"):
        f.find_open_run(settings, "other")
    _fake_final(runs, "4")
    with pytest.raises(WwError, match="more than one"):
        f.find_open_run(settings, "abc")
    _fake_final(runs, "5", done=True)
    with pytest.raises(WwError, match="already been run"):
        f.find_open_run(settings, "abc")
