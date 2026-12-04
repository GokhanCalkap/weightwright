"""A1 for the M5 campaign loop: settings, round data, candidates, halving, commit, guard, stopping rule, blind
proposals, screening and the analysis runner. Generation is faked; the model is the tiny synthetic Qwen3.5."""

from __future__ import annotations

import hashlib
import json
import math
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from safetensors.torch import save_file  # noqa: E402

from tests.tiny import tiny_model  # noqa: E402
from weightwright.campaign import diagnose  # noqa: E402
from weightwright.campaign.candidates import program_header  # noqa: E402
from weightwright.campaign.config import CampaignConfig  # noqa: E402
from weightwright.campaign.data import CampaignData, drift_ids, reference_text, round_slices  # noqa: E402
from weightwright.campaign.proposers import blind_patch, editable_matrices, editable_matrix_sizes  # noqa: E402
from weightwright.campaign.session import BudgetExceeded, Session, TokenMeter  # noqa: E402
from weightwright.campaign.state import Campaign, gpu_lock, initial_state  # noqa: E402
from weightwright.campaign.steps import (  # noqa: E402
    end_campaign,
    new_candidate,
    read_graded,
    start_round,
    status,
    validate_round,
)
from weightwright.campaign.versions import LiveVersion, export_version, realize, tensors_at  # noqa: E402
from weightwright.data.splits import SplitSet  # noqa: E402
from weightwright.edits.patch import Intent, ModelWeights, Patch  # noqa: E402
from weightwright.edits.stack import PatchStack  # noqa: E402
from weightwright.errors import WwError  # noqa: E402
from weightwright.lab.scoring import TFText  # noqa: E402
from weightwright.provenance.run import RunDir, verify_run  # noqa: E402

DOWN0 = "model.language_model.layers.0.mlp.down_proj.weight"
CFG = CampaignConfig(
    max_rounds=3,
    plateau_rounds=2,
    discovery_n=4,
    validation_n=40,
    seed_indices=(0, 1),
    halving=((3, 10), (2, 40)),
    max_screened=4,
    guard_n=4,
    drift_n=2,
    prefill_budget=10_000,
)


# ---- fixtures -------------------------------------------------------------------------------------------------
def fake_data(n_dev: int = 200) -> CampaignData:
    gsm = {
        f"gsm8k/train/{i:05d}": {
            "id": f"gsm8k/train/{i:05d}",
            "question": f"q{i}",
            "solution": f"a <<1+1=2>>2 step {i}",
            "answer": str(i),
        }
        for i in range(n_dev + 10)
    }
    math = {
        f"math/train/x/{i:05d}": {
            "id": f"math/train/x/{i:05d}",
            "question": f"m{i}",
            "solution": f"so \\boxed{{{i}}}",
            "answer": str(i),
        }
        for i in range(10)
    }
    splits = {
        "gsm8k-train": SplitSet.create(
            list(gsm), {"calibration": 10}, seed="E2-mini-calibration", rest="dev"
        ),
        "math-train": SplitSet.create(list(math), {"guard": 8}, seed="E2-mini-guard", rest=None),
    }
    return CampaignData(splits, {"gsm8k-train": gsm, "math-train": math})


@pytest.fixture
def tiny(tmp_path):
    model = tiny_model(0, "float32")
    weights = ModelWeights(model)
    base = tmp_path / "base"
    base.mkdir()
    save_file({k: v.detach().cpu().contiguous() for k, v in weights.items()}, str(base / "model.safetensors"))
    (base / "config.json").write_text("{}", encoding="utf-8")
    return model, base


def make_campaign(settings, base, cfg: CampaignConfig = CFG, arm: str = "editor") -> Campaign:
    run = RunDir.create(settings.runs_dir, kind="campaign-test")
    PatchStack.create(run.path / "patches", "base0")
    run.record_file("patches/stack.json")
    run.write_json(
        "campaign.json",
        {
            "arm": arm,
            "label": "t",
            "seed": "s1",
            "phase": "dev",
            "prereg": {},
            "config": cfg.to_dict(),
            "base_dir": str(base),
            "base_id": "base0",
            "created": "now",
        },
    )
    run.write_json("state.json", initial_state())
    c = Campaign(run, settings)
    c._data = fake_data()
    return c


class FakeEval:
    """Deterministic answers: a sample is correct when its (item, seed) hash is below the version's quality, so the
    same seeds give common random numbers across versions."""

    def __init__(self, c: Campaign, quality: dict):
        self.c, self.q, self.calls = c, quality, []

    def run(self, name, version, candidate, items, seed_indices, pack):
        done = read_graded(self.c, name)
        if done is not None:
            return done
        p = self.q.get(candidate, self.q.get(("v", version), 0.5))
        rows = []
        for it in items:
            for slot, s in enumerate(seed_indices):
                h = int(hashlib.sha256(f"{it['id']}:{s}".encode()).hexdigest()[:8], 16) / 2**32
                rows.append(
                    {
                        "id": it["id"],
                        "slot": slot,
                        "seed_index": s,
                        "correct": h < p,
                        "cut": False,
                        "loop_end": False,
                        "n_tokens": 100,
                        "pred": "1",
                        "empty": False,
                        "n_boxed": 1,
                        "boxed_disagree": False,
                        "unparsed": False,
                        "not_plain_number": False,
                        "n_chars": 300,
                    }
                )
        raw = name.endswith("_discovery")
        for r in rows:
            self.c.run.append_jsonl(f"outputs/{name}_graded.jsonl", r)
            if raw:
                self.c.run.append_jsonl(
                    f"outputs/{name}.jsonl", {"id": r["id"], "sample": r["slot"], "text": "t"}
                )
        self.calls.append(name)
        return rows


def rank1(name: str, shape, scale: float = 0.05, seed: int = 0) -> Patch:
    g = torch.Generator().manual_seed(seed)
    u, v = torch.randn(shape[0], generator=g), torch.randn(shape[1], generator=g)
    return Patch(
        [Intent(name, "rank1", {"u": u / u.norm(), "v": v / v.norm(), "scale": torch.tensor(scale)})]
    )


def ok_screen(_diffs):
    return {"kl_step": {"mean": 0.001}, "kl_total": {"mean": 0.001}}


def add(c: Campaign, name: str, seed: int, screen=ok_screen):
    shape = tensors_at(c.stack, c.base_dir, 0, [DOWN0])[DOWN0].shape
    meta = {"name": name, "mode": "pure", "rationale": "test edit", "lifted": {}}
    return new_candidate(c, rank1(DOWN0, shape, seed=seed), meta, None, screen)


# ---- settings and data ----------------------------------------------------------------------------------------
def test_config_roundtrip_and_budget():
    d = CampaignConfig().to_dict()
    assert CampaignConfig.from_dict(json.loads(json.dumps(d))) == CampaignConfig()
    per = CampaignConfig().answers_per_round()
    assert per == {
        "discovery": 256,
        "validation": 4 * (4 * 128 + 2 * 384) + 512 * 4,
        "guard_after_commit": 400,
    }
    with pytest.raises(WwError):
        CampaignConfig.from_dict({**d, "halving": [[2, 128], [4, 512]]})
    with pytest.raises(WwError):
        CampaignConfig.from_dict({**d, "halving": [[4, 128], [2, 500]]})
    with pytest.raises(WwError):
        CampaignConfig.from_dict({**d, "nonsense": 1})


def test_round_slices_fixed_and_fresh():
    dev = [f"i{n}" for n in range(100)]
    cfg = CampaignConfig(discovery_n=10, validation_n=20, halving=((2, 10), (1, 20)), max_screened=2)
    r1, r2 = round_slices(dev, cfg, 1), round_slices(dev, cfg, 2)
    assert r1 == round_slices(list(reversed(dev)), cfg, 1)
    assert len(r1["discovery"]) == 10 and len(r1["validation"]) == 20
    all_ids = r1["discovery"] + r1["validation"] + r2["discovery"] + r2["validation"]
    assert len(set(all_ids)) == 60
    with pytest.raises(WwError, match="no fresh items"):
        round_slices(dev, cfg, 4)
    assert len(drift_ids(dev[:10], dev[10:20], CFG)) == 4


def test_reference_text():
    g = {"solution": "She sold 48/2 = <<48/2=24>>24 clips.", "answer": "72"}
    assert reference_text(g) == "She sold 48/2 = 24 clips.\n\nThe final answer is $\\boxed{72}$."
    m = {"solution": "So $x=\\boxed{3}$.", "answer": "3"}
    assert reference_text(m) == m["solution"]


def test_program_header():
    src = 'NAME = "x"\nMODE = "pure"\nRATIONALE = """because"""\nREADS = []\ndef edit(api):\n    return []\n'
    assert program_header(src)["name"] == "x"
    with pytest.raises(WwError, match="RATIONALE"):
        program_header('NAME = "x"\nMODE = "pure"\n')
    with pytest.raises(WwError, match="MODE"):
        program_header('NAME = "x"\nMODE = "blind"\nRATIONALE = "r"\n')


# ---- versions, candidates, halving, commit, guard ---------------------------------------------------------------
def test_round_validate_commit_and_bit_exact_versions(settings, tiny, tmp_path):
    _, base = tiny
    c = make_campaign(settings, base)
    ev = FakeEval(c, {"r1-c1": 0.5, "r1-c2": 0.8, "r1-c3": 0.55, ("v", 1): 0.5})
    out = start_round(c, ev)
    assert out["round"] == 1 and out["items"] == 4
    with pytest.raises(WwError, match="still open"):
        start_round(c, ev)
    for i in range(3):
        add(c, f"cand{i}", seed=i)
    res = validate_round(c, ev)
    assert [len(s["ranking"]) for s in res["stages"]] == [3, 2]
    assert res["winner"]["candidate"] == "r1-c2" and res["outcome"] == "committed"
    assert c.state()["version"] == 1 and c.stack.verify() == []
    # stage 2 only evaluates the two survivors; the base side is evaluated once per stage
    assert "r1_val_r1-c1_s2" not in ev.calls or "r1_val_r1-c3_s2" not in ev.calls
    # the committed version equals base + the candidate's realized diff, bit for bit
    rec_diffs = c.stack.realized(1)
    v1 = tensors_at(c.stack, c.base_dir, 1, [DOWN0])[DOWN0]
    v0 = tensors_at(c.stack, c.base_dir, 0, [DOWN0])[DOWN0]
    assert not torch.equal(v1, v0)
    assert torch.equal(v1.reshape(-1)[rec_diffs[0].indices], rec_diffs[0].new)
    exp = export_version(c.stack, c.base_dir, 1, tmp_path / "exp")
    assert DOWN0 in exp["changed_tensors"]
    # guard ran (base and version 1); answers are counted from the graded files
    used = c.answers_used()
    assert used["guard"] == 2 * 4 * 2 and used["discovery"] == 4 * 2
    assert used["validation"] == 2 * (40 + 3 * 10 + 2 * 30)  # base side once, then the halving


def test_no_gain_and_plateau_stop(settings, tiny):
    _, base = tiny
    c = make_campaign(settings, base)
    ev = FakeEval(c, {"r1-c1": 0.5, "r2-c1": 0.5})
    for r in (1, 2):
        start_round(c, ev)
        add(c, f"flat{r}", seed=r)
        res = validate_round(c, ev)
        assert res["outcome"] == "no_gain"
    st = c.state()
    assert st["status"] == "ended" and st["stop_reason"] == "plateau" and st["version"] == 0
    with pytest.raises(WwError, match="ended"):
        start_round(c, ev)


def test_guard_regression_removes_the_patch(settings, tiny):
    _, base = tiny
    c = make_campaign(settings, base)
    ev = FakeEval(c, {"r1-c1": 0.9, ("v", 1): 0.1})
    start_round(c, ev)
    add(c, "good-but-harmful", seed=1)
    res = validate_round(c, ev)
    assert res["outcome"] == "guard_rejected" and res["guard"]["regressed"]
    assert c.state()["version"] == 0 and len(c.stack) == 0
    cand = c.run.read_json("candidates/r1-c1/candidate.json")
    assert cand["status"] == "removed"


class KilledInGuard(FakeEval):
    """Dies at the guard of the committed version, like a job killed after the commit."""

    def run(self, name, *a, **k):
        if name.startswith("guard_r"):
            raise RuntimeError("killed")
        return super().run(name, *a, **k)


def test_validate_resumes_after_a_kill_in_the_guard(settings, tiny):
    _, base = tiny
    c = make_campaign(settings, base)
    q = {"r1-c1": 0.9, ("v", 1): 0.5}
    start_round(c, FakeEval(c, q))
    add(c, "good", seed=1)
    with pytest.raises(RuntimeError, match="killed"):
        validate_round(c, KilledInGuard(c, q))
    assert c.state()["version"] == 1  # committed before the kill
    ev = FakeEval(c, q)
    res = validate_round(c, ev)
    assert res["outcome"] == "committed" and res["version_before"] == 0
    assert c.state()["version"] == 1 and len(c.stack) == 1 and c.stack.verify() == []
    assert not any(n.startswith("r1_val") for n in ev.calls)  # validation outputs were reused
    assert "commit_resumed" in (c.run.path / "events.log").read_text(encoding="utf-8")


def test_force_commit_is_for_smoke_only(settings, tiny):
    _, base = tiny
    c = make_campaign(settings, base, cfg=CampaignConfig(**{**CFG.__dict__, "force_commit": True}))
    ev = FakeEval(c, {"r1-c1": 0.5})
    start_round(c, ev)
    add(c, "flat", seed=1)
    res = validate_round(c, ev)
    assert res["winner"]["ci"][0] <= 0 and res["forced_commit"] and res["outcome"] == "committed"
    assert c.state()["version"] == 1


def test_screening_rejects_and_budget(settings, tiny):
    _, base = tiny
    c = make_campaign(settings, base)
    ev = FakeEval(c, {})
    start_round(c, ev)
    bad = add(c, "too-big", 1, screen=lambda d: {"kl_step": {"mean": 5.0}, "kl_total": {"mean": 5.0}})
    assert bad["status"] == "rejected_kl" and c.state()["rounds"][-1]["candidates"] == []
    for i in range(3):
        add(c, f"c{i}", seed=10 + i)
    with pytest.raises(WwError, match="screening budget"):
        add(c, "one-too-many", seed=99)


def test_scope_and_no_op_edits_refused(settings, tiny):
    _, base = tiny
    c = make_campaign(settings, base)
    emb = "model.language_model.embed_tokens.weight"
    shape = tensors_at(c.stack, c.base_dir, 0, [emb])[emb].shape
    with pytest.raises(WwError, match="frozen"):
        realize(c.stack, c.base_dir, 0, rank1(emb, shape))
    shape = tensors_at(c.stack, c.base_dir, 0, [DOWN0])[DOWN0].shape
    with pytest.raises(WwError, match="changes no stored weight"):
        realize(c.stack, c.base_dir, 0, rank1(DOWN0, shape, scale=0.0))


def test_end_status_and_close(settings, tiny):
    from weightwright.campaign.steps import close_campaign

    _, base = tiny
    c = make_campaign(settings, base)
    ev = FakeEval(c, {})
    start_round(c, ev)
    add(c, "x", seed=3)
    s = end_campaign(c, "editor ended the campaign")
    assert s["status"] == "ended" and s["rounds"][0]["outcome"] == "abandoned"
    assert "ended" in status(c)["next"]
    ws = c.run.path.parent / "ws"
    ws.mkdir()
    (ws / "NOTES.md").write_text("what I tried", encoding="utf-8")
    c.run.log("workspace_created", path="C:\\ws", local_path=str(ws))
    out = close_campaign(c, transcript=None)
    assert verify_run(c.run.path).ok and out["final_version"] == 0
    assert (c.run.path / "editor_notes.md").read_text(encoding="utf-8") == "what I tried"


# ---- blind proposals ------------------------------------------------------------------------------------------
def fake_kl(diffs):
    """Stands in for the drift-text KL: grows with the squared size of the change."""
    return 0.05 * sum(float(((d.new.float() - d.old.float()) ** 2).sum()) for d in diffs)


def test_blind_patch_deterministic_and_sized_to_a_target_kl(settings, tiny):
    _, base = tiny
    c = make_campaign(settings, base, arm="blind")
    sizes = editable_matrix_sizes(base)
    assert DOWN0 in sizes and not any("embed_tokens" in n or "norm" in n for n in sizes)
    assert editable_matrices(base) == list(sizes)
    p1, m1 = blind_patch(c, sizes, "s1", 1, 1, fake_kl)
    p2, m2 = blind_patch(c, sizes, "s1", 1, 1, fake_kl)
    _p3, m3 = blind_patch(c, sizes, "s1", 1, 2, fake_kl)
    assert m1 == m2 and all(
        torch.equal(p1.intents[0].data[k], p2.intents[0].data[k]) for k in p1.intents[0].data
    )
    assert m3["name"] != m1["name"] and m3["rationale"] != m1["rationale"]
    b = m1["blind"]
    w = tensors_at(c.stack, c.base_dir, 0, [b["tensor"]])[b["tensor"]].float()
    spectral = float(torch.linalg.matrix_norm(p1.intents[0].delta(w), ord=2))
    assert spectral == pytest.approx(b["relative_size"] * b["sigma1"], rel=1e-4)
    lo, hi = CFG.blind_scale
    klo, khi = CFG.blind_kl
    assert lo <= b["relative_size"] <= hi and klo <= b["target_kl"] <= khi
    if not b["reached_max_size"]:  # the bisection lands near the target
        assert abs(math.log(b["calib_kl"] / b["target_kl"])) < 0.25
    # the stored patch has exactly the calibrated KL
    assert fake_kl(realize(c.stack, c.base_dir, 0, p1)) == pytest.approx(b["calib_kl"], rel=1e-6)


def test_blind_choice_weighted_by_size(settings, tiny):
    _, base = tiny
    c = make_campaign(settings, base, arm="blind")
    other = next(n for n in editable_matrix_sizes(base) if n != DOWN0)
    picks = {
        blind_patch(c, {DOWN0: 10**9, other: 1}, "s", 1, a, fake_kl)[1]["blind"]["tensor"] for a in range(8)
    }
    assert picks == {DOWN0}
    c2 = make_campaign(
        settings, base, cfg=CampaignConfig(**{**CFG.__dict__, "blind_choice": "uniform"}), arm="blind"
    )
    picks = {
        blind_patch(c2, {DOWN0: 10**9, other: 1}, "s", 1, a, fake_kl)[1]["blind"]["tensor"] for a in range(12)
    }
    assert picks == {DOWN0, other}
    with pytest.raises(WwError, match="blind_kl"):
        CampaignConfig(blind_kl=(0.01, 0.5), kl_limit_step=0.1).check()


# ---- screening and analysis on the tiny model ----------------------------------------------------------------
def _tiny_session(c, model, limit=None):
    sess = Session.__new__(Session)
    sess.c, sess.model, sess.lm, sess.tok = c, model, None, None
    sess.weights = ModelWeights(model)
    sess.live = LiveVersion(sess.weights, c.stack, 0)
    sess.live.go(c.state()["version"])
    sess.meter = TokenMeter(model, limit)
    return sess


def _texts(n=3):
    g = torch.Generator().manual_seed(5)
    return [TFText(f"t{i}", torch.randint(0, 128, (20,), generator=g).tolist(), 8) for i in range(n)]


def test_screen_kl_and_meter(settings, tiny):
    model, base = tiny
    c = make_campaign(settings, base)
    sess = _tiny_session(c, model)
    shape = tensors_at(c.stack, c.base_dir, 0, [DOWN0])[DOWN0].shape
    diffs = realize(c.stack, c.base_dir, 0, rank1(DOWN0, shape, scale=2.0))
    before = {k: v.clone() for k, v in sess.weights.items()}
    out = sess.screen(diffs, _texts(), proxy=_texts(2))
    assert out["kl_step"]["mean"] > 0 and out["kl_step"]["mean"] == out["kl_total"]["mean"]
    assert "proxy_nll_change" in out
    assert all(torch.equal(before[k], v) for k, v in sess.weights.items())  # back at the version, bit-exact
    assert sess.meter.tokens == 3 * 20 * 2 + 2 * 20 * 2
    assert sess.kl_to_current(diffs, _texts()) == pytest.approx(out["kl_step"]["mean"], rel=1e-6)
    assert all(torch.equal(before[k], v) for k, v in sess.weights.items())
    sess.meter.limit = sess.meter.tokens + 10
    with pytest.raises(BudgetExceeded):
        sess.nll(_texts(1))
    sess.close()


def test_analysis_runner(settings, tiny, tmp_path, monkeypatch):
    model, base = tiny
    c = make_campaign(settings, base)
    start_round(c, FakeEval(c, {}))
    monkeypatch.setattr(diagnose, "Session", lambda c, limit=None: _tiny_session(c, model, limit))
    ok = tmp_path / "a.py"
    ok.write_text(
        "def analyze(api):\n"
        "    ids = torch.tensor([[1, 2, 3, 4]], device=api.device)\n"
        "    api.model(input_ids=ids)\n"
        "    api.save_artifact('dirs', {'d': torch.ones(3)})\n"
        "    return {'n': len(api.discovery()), 'v': api.version}\n",
        encoding="utf-8",
    )
    out = diagnose.analyze(c, str(ok))
    assert out["error"] is None and out["result"] == {"n": 4, "v": 0} and out["prefill_tokens"] == 4
    assert out["artifacts"] == ["r1-a1-dirs.safetensors"]
    assert c.state()["rounds"][-1]["prefill_used"] == 4
    bad = tmp_path / "b.py"
    bad.write_text(
        "def analyze(api):\n    api.model.generate(None)\n",
        encoding="utf-8",
    )
    assert "generation is not allowed" in diagnose.analyze(c, str(bad))["error"]
    edit = tmp_path / "c.py"
    edit.write_text(
        "def analyze(api):\n"
        "    with torch.no_grad():\n"
        "        next(api.model.parameters()).add_(1.0)\n"
        "    return {}\n",
        encoding="utf-8",
    )
    assert "changed model weights" in diagnose.analyze(c, str(edit))["error"]


def test_gpu_lock(settings):
    with (
        gpu_lock(settings, "first"),
        pytest.raises(WwError, match="GPU is busy"),
        gpu_lock(settings, "second"),
    ):
        pass
    lock = settings.cache_dir / "gpu.lock"
    assert not lock.exists()
    lock.write_text(json.dumps({"who": "dead", "pid": 2**22 + 12345}), encoding="utf-8")
    if os.name != "nt":
        with gpu_lock(settings, "third"):
            assert json.loads(lock.read_text(encoding="utf-8"))["who"] == "third"
