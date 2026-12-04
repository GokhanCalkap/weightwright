"""A1: checkpoint export, KL drift between versions, and the edit-program runner."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from safetensors.torch import load_file, save_file  # noqa: E402

from tests.tiny import tiny_model  # noqa: E402
from weightwright.edits.checkpoint import export_checkpoint  # noqa: E402
from weightwright.edits.patch import Intent, ModelWeights, Patch, apply_patch, revert_realized  # noqa: E402
from weightwright.edits.program import declared, run_program  # noqa: E402
from weightwright.errors import WwError  # noqa: E402
from weightwright.lab.drift import kl_between  # noqa: E402
from weightwright.lab.scoring import TFText  # noqa: E402

DOWN = "model.language_model.layers.1.mlp.down_proj.weight"


def test_export_checkpoint_replaces_only_changed(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    a = torch.randn(4, 3).to(torch.bfloat16)
    b = torch.randn(2).to(torch.bfloat16)
    save_file({"model.language_model.x.weight": a, "model.visual.y": b}, str(base / "model.safetensors"),
              metadata={"format": "pt"})  # fmt: skip
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / ".ww-model.json").write_text("{}", encoding="utf-8")
    new = a.clone()
    new[0, 0] += 1
    rec = export_checkpoint(base, tmp_path / "out", {"model.language_model.x.weight": new})
    out = load_file(str(tmp_path / "out" / "model.safetensors"))
    assert torch.equal(out["model.language_model.x.weight"], new) and torch.equal(out["model.visual.y"], b)
    assert "config.json" in rec["files"] and ".ww-model.json" not in rec["files"]
    with pytest.raises(WwError):
        export_checkpoint(base, tmp_path / "out", {})
    with pytest.raises(WwError, match="not found"):
        export_checkpoint(base, tmp_path / "out2", {"model.language_model.missing": new})
    assert not (tmp_path / "out2").exists()


def test_kl_zero_for_same_version_and_positive_after_patch():
    m = tiny_model(dtype="float32")
    w = ModelWeights(m)
    g = torch.Generator().manual_seed(0)
    texts = [TFText(f"t{i}", torch.randint(0, 128, (16,), generator=g).tolist(), 4) for i in range(3)]
    same = kl_between(m, texts, to_b=lambda: None, to_a=lambda: None)
    assert same["kl_mean"] == pytest.approx(0.0, abs=1e-6) and same["top1_agreement"] == 1.0

    out, inp = w[DOWN].shape
    patch = Patch(
        [Intent(DOWN, "rank1", {"u": torch.randn(out), "v": torch.randn(inp), "scale": torch.tensor(0.3)})]
    )
    state = {}

    def to_b():
        state["d"] = apply_patch(w, patch)

    def to_a():
        revert_realized(w, state["d"])

    before = {k: v.clone() for k, v in w.items()}
    kl = kl_between(m, texts, to_b, to_a)
    assert kl["kl_mean"] > 0
    assert all(torch.equal(before[k], w[k]) for k in before)  # back at version A


PROGRAM = f'''
READS = ["{DOWN}"]

def edit(api):
    w = api.read("{DOWN}")
    d = torch.zeros(w.shape[0]); d[0] = 1.0
    return [api.rank1("{DOWN}", u=d, v=-(w.T @ d), scale=1.0)]
'''


def test_program_runs_out_of_process_and_ablates_row():
    m = tiny_model(dtype="float32")
    w = ModelWeights(m)
    assert declared(PROGRAM) == ([DOWN], [])
    patch = run_program(PROGRAM, w)
    assert patch.meta["source"] == "edit_program" and patch.intents[0].kind == "rank1"
    apply_patch(w, patch)
    assert torch.allclose(w[DOWN][0], torch.zeros_like(w[DOWN][0]), atol=1e-6)


def test_program_cannot_read_undeclared_tensor():
    m = tiny_model()
    src = PROGRAM.replace(
        "api.read(", "api.read('model.language_model.layers.0.mlp.up_proj.weight') or api.read("
    )
    with pytest.raises(WwError, match="not in READS"):
        run_program(src, ModelWeights(m))


def test_program_has_no_gpu_and_no_model():
    m = tiny_model()
    src = (
        "READS = []\n"
        "def edit(api):\n"
        "    import os, json\n"
        "    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
        "    assert not torch.cuda.is_available()\n"
        "    assert 'model' not in globals()\n"
        "    return []\n"
    )
    assert run_program(src, ModelWeights(m)).intents == []


@pytest.mark.parametrize(
    ("src", "msg"),
    [("READS = []\n", "def edit"), ("READS = some_call()\ndef edit(api):\n    return []\n", "malformed")],
)
def test_program_declarations_are_checked(src, msg):
    with pytest.raises((WwError, ValueError), match=msg):
        declared(src)


def test_program_artifacts(tmp_path):
    m = tiny_model(dtype="float32")
    save_file({"dir": torch.ones(64)}, str(tmp_path / "dirs.safetensors"))
    src = (
        f'READS = ["{DOWN}"]\nARTIFACTS = ["dirs.safetensors"]\n'
        "def edit(api):\n"
        f'    d = api.artifact("dirs.safetensors")["dir"]\n'
        f'    return [api.rank1("{DOWN}", u=d / d.norm(), v=torch.zeros(96), scale=0.0)]\n'
    )
    patch = run_program(src, ModelWeights(m), artifacts_dir=tmp_path)
    assert json.dumps(patch.meta["artifacts"]) == '["dirs.safetensors"]'
