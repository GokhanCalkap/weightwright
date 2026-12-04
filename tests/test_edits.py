"""A1: patches apply and revert bit-exactly; the stack restores any version; tampering is caught."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from tests.tiny import device_of, tiny_model  # noqa: E402
from weightwright.edits.patch import (  # noqa: E402
    Intent,
    ModelWeights,
    Patch,
    apply_patch,
    revert_realized,
)
from weightwright.edits.rules import frozen_rule  # noqa: E402
from weightwright.edits.stack import PatchStack  # noqa: E402
from weightwright.errors import WwError  # noqa: E402

DOWN = "model.language_model.layers.1.mlp.down_proj.weight"
UP = "model.language_model.layers.2.mlp.up_proj.weight"


def snapshot(w):
    return {k: v.clone() for k, v in w.items()}


def same(a, b):
    return all(torch.equal(a[k].view(torch.int16), b[k].view(torch.int16)) for k in a)


def rank1(tensor, w, scale=0.05, seed=1):
    g = torch.Generator().manual_seed(seed)
    out, inp = w[tensor].shape
    return Intent(tensor, "rank1", {"u": torch.randn(out, generator=g), "v": torch.randn(inp, generator=g),
                                    "scale": torch.tensor(scale)})  # fmt: skip


@pytest.fixture
def model():
    return tiny_model()


def test_checkpoint_names(model):
    w = ModelWeights(model)
    assert DOWN in w and "model.language_model.embed_tokens.weight" in w
    assert "lm_head.weight" not in w  # tied: only the embedding name is exposed
    assert w[DOWN].data_ptr() == model.model.layers[1].mlp.down_proj.weight.data_ptr()


@pytest.mark.parametrize("kind", ["rank1", "lowrank", "sparse", "dense", "set"])
def test_apply_and_revert_bit_exact(model, kind):
    w = ModelWeights(model)
    before = snapshot(w)
    shape = w[DOWN].shape
    g = torch.Generator().manual_seed(3)
    data = {
        "rank1": lambda: rank1(DOWN, w).data,
        "lowrank": lambda: {
            "U": torch.randn(shape[0], 3, generator=g) * 0.1,
            "V": torch.randn(shape[1], 3, generator=g),
        },
        "sparse": lambda: {"indices": torch.tensor([0, 5, 77]), "values": torch.tensor([0.5, -0.25, 1.0])},
        "dense": lambda: {"delta": torch.randn(shape, generator=g) * 0.01},
        "set": lambda: {"indices": torch.tensor([1, 2]), "values": torch.tensor([3.0, -3.0])},
    }[kind]()
    diffs = apply_patch(w, Patch([Intent(DOWN, kind, data)]))
    assert diffs[0].n_changed > 0
    assert not same(before, snapshot(w))
    revert_realized(w, diffs)
    assert same(before, snapshot(w))


def test_rounding_is_why_realized_diff_exists(model):
    """bf16: W + Δ − Δ != W, but reverting the realized diff restores W exactly."""
    w = ModelWeights(model)
    orig = w[DOWN].clone()
    intent = rank1(DOWN, w, scale=1e-3)
    delta = intent.delta(orig)
    naive = ((orig.float() + delta).to(torch.bfloat16).float() - delta).to(torch.bfloat16)
    assert not torch.equal(naive, orig)
    diffs = apply_patch(w, Patch([intent]))
    revert_realized(w, diffs)
    assert torch.equal(w[DOWN], orig)


def test_stack_restores_any_version(model, tmp_path):
    w = ModelWeights(model)
    v = [snapshot(w)]
    stack = PatchStack.create(tmp_path / "stack", base_id="base-sha")
    for r, t in enumerate([DOWN, UP, DOWN], start=1):
        stack.commit(w, Patch([rank1(t, w, seed=r)]), name=f"edit {r}", rationale="test", mode="assisted")
        v.append(snapshot(w))
    assert len(stack) == 3 and stack.verify() == []
    stack.move(w, 3, 0)
    assert same(v[0], snapshot(w))
    stack.move(w, 0, 2)
    assert same(v[2], snapshot(w))
    stack.move(w, 2, 1)
    assert same(v[1], snapshot(w))
    stack.move(w, 1, 3)
    assert same(v[3], snapshot(w))
    ids = stack.version_ids()
    assert ids[0] == "base-sha" and len(set(ids)) == 4


def test_stack_refuses_wrong_parent(model, tmp_path):
    w = ModelWeights(model)
    stack = PatchStack.create(tmp_path / "stack", base_id="b")
    stack.commit(w, Patch([rank1(DOWN, w)]), name="a", rationale="r", mode="pure")
    stack.commit(w, Patch([rank1(DOWN, w, seed=9)]), name="b", rationale="r", mode="pure")
    with pytest.raises(RuntimeError):
        # weights are at v2; re-applying patch 1 on top must be refused (its 'old' values are not there)
        stack.move(w, 0, 1)


def test_stack_verify_catches_tampering(model, tmp_path):
    w = ModelWeights(model)
    stack = PatchStack.create(tmp_path / "stack", base_id="b")
    stack.commit(w, Patch([rank1(DOWN, w)]), name="a", rationale="r", mode="pure")
    stack.commit(w, Patch([rank1(UP, w)]), name="b", rationale="r", mode="pure")
    realized = stack.path / stack.entry(1)["dir"] / "realized.safetensors"
    data = bytearray(realized.read_bytes())
    data[-1] ^= 0xFF
    realized.write_bytes(bytes(data))
    assert any("realized.safetensors" in p for p in stack.verify())


def test_stack_meta_records_size_and_rationale(model, tmp_path):
    w = ModelWeights(model)
    stack = PatchStack.create(tmp_path / "stack", base_id="b")
    meta = stack.commit(w, Patch([rank1(DOWN, w)]), name="Remove loop dir", rationale="because", mode="assisted",
                        program_source="def edit(api):\n    return {}\n")  # fmt: skip
    assert meta["rationale"] == "because" and meta["mode"] == "assisted"
    assert meta["size"]["weights_changed"] > 0 and meta["intents"][0]["rank"] == 1
    assert "program.py" in meta["files"]
    assert stack.meta(1)["version_id"] == stack.version_ids()[1]


def test_scope_defaults(model, tmp_path):
    w = ModelWeights(model)
    emb = "model.language_model.embed_tokens.weight"
    assert frozen_rule(emb) == "frozen:embeddings"
    assert frozen_rule(DOWN) is None
    stack = PatchStack.create(tmp_path / "stack", base_id="b")
    before = snapshot(w)
    with pytest.raises(WwError, match="frozen"):
        stack.commit(w, Patch([rank1(emb, w)]), name="e", rationale="r", mode="pure")
    assert same(before, snapshot(w)) and len(stack) == 0
    meta = stack.commit(w, Patch([rank1(emb, w)]), name="e", rationale="r", mode="pure",
                        lifted={"frozen:embeddings": "the defect lives in the embedding of one token"})  # fmt: skip
    assert meta["lifted_defaults"] == {"frozen:embeddings": "the defect lives in the embedding of one token"}


def test_whole_tensor_rescale_refused(model, tmp_path):
    w = ModelWeights(model)
    stack = PatchStack.create(tmp_path / "stack", base_id="b")
    before = snapshot(w)
    rescale = Intent(DOWN, "dense", {"delta": w[DOWN].float() * 0.5})
    with pytest.raises(WwError, match="rescale"):
        stack.commit(w, Patch([rescale]), name="x", rationale="r", mode="pure")
    assert same(before, snapshot(w))
    stack.commit(
        w, Patch([rescale]), name="x", rationale="r", mode="pure", lifted={"rescale": "deliberate test"}
    )
    assert len(stack) == 1


def test_rationale_required(model, tmp_path):
    w = ModelWeights(model)
    stack = PatchStack.create(tmp_path / "stack", base_id="b")
    with pytest.raises(WwError, match="rationale"):
        stack.commit(w, Patch([rank1(DOWN, w)]), name="x", rationale="  ", mode="pure")


def test_pop_reverts(model, tmp_path):
    w = ModelWeights(model)
    before = snapshot(w)
    stack = PatchStack.create(tmp_path / "stack", base_id="b")
    stack.commit(w, Patch([rank1(DOWN, w)]), name="x", rationale="r", mode="pure")
    stack.pop(w)
    assert len(stack) == 0 and same(before, snapshot(w))


def test_patched_model_output_changes_and_restores(model):
    w = ModelWeights(model)
    ids = torch.randint(0, 128, (1, 12), generator=torch.Generator().manual_seed(0)).to(device_of(model))
    with torch.no_grad():
        base = model(input_ids=ids).logits.clone()
        diffs = apply_patch(w, Patch([rank1(DOWN, w, scale=0.5)]))
        changed = model(input_ids=ids).logits.clone()
        revert_realized(w, diffs)
        again = model(input_ids=ids).logits.clone()
    assert not torch.equal(base, changed)
    assert torch.equal(base, again)
