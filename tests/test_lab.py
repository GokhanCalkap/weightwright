"""A1: the diagnosis pipeline finds a planted rank-1 defect in a tiny model and the closed-form repair works."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from tests.tiny import device_of, tiny_model  # noqa: E402
from weightwright.edits.patch import Intent, ModelWeights, Patch, apply_patch  # noqa: E402
from weightwright.lab.capture import capture, component_modules, component_weight_for  # noqa: E402
from weightwright.lab.scoring import (  # noqa: E402
    TFText,
    ablation_intent,
    cosine,
    critical_positions,
    paired,
    recover_direction,
    score_components,
    text_nll,
)

LAYER = 1


def greedy_texts(model, n=12, prompt_len=4, gen_len=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    texts = []
    for i in range(n):
        ids = torch.randint(0, 128, (prompt_len,), generator=g).tolist()
        with torch.no_grad():
            for _ in range(gen_len):
                nxt = int(
                    model(input_ids=torch.tensor([ids], device=device_of(model))).logits[0, -1].argmax()
                )
                ids.append(nxt)
        texts.append(TFText(f"t{i}", ids, prompt_len))
    return texts


def plant(model, token=7, strength=1.5):
    """Rank-1 defect in L1 MLP: when the MLP's mean input direction is active, write the unembedding of `token`."""
    w = ModelWeights(model)
    name = f"model.language_model.layers.{LAYER}.mlp.down_proj.weight"
    unemb = model.lm_head.weight.float()
    d = unemb[token] - unemb.mean(0)
    d = d / d.norm()
    texts = greedy_texts(model, n=4, seed=99)
    acts = torch.cat(
        [capture(model, t.token_ids, mlp_input_layers=(LAYER,)).mlp_inputs[LAYER].float() for t in texts]
    )
    k = acts.mean(0)
    k = k / k.norm()
    d, k, acts = d.cpu(), k.cpu(), acts.cpu()
    scale = strength / float((acts @ k).mean())
    apply_patch(w, Patch([Intent(name, "rank1", {"u": d, "v": k, "scale": torch.tensor(scale * 4.0)})]))
    return d


def test_components_and_weights_named(tmp_path):
    m = tiny_model()
    comps = component_modules(m)
    assert list(comps)[:4] == ["L00.mixer", "L00.mlp", "L01.mixer", "L01.mlp"]
    assert component_weight_for(m, "L03.mixer").endswith("self_attn.o_proj.weight")
    assert component_weight_for(m, "L00.mixer").endswith("linear_attn.out_proj.weight")
    assert component_weight_for(m, "L02.mlp").endswith("mlp.down_proj.weight")
    cap = capture(m, list(range(10)), mlp_input_layers=(1,))
    assert cap.outputs["L01.mlp"].shape == (10, 64) and cap.mlp_inputs[1].shape == (10, 96)


def test_clean_model_has_no_critical_positions_on_its_own_text():
    m = tiny_model(dtype="float32")
    t = greedy_texts(m, n=1)[0]
    cap = capture(m, t.token_ids)
    assert critical_positions(cap.logits, t.token_ids, t.start, -0.0)["logit_rows"].numel() == 0


def test_planted_defect_is_found_and_repaired():
    m = tiny_model(dtype="float32")
    texts = greedy_texts(m)
    diag, evals = texts[:6], texts[6:]
    clean = text_nll(m, evals)
    d_true = plant(m)
    broken = text_nll(m, evals)
    harm = paired(clean, broken)
    assert harm["mean"] > 5 * harm["se"]  # the defect is measurable

    table = score_components(m, diag, max_ref_logprob=-0.5)
    assert table.n_critical > 0
    assert table.rows[0]["component"] == f"L{LAYER:02d}.mlp"
    rec = recover_direction(table.critical_outputs[f"L{LAYER:02d}.mlp"])
    assert abs(cosine(rec["direction"], d_true)) > 0.9

    w = ModelWeights(m)
    apply_patch(w, Patch([ablation_intent(m, w, f"L{LAYER:02d}.mlp", rec["direction"])]))
    repaired = text_nll(m, evals)
    recovery = (sum(broken) - sum(repaired)) / (sum(broken) - sum(clean))
    assert recovery > 0.9


def test_dla_weighted_direction_matches_planted_direction():
    from weightwright.lab.scoring import dla_weighted_direction

    m = tiny_model(dtype="float32")
    texts = greedy_texts(m)
    d_true = plant(m)
    table = score_components(m, texts[:6], max_ref_logprob=-0.5)
    rec = dla_weighted_direction(table.critical_outputs[f"L{LAYER:02d}.mlp"], table.critical_grads)
    assert abs(cosine(rec["direction"], d_true)) > 0.9


def test_total_attribution_finds_early_layer_defect_that_dla_misses_or_not():
    """Plant in layer 0 of the tiny model; the total-effect ranking must put L00.mlp first."""
    from weightwright.lab.scoring import score_components_total

    global LAYER
    m = tiny_model(dtype="float32")
    texts = greedy_texts(m)
    old = LAYER
    try:
        LAYER = 0
        d_true = plant(m, strength=3.0)
    finally:
        LAYER = old
    table = score_components_total(m, texts[:6], max_ref_logprob=-0.5)
    assert table.rows[0]["component"] == "L00.mlp"
    rec = recover_direction(table.critical_outputs["L00.mlp"])
    assert abs(cosine(rec["direction"], d_true)) > 0.9
    assert all(p.grad is None for p in m.parameters())
