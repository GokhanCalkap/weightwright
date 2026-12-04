"""M6 repair, editor tools of 2026-11-10: scales finer than a tensor (spectral split, rows) and the forward-only
probe (variant weights equal built candidates, scoring, text preparation). CPU, tiny synthetic model."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

from tests.tiny import tiny_model  # noqa: E402
from weightwright.errors import WwError  # noqa: E402
from weightwright.merge import Scales, merge_checkpoints  # noqa: E402
from weightwright.merge.fine import merge_tensor, top_projector  # noqa: E402
from weightwright.repair import probe as pr  # noqa: E402

UP = "model.layers.1.mlp.up_proj.weight"  # 96 × 64: more rows than columns (right singular vectors)
DOWN = "model.layers.1.mlp.down_proj.weight"  # 64 × 96: fewer rows than columns (left singular vectors)
EMB = "model.embed_tokens.weight"  # 128 × 64


def _state(seed: int) -> dict:
    sd = tiny_model(seed=seed).state_dict()
    return {k: v.detach().cpu().clone().contiguous() for k, v in sd.items() if k != "lm_head.weight"}


@pytest.fixture
def pair(tmp_path):
    """Base and fine-tune in the text-only layout, both bf16."""
    base, ft = _state(0), _state(1)
    for name, tensors in (("base", base), ("ft", ft)):
        d = tmp_path / name
        d.mkdir()
        save_file(tensors, str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps({"tie_word_embeddings": True}), encoding="utf-8")
    return tmp_path / "base", tmp_path / "ft", base, ft


def _merged(out):
    t = {}
    for p in out.glob("*.safetensors"):
        t.update(load_file(str(p)))
    return t


def _rank_r(tau, r):
    u, s, vh = torch.linalg.svd(tau.double(), full_matrices=False)
    return (u[:, :r] * s[:r]) @ vh[:r], s


# ---- spec -------------------------------------------------------------------------------------------------------
def test_fine_spec_parsing_and_errors(tmp_path):
    (tmp_path / "ids.json").write_text("[5, 3, 3, 9]", encoding="utf-8")
    s = Scales.from_spec(
        {
            "default": 0.5,
            "rules": [
                {"match": "embed_tokens", "alpha": 1.0, "top": {"r": 1, "alpha": 0.0},
                 "rows": {"ids_file": "ids.json", "alpha": 0.0}},
                {"match": r"mlp\.", "alpha": 0.2, "rows": {"ids": [0, 2], "alpha": 1.5}},
            ],
        },
        base_dir=tmp_path,
    )  # fmt: skip
    assert s.plan("text:embed_tokens.weight", 2) == (1.0, (1, 0.0), ((3, 5, 9), 0.0))
    assert s.plan("text:layers.0.mlp.up_proj.weight", 2) == (0.2, None, ((0, 2), 1.5))
    assert s.plan("text:layers.0.mlp.bias", 1) == (0.2, None, None)  # finer rules are for 2-D tensors
    assert s.plan("text:norm.weight", 1) == (0.5, None, None)
    assert Scales.from_spec({"default": 0.5, "one_d": "base"}).plan("text:norm.weight", 1) == (
        0.0,
        None,
        None,
    )
    j = s.params()["rules"][0]
    assert j["top"] == {"r": 1, "alpha": 0.0} and j["rows"] == {
        "ids": [3, 5, 9],
        "alpha": 0.0,
        "ids_file": "ids.json",
    }
    bad_rules = [
        {"match": "x", "alpha": 1, "top": {"r": 0, "alpha": 0}},
        {"match": "x", "alpha": 1, "top": {"r": 1}},
        {"match": "x", "alpha": 1, "top": {"r": 1, "alpha": 5}},
        {"match": "x", "alpha": 1, "rows": {"ids": [], "alpha": 0}},
        {"match": "x", "alpha": 1, "rows": {"ids": [1], "ids_file": "ids.json", "alpha": 0}},
        {"match": "x", "alpha": 1, "rows": {"ids": [-1], "alpha": 0}},
        {"match": "x", "alpha": 1, "rows": {"ids": [1], "alpha": 0, "bogus": 1}},
        {"match": "x", "alpha": 1, "rows": {"ids_file": "missing.json", "alpha": 0}},
        {"match": "x", "alpha": 1, "rows": {"ids": [1], "alpha": 9}},
    ]
    for r in bad_rules:
        with pytest.raises(WwError):
            Scales.from_spec({"default": 0, "rules": [r]}, base_dir=tmp_path)
    keys = ["text:embed_tokens.weight", "text:norm.weight"]
    shapes = {"text:embed_tokens.weight": (128, 64), "text:norm.weight": (64,)}

    def cov(rule):
        return Scales.from_spec({"default": 0, "rules": [rule]}).coverage(keys, 4, shapes)

    assert cov({"match": "embed", "alpha": 1, "top": {"r": 64, "alpha": 0}})["per_rule"] == [1]
    with pytest.raises(WwError, match="larger than"):
        cov({"match": "embed", "alpha": 1, "top": {"r": 65, "alpha": 0}})
    with pytest.raises(WwError, match="outside"):
        cov({"match": "embed", "alpha": 1, "rows": {"ids": [128], "alpha": 0}})
    with pytest.raises(WwError, match="no 2-D tensor"):
        cov({"match": "norm", "alpha": 1, "top": {"r": 1, "alpha": 0}})


# ---- arithmetic -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", [UP, DOWN])
def test_spectral_split_matches_svd(pair, name):
    _, _, base, ft = pair
    wb, wf = base[name], ft[name]
    tau = wf.float() - wb.float()
    tr, s = _rank_r(tau, 3)
    proj = top_projector(wb, wf, 3)
    assert proj.side == ("right" if wb.shape[0] >= wb.shape[1] else "left")
    assert proj.sigma == pytest.approx([float(x) for x in s[:3]], rel=1e-4)
    assert proj.energy_share == pytest.approx(float((s[:3] ** 2).sum() / (s**2).sum()), rel=1e-4)
    # θ = θ_b + α(τ − τ_r) + α_top τ_r, here α = 0.8, α_top = −0.5; small chunks exercise the row loop.
    out, info = merge_tensor(wb, wf, 0.8, top=(3, -0.5), chunk_elems=500)
    want = wb.double() + 0.8 * (tau.double() - tr) - 0.5 * tr
    assert out.dtype == wb.dtype and info["top"]["r"] == 3
    assert torch.allclose(out.double(), want, atol=2e-3, rtol=1e-2)  # bf16 rounding of the result
    assert (out.double() - want).abs().mean() < 2e-4
    # With α_top = α the split changes nothing.
    same, _ = merge_tensor(wb, wf, 0.8, top=(3, 0.8))
    plain, none = merge_tensor(wb, wf, 0.8)
    assert none is None and torch.equal(same, plain)
    assert torch.equal(plain, torch.lerp(wb.float(), wf.float(), 0.8).to(wb.dtype))
    with pytest.raises(WwError):
        top_projector(wb, wf, 65)


def test_row_scales(pair):
    _, _, base, ft = pair
    wb, wf = base[EMB], ft[EMB]
    ids = torch.tensor([0, 7, 127])
    out, info = merge_tensor(wb, wf, 0.5, rows=(ids, 0.0), chunk_elems=640)
    plain, _ = merge_tensor(wb, wf, 0.5)
    rest = torch.ones(128, dtype=torch.bool)
    rest[ids] = False
    assert info == {"rows": {"n": 3, "alpha": 0.0}}
    assert torch.equal(out[ids], wb[ids]) and torch.equal(out[rest], plain[rest])
    # Rows win over the spectral split: listed rows get the whole τ row with α_rows.
    both, _ = merge_tensor(wb, wf, 1.0, top=(1, 0.0), rows=(ids, 1.0))
    split, _ = merge_tensor(wb, wf, 1.0, top=(1, 0.0))
    assert torch.equal(both[ids], wf[ids]) and torch.equal(both[rest], split[rest])
    assert not torch.equal(split[ids], wf[ids])
    with pytest.raises(WwError, match="outside"):
        merge_tensor(wb, wf, 0.5, rows=(torch.tensor([128]), 0.0))


def test_merge_run_with_fine_rules_and_record(pair, tmp_path):
    b, f, base, ft = pair
    spec = {
        "default": 0.3,
        "rules": [
            {"match": "embed_tokens", "alpha": 1.0, "top": {"r": 2, "alpha": 0.0},
             "rows": {"ids": [1, 2], "alpha": 0.0}},
            {"match": r"layers\.1\.mlp", "alpha": 0.6, "top": {"r": 1, "alpha": 0.0}},
        ],
    }  # fmt: skip
    rec = merge_checkpoints(b, f, tmp_path / "out", Scales.from_spec(spec), chunk_elems=1000)
    out = _merged(tmp_path / "out")
    want, _ = merge_tensor(base[EMB], ft[EMB], 1.0, top=(2, 0.0), rows=(torch.tensor([1, 2]), 0.0))
    assert torch.equal(out[EMB], want) and torch.equal(out[EMB][1], base[EMB][1])
    assert set(rec["fine_by_key"]) == {
        "text:embed_tokens.weight",
        "text:layers.1.mlp.up_proj.weight",
        "text:layers.1.mlp.down_proj.weight",
        "text:layers.1.mlp.gate_proj.weight",
    }
    e = rec["fine_by_key"]["text:embed_tokens.weight"]
    assert (
        e["rows"] == {"n": 2, "alpha": 0.0}
        and len(e["top"]["sigma"]) == 2
        and 0 < e["top"]["energy_share"] < 1
    )
    assert rec["params"]["rules"][0]["rows"]["ids"] == [1, 2]
    other = "model.layers.2.mlp.up_proj.weight"
    assert torch.equal(out[other], torch.lerp(base[other].float(), ft[other].float(), 0.3).to(torch.bfloat16))
    with pytest.raises(WwError, match="outside"):
        bad = {"default": 0, "rules": [{"match": "embed", "alpha": 1, "rows": {"ids": [999], "alpha": 0}}]}
        merge_checkpoints(b, f, tmp_path / "bad", Scales.from_spec(bad))
    assert not (tmp_path / "bad").exists()


# ---- probe: weights ---------------------------------------------------------------------------------------------
def test_variant_weights_equal_built_candidates(pair, tmp_path):
    b, f, base, _ = pair
    model = tiny_model(seed=0)
    vw = pr.VariantWeights(b, f, model)
    specs = [
        {"default": 0.3},
        {"default": 0.3, "rules": [{"match": r"layers\.2\.", "alpha": 0.0}]},
        {"default": 1.0, "rules": [{"match": "embed_tokens", "alpha": 1.0, "top": {"r": 1, "alpha": 0.0},
                                    "rows": {"ids": [3, 4], "alpha": 0.0}}]},
        {"default": 0.5, "one_d": "base", "rules": [{"match": r"mlp\.", "layers": [1], "alpha": 0.9,
                                                     "top": {"r": 2, "alpha": -0.2}}]},
        {"default": 0.0},
    ]  # fmt: skip
    n_keys = len(vw.keys)
    for i, spec in enumerate(specs):
        m = Scales.from_spec(spec)
        vw.check(m)
        info = vw.apply(m)
        merge_checkpoints(b, f, tmp_path / f"out{i}", m)
        built = _merged(tmp_path / f"out{i}")
        got = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        assert all(torch.equal(got[k], built[k].to(got[k].dtype)) for k in built), spec
        if i == 0:
            assert info["changed_tensors"] == n_keys and info["fine"] == {}
        if i == 1:  # only block 2 differs from the previous variant
            assert 0 < info["changed_tensors"] < n_keys / 2
        if i == 2:
            assert set(info["fine"]) == {"text:embed_tokens.weight"}
    assert vw.apply(Scales.from_spec(specs[-1]))["changed_tensors"] == 0  # nothing to do
    assert all(torch.equal(v.detach().cpu(), base[k]) for k, v in model.state_dict().items() if k in base)
    # The output head follows the embedding matrix (tied).
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight


def test_variant_weights_refuse_a_wrong_model(pair):
    b, f, _, _ = pair
    model = tiny_model(seed=0)
    model.model.layers = model.model.layers[:3]
    with pytest.raises(WwError, match="no parameter"):
        pr.VariantWeights(b, f, model)


# ---- probe: scoring ---------------------------------------------------------------------------------------------
def _seq(i, ids, start, end, eot=None, watch=(), set_="a"):
    return pr.Seq(f"t{i}", set_, "ifeval", "x", list(ids), start, end, eot, list(watch), False)


def test_score_matches_direct_log_probabilities():
    model = tiny_model(seed=3, dtype="float32")
    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(0)
    seqs = []
    for i, n in enumerate([40, 9, 23, 31, 12]):
        ids = torch.randint(0, 128, (n,), generator=g).tolist()
        start = 3 + i
        if i % 2 == 0:
            seqs.append(_seq(i, ids, start, n - 1, eot=n - 1, watch=[5, 6, 7], set_="a"))
        else:
            seqs.append(_seq(i, ids, start, n, set_="b"))
    want = []
    with torch.inference_mode():
        for s in seqs:
            lp = torch.log_softmax(model(input_ids=torch.tensor([s.ids], device=dev)).logits[0].double(), -1)
            tok = [float(lp[p - 1, s.ids[p]]) for p in range(s.start, s.end)]
            w = [float(lp[p - 1, s.watch].exp().sum()) for p in range(s.start, s.end)] if s.watch else None
            want.append(
                {
                    "nll": -sum(tok) / len(tok),
                    "eot_nll": -float(lp[s.eot - 1, s.ids[s.eot]]) if s.eot is not None else None,
                    "watch": sum(w) / len(w) if w else None,
                }
            )
    for budget in (10_000, 60, 1):  # one batch, several batches, one text per batch
        got = pr.score(model, seqs, token_budget=budget, pos_chunk=7)
        for g_, w_, s in zip(got, want, seqs, strict=True):
            assert g_["n_tokens"] == s.end - s.start
            assert g_["nll"] == pytest.approx(w_["nll"], abs=2e-4)
            assert g_["eot_nll"] == pytest.approx(w_["eot_nll"], abs=2e-4)
            assert g_["watch"] == pytest.approx(w_["watch"], abs=1e-5)
    only_eot = _seq(
        9, seqs[0].ids, len(seqs[0].ids) - 1, len(seqs[0].ids) - 1, eot=len(seqs[0].ids) - 1, set_="c"
    )
    (r,) = pr.score(model, [only_eot])
    assert r["n_tokens"] == 0 and r["nll"] is None and r["watch"] is None
    assert r["eot_nll"] == pytest.approx(want[0]["eot_nll"], abs=2e-4)
    c = pr.aggregate([only_eot], [r])["c"]
    assert (c["n_texts"], c["n_nll"], c["n_eot"], c["mean_nll"]) == (1, 0, 1, None)
    agg = pr.aggregate(seqs, got)
    assert agg["a"]["n_texts"] == 3 and agg["a"]["n_eot"] == 3 and agg["a"]["n_watch"] == 3
    assert agg["b"]["n_texts"] == 2 and agg["b"]["mean_eot_nll"] is None and agg["b"]["mean_watch"] is None
    assert agg["a"]["mean_nll"] == pytest.approx(sum(want[i]["nll"] for i in (0, 2, 4)) / 3, abs=2e-4)
    assert agg["b"]["n_tokens"] == sum(s.end - s.start for s in seqs if s.set == "b")


def test_batches_respect_the_token_budget():
    seqs = [_seq(i, range(n), 1, n) for i, n in enumerate([5, 50, 7, 49, 6])]
    bs = pr.batches(seqs, 100)
    assert sorted(i for b in bs for i in b) == [0, 1, 2, 3, 4]
    assert bs[0] == [1, 3] and all(len(b) * max(len(seqs[i].ids) for i in b) <= 100 for b in bs)
    assert pr.batches(seqs, 1) == [[1], [3], [2], [4], [0]]  # a text longer than the budget goes alone


# ---- probe: inputs ----------------------------------------------------------------------------------------------
def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["[UNK]", "<|eot_id|>", "Q", ":", "a", "b", "c", "d", "e", ",", "."]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]")


def test_prepare_positions_cut_and_eot():
    tok = _tokenizer()
    rows = [
        {
            "id": "1",
            "set": "s",
            "task": "ifeval",
            "item_id": "i",
            "target": "a , b .",
            "eot": True,
            "watch": [9],
        },
        {"id": "2", "set": "s", "task": "ifeval", "item_id": "i", "prefix": "a b ", "target": "c d e"},
        {"id": "3", "set": "s", "task": "ifeval", "item_id": "i", "target": "a b c d e", "eot": True},
    ]
    seqs = pr.prepare(tok, rows, lambda r: "Q :", max_tokens=4)
    a, b, c = seqs
    assert a.ids == [2, 3, 4, 9, 5, 10, 1] and (a.start, a.end, a.eot) == (2, 6, 6) and a.watch == [9]
    assert b.ids == [2, 3, 4, 5, 6, 7, 8] and (b.start, b.end, b.eot) == (4, 7, None) and not b.cut
    assert (
        c.cut and c.eot is None and (c.start, c.end) == (2, 6) and len(c.ids) == 6
    )  # cut at 4 scored tokens
    with pytest.raises(WwError, match="nothing to score"):
        pr.prepare(tok, [{**rows[1], "target": ""}], lambda r: "Q :")
    # An empty target with eot scores only the end-of-turn token after the prefix.
    (e,) = pr.prepare(tok, [{**rows[0], "prefix": "a b", "target": ""}], lambda r: "Q :")
    assert e.ids == [2, 3, 4, 5, 1] and (e.start, e.end, e.eot) == (4, 4, 4)
    with pytest.raises(WwError, match="watch"):
        pr.prepare(tok, [{**rows[0], "watch": ["x"]}], lambda r: "Q :")
    with pytest.raises(WwError, match="no <eot> token"):
        pr.prepare(tok, [rows[0]], lambda r: "Q :", eot_token="<eot>")


def test_read_inputs(tmp_path):
    t = tmp_path / "texts.jsonl"
    row = {"id": "1", "set": "s", "task": "ifeval", "item_id": "i", "target": "x", "extra": 1}
    t.write_text(json.dumps(row) + "\n\n" + json.dumps({**row, "id": "2"}) + "\n", encoding="utf-8")
    assert [r["id"] for r in pr.read_texts(t)] == ["1", "2"]
    t.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(WwError, match="not unique"):
        pr.read_texts(t)
    t.write_text(json.dumps({"id": "1"}) + "\n", encoding="utf-8")
    with pytest.raises(WwError, match="missing"):
        pr.read_texts(t)
    v = tmp_path / "variants.json"
    v.write_text(json.dumps([{"name": "a", "spec": {"default": 0}, "note": "ignored"}]), encoding="utf-8")
    assert pr.read_variants(v)[0]["name"] == "a"
    for bad in ([], [{"name": "a"}], [{"name": "a", "spec": {}}, {"name": "a", "spec": {}}]):
        v.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(WwError):
            pr.read_variants(v)


def test_probe_refuses_existing_output_and_held_out_items(tmp_path, monkeypatch):
    from weightwright.config.settings import Settings
    from weightwright.experiments import m6_llama as ml
    from weightwright.repair.candidate import WORKSPACE_FILE

    settings = Settings(data_dir=tmp_path, data_dir_source="flag", config_file=tmp_path / "c.toml")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / WORKSPACE_FILE).write_text(json.dumps({"id": "ws", "budget": 2, "history": []}), encoding="utf-8")
    texts, variants = ws / "texts.jsonl", ws / "variants.json"
    row = {"id": "1", "set": "s", "task": "ifeval", "item_id": "ifeval/99999", "target": "x"}
    texts.write_text(json.dumps(row) + "\n", encoding="utf-8")
    variants.write_text(json.dumps([{"name": "base", "spec": {"default": 0}}]), encoding="utf-8")
    monkeypatch.setattr(
        ml, "pilot_items", lambda s: {"gsm8k": [], "ifeval": [{"id": "ifeval/00013"}], "mmlu-pro": []}
    )
    kw = {"workspace": ws, "texts": texts, "variants": variants}
    with pytest.raises(WwError, match="outside the pilot's dev items"):
        pr.run_probe(settings, out=ws / "result.json", **kw)
    texts.write_text(json.dumps({**row, "task": "mmlu-pro"}) + "\n", encoding="utf-8")
    with pytest.raises(WwError, match="unknown tasks"):
        pr.run_probe(settings, out=ws / "result.json", **kw)
    (ws / "done.json").write_text("{}", encoding="utf-8")
    with pytest.raises(WwError, match="already exists"):
        pr.run_probe(settings, out=ws / "done.json", **kw)
