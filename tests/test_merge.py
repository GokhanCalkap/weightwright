"""M6.0: checkpoint-pair reader, name map, streaming writer, WiSE-FT and LiNeS (``docs/PLAN.md`` §5.4)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

from tests.tiny import tiny_model  # noqa: E402
from weightwright.errors import WwError  # noqa: E402
from weightwright.merge import (  # noqa: E402
    CheckpointReader,
    LiNeS,
    WiseFT,
    canonical_key,
    layer_index,
    merge_checkpoints,
    plan_pair,
)
from weightwright.merge.methods import Method  # noqa: E402


def _state(seed: int) -> dict:
    sd = tiny_model(seed=seed).state_dict()
    return {k: v.detach().cpu().clone().contiguous() for k, v in sd.items() if k != "lm_head.weight"}


def _write(folder, tensors, config, split=False):
    folder.mkdir(parents=True)
    if split:
        names = sorted(tensors)
        half = len(names) // 2
        parts = {
            "model-00001-of-00002.safetensors": names[:half],
            "model-00002-of-00002.safetensors": names[half:],
        }
        wm = {}
        for f, ns in parts.items():
            save_file({n: tensors[n] for n in ns}, str(folder / f))
            wm.update(dict.fromkeys(ns, f))
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")
    else:
        save_file(tensors, str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return folder


@pytest.fixture
def pair(tmp_path):
    """Base in the official layout (text under model.language_model.*, vision + MTP, F32 A_log, two shards);
    fine-tune in the text-only layout (model.*, BF16 A_log, no MTP/vision), plus a LoRA folder to ignore."""
    base = {}
    for k, v in _state(0).items():
        name = "model.language_model." + k[len("model.") :]
        base[name] = v.float() if k.endswith("A_log") else v
    base["mtp.fc.weight"] = torch.randn(64, 128).to(torch.bfloat16)
    base["model.visual.patch_embed.proj.weight"] = torch.randn(8, 3).to(torch.bfloat16)
    ft = _state(1)
    b = _write(tmp_path / "base", base, {"tie_word_embeddings": True, "text_config": {}}, split=True)
    (b / "tokenizer.json").write_text("{}", encoding="utf-8")
    (b / "LICENSE").write_text("apache", encoding="utf-8")
    f = _write(tmp_path / "ft", ft, {"tie_word_embeddings": True})
    (f / "lora").mkdir()
    save_file({"x": torch.ones(2)}, str(f / "lora" / "adapter_model.safetensors"))
    return b, f, base, ft


def _merged(out):
    t = {}
    for p in out.glob("*.safetensors"):
        t.update(load_file(str(p)))
    return t


def test_canonical_keys_and_layers():
    assert (
        canonical_key("model.language_model.layers.3.mlp.up_proj.weight")
        == "text:layers.3.mlp.up_proj.weight"
    )
    assert canonical_key("model.layers.3.mlp.up_proj.weight") == "text:layers.3.mlp.up_proj.weight"
    assert canonical_key("model.visual.blocks.0.x") == "visual:blocks.0.x"
    assert canonical_key("lm_head.weight") == "head:weight"
    assert canonical_key("mtp.layers.0.mlp.up_proj.weight") == "mtp:layers.0.mlp.up_proj.weight"
    assert layer_index("text:layers.12.linear_attn.A_log") == 12
    assert layer_index("text:embed_tokens.weight") is None
    assert layer_index("mtp:layers.0.mlp.up_proj.weight") is None


def test_plan_maps_layouts(pair):
    b, f, _base, ft = pair
    rb, rf = CheckpointReader(b), CheckpointReader(f)
    assert len(rb.files) == 2 and rf.files == ["model.safetensors"]  # lora/ is not part of the checkpoint
    plan = plan_pair(rb, rf)
    plan.check()
    assert len(plan.shared) == len(ft)
    assert sorted(plan.base_only) == ["mtp:fc.weight", "visual:patch_embed.proj.weight"]
    assert plan.ft_only == [] and plan.shape_mismatch == []
    a_log = [d for d in plan.dtype_diff if d[0].endswith("A_log")]
    assert a_log and all(d[1:] == ("F32", "BF16") for d in a_log)
    assert plan.base_tied and plan.ft_tied and plan.base_layers == plan.ft_layers == 4


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_wise_ft_endpoints_are_exact(pair, tmp_path, alpha):
    b, f, base, ft = pair
    rec = merge_checkpoints(b, f, tmp_path / "out", WiseFT(alpha=alpha))
    out = _merged(tmp_path / "out")
    assert set(out) == set(base)
    for name, w in out.items():
        assert w.dtype == base[name].dtype
        ft_name = "model." + name[len("model.language_model.") :]
        if alpha == 1.0 and ft_name in ft:
            assert torch.equal(w, ft[ft_name].to(w.dtype)), name
        else:
            assert torch.equal(w, base[name]), name
    assert rec["counts"]["carried_from_base"] == 2
    if alpha == 0.0:
        assert rec["counts"]["merged_unchanged"] == rec["counts"]["merged"]


def test_wise_ft_midpoint_record_and_files(pair, tmp_path):
    b, f, base, ft = pair
    out_dir = tmp_path / "out"
    rec = merge_checkpoints(b, f, out_dir, WiseFT(alpha=0.5))
    out = _merged(out_dir)
    name = "model.language_model.layers.1.mlp.up_proj.weight"
    want = (0.5 * base[name].float() + 0.5 * ft["model.layers.1.mlp.up_proj.weight"].float()).to(
        torch.bfloat16
    )
    assert torch.equal(out[name], want)
    # Layout and side files come from the base; the record hashes every output file.
    assert (out_dir / "tokenizer.json").is_file() and (out_dir / "LICENSE").is_file()
    assert not (tmp_path / "out.partial").exists()
    index = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert set(index["weight_map"]) == set(base)
    on_disk = json.loads((out_dir / ".ww-merge.json").read_text(encoding="utf-8"))
    assert on_disk["method"] == "wise-ft" and on_disk["params"]["alpha"] == 0.5
    assert set(rec["files"]) == {
        p.name for p in out_dir.iterdir() if p.is_file() and p.name != ".ww-merge.json"
    }
    assert CheckpointReader(out_dir).keys() and len(CheckpointReader(out_dir).tensors) == len(base)


def test_chunking_and_sharding_do_not_change_results(pair, tmp_path):
    b, f, *_ = pair
    merge_checkpoints(b, f, tmp_path / "a", WiseFT(alpha=0.3))
    merge_checkpoints(b, f, tmp_path / "b", WiseFT(alpha=0.3), chunk_elems=100, max_shard_bytes=20_000)
    shards = list((tmp_path / "b").glob("model-*-of-*.safetensors"))
    assert len(shards) > 2
    a, bb = _merged(tmp_path / "a"), _merged(tmp_path / "b")
    assert set(a) == set(bb) and all(torch.equal(a[k], bb[k]) for k in a)


def test_lines_coefficients():
    m = LiNeS(alpha=0.2, beta=0.6)
    assert m.coefficient("text:layers.0.mlp.up_proj.weight", 4) == pytest.approx(0.2)
    assert m.coefficient("text:layers.3.mlp.up_proj.weight", 4) == pytest.approx(0.8)
    assert m.coefficient("text:embed_tokens.weight", 4) == pytest.approx(0.2)
    assert m.coefficient("mtp:fc.weight", 4) == pytest.approx(0.2)
    st = LiNeS.single_task(0.3)
    assert st.coefficient("text:layers.3.x", 4) == pytest.approx(1.0)
    with pytest.raises(WwError):
        LiNeS(alpha=0.8, beta=0.5)
    with pytest.raises(WwError):
        WiseFT(alpha=1.5)


def test_lines_merge_by_depth(pair, tmp_path):
    b, f, base, ft = pair
    merge_checkpoints(b, f, tmp_path / "out", LiNeS.single_task(0.0))
    out = _merged(tmp_path / "out")
    first, last = "layers.0.mlp.up_proj.weight", "layers.3.mlp.up_proj.weight"
    assert torch.equal(out["model.language_model." + first], base["model.language_model." + first])
    assert torch.equal(out["model.language_model." + last], ft["model." + last])


def test_one_d_switch(pair, tmp_path):
    b, f, base, _ = pair
    merge_checkpoints(b, f, tmp_path / "out", WiseFT(alpha=1.0, one_d="base"))
    out = _merged(tmp_path / "out")
    one_d = [k for k, v in base.items() if v.ndim == 1]
    assert one_d and all(torch.equal(out[k], base[k]) for k in one_d)
    with pytest.raises(WwError):
        WiseFT(one_d="nope")


def test_refuses_bad_pairs(pair, tmp_path):
    b, f, _base, ft = pair
    untied = dict(ft, **{"lm_head.weight": torch.zeros_like(ft["model.embed_tokens.weight"])})
    g = _write(tmp_path / "untied", untied, {"tie_word_embeddings": False})
    with pytest.raises(WwError, match="untied lm_head"):
        merge_checkpoints(b, g, tmp_path / "o1", WiseFT())
    rec = merge_checkpoints(b, g, tmp_path / "o2", WiseFT(), allow_drop_ft_only=True)
    assert rec["plan"]["ft_only"] == ["head:weight"]

    wide = dict(ft, **{"model.embed_tokens.weight": torch.zeros(130, 65, dtype=torch.bfloat16)})
    h = _write(tmp_path / "wide", wide, {})
    with pytest.raises(WwError, match="shape"):
        merge_checkpoints(b, h, tmp_path / "o3", WiseFT(), allow_extra_vocab_rows=True)
    with pytest.raises(WwError, match="already exists"):
        merge_checkpoints(b, f, tmp_path / "o2", WiseFT())


def test_padded_vocabulary_rows(pair, tmp_path):
    """A fine-tune whose embedding has extra rows at the end (vocabulary padded by its trainer): refused by default,
    merged over the base's rows when allowed, and the extra rows are dropped."""
    b, _f, base, ft = pair
    emb = ft["model.embed_tokens.weight"]
    padded = dict(
        ft, **{"model.embed_tokens.weight": torch.cat([emb, torch.ones(64, emb.shape[1], dtype=emb.dtype)])}
    )
    g = _write(tmp_path / "padded", padded, {"tie_word_embeddings": True})
    with pytest.raises(WwError, match="padded vocabulary"):
        merge_checkpoints(b, g, tmp_path / "o1", WiseFT())
    rec = merge_checkpoints(b, g, tmp_path / "o2", WiseFT(alpha=1.0), allow_extra_vocab_rows=True)
    assert rec["plan"]["extra_vocab_rows"] == [["text:embed_tokens.weight", emb.shape[0], emb.shape[0] + 64]]
    assert rec["allow_extra_vocab_rows"] is True
    out = _merged(tmp_path / "o2")
    name = "model.language_model.embed_tokens.weight"
    assert out[name].shape == base[name].shape
    assert torch.equal(out[name], emb.to(out[name].dtype))


def test_failed_merge_leaves_nothing(pair, tmp_path):
    b, f, *_ = pair

    class Boom(Method):
        name = "boom"

        def coefficient(self, key, n_layers):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        merge_checkpoints(b, f, tmp_path / "out", Boom())
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.partial").exists()


def test_scales_spec_rules_and_errors():
    from weightwright.merge import Scales

    s = Scales.from_spec(
        {
            "default": 0.3,
            "rules": [
                {"match": r"mlp\.", "layers": [2, 3], "alpha": 0.9, "note": "deep MLP"},
                {"layers": [0], "alpha": 0.0},
                {"match": r"embed_tokens", "alpha": -0.5},
            ],
        }
    )
    assert s.coefficient("text:layers.3.mlp.up_proj.weight", 4) == pytest.approx(0.9)
    assert s.coefficient("text:layers.1.mlp.up_proj.weight", 4) == pytest.approx(0.3)  # layer not listed
    assert s.coefficient("text:layers.0.mlp.up_proj.weight", 4) == pytest.approx(0.0)
    assert s.coefficient("text:embed_tokens.weight", 4) == pytest.approx(-0.5)
    assert s.params()["rules"][0] == {"alpha": 0.9, "match": r"mlp\.", "layers": [2, 3], "note": "deep MLP"}
    keys = [
        "text:layers.3.mlp.up_proj.weight",
        "text:layers.0.x",
        "text:embed_tokens.weight",
        "text:norm.weight",
    ]
    assert s.coverage(keys, 4) == {"per_rule": [1, 1, 1], "default": 1}
    with pytest.raises(WwError, match="match no tensor"):
        Scales.from_spec({"default": 0, "rules": [{"match": "nothing", "alpha": 1}]}).coverage(keys, 4)
    bad = [
        {"rules": []},  # no default
        {"default": 0, "extra": 1},
        {"default": 0, "rules": [{"alpha": 1}]},  # neither match nor layers
        {"default": 0, "rules": [{"match": "(", "alpha": 1}]},
        {"default": 3.0},
        {"default": 0, "rules": [{"match": "x", "alpha": 1, "bogus": 2}]},
    ]
    for spec in bad:
        with pytest.raises(WwError):
            Scales.from_spec(spec)


def test_scales_merge_matches_lerp_and_records_lambdas(pair, tmp_path):
    from weightwright.merge import Scales

    b, f, base, ft = pair
    spec = {"default": 0.0, "rules": [{"match": r"mlp\.up_proj", "layers": [1], "alpha": 1.0}]}
    rec = merge_checkpoints(b, f, tmp_path / "out", Scales.from_spec(spec))
    out = _merged(tmp_path / "out")
    hit = "layers.1.mlp.up_proj.weight"
    assert torch.equal(out["model.language_model." + hit], ft["model." + hit].to(torch.bfloat16))
    other = "layers.2.mlp.up_proj.weight"
    assert torch.equal(out["model.language_model." + other], base["model.language_model." + other])
    assert rec["method"] == "scales" and rec["coverage"] == {"per_rule": [1], "default": len(ft) - 1}
    assert rec["lambda_by_key"]["text:" + hit] == 1.0 and rec["lambda_by_key"]["text:" + other] == 0.0
    # WiSE-FT is the spec without rules.
    merge_checkpoints(b, f, tmp_path / "w", WiseFT(alpha=0.4))
    merge_checkpoints(b, f, tmp_path / "s", Scales.from_spec({"default": 0.4}))
    w, s = _merged(tmp_path / "w"), _merged(tmp_path / "s")
    assert all(torch.equal(w[k], s[k]) for k in w)


def test_delta_stats(pair):
    from weightwright.merge.stats import CSV_COLUMNS, block_part, delta_stats, module_name, to_csv

    b, f, base, ft = pair
    st = delta_stats(b, f)
    assert len(st["tensors"]) == len(ft) and st["layers"] == 4
    row = next(r for r in st["tensors"] if r["key"] == "text:layers.2.mlp.down_proj.weight")
    wb = base["model.language_model.layers.2.mlp.down_proj.weight"].float()
    d = ft["model.layers.2.mlp.down_proj.weight"].float() - wb
    assert row["norm_delta"] == pytest.approx(float(d.norm()), rel=1e-4)
    assert row["rel_delta"] == pytest.approx(float(d.norm() / wb.norm()), rel=1e-4)
    assert row["module"] == "mlp.down_proj.weight" and row["part"] == "mlp" and row["layer"] == 2
    assert 0 < row["effective_rank"] <= row["max_rank"] and 0 < row["top1_energy"] <= row["top8_energy"] <= 1
    assert sum(r["delta_energy_share"] for r in st["tensors"]) == pytest.approx(1.0)
    assert {a["group"] for a in st["by_layer"] if a["group"] is not None} == {0, 1, 2, 3}
    assert module_name("text:embed_tokens.weight") == "text:embed_tokens.weight"
    assert block_part("text:embed_tokens.weight") == "outside"
    csv = to_csv(st)
    assert csv.splitlines()[0] == ",".join(CSV_COLUMNS) and len(csv.splitlines()) == len(ft) + 1
    # Chunked norms equal the one-piece computation.
    st2 = delta_stats(b, f, spectrum=False, chunk_elems=50)
    r2 = next(r for r in st2["tensors"] if r["key"] == row["key"])
    assert r2["norm_delta"] == pytest.approx(row["norm_delta"], rel=1e-5) and "effective_rank" not in r2


def test_cli_stats_and_scales(pair, tmp_path, capsys):
    from weightwright.cli import main

    b, f, base, _ = pair
    assert main(["merge", "stats", str(b), str(f), "--out", str(tmp_path / "st"), "--json"]) == 0
    capsys.readouterr()
    assert (tmp_path / "st" / "delta_stats.json").is_file() and (
        tmp_path / "st" / "delta_stats.csv"
    ).is_file()
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"default": 0.5, "rules": [{"layers": [3], "alpha": 1.0}]}), encoding="utf-8")
    out = tmp_path / "sc"
    args = ["merge", "run", str(b), str(f), "--method", "scales", "--spec", str(spec), "--out", str(out)]
    assert main([*args, "--json"]) == 0
    rec = json.loads(capsys.readouterr().out)["data"]
    assert rec["params"]["default"] == 0.5 and len(_merged(out)) == len(base)
    assert main(["merge", "run", str(b), str(f), "--method", "scales", "--json"]) == 1  # no spec
    capsys.readouterr()
    assert main(["merge", "run", str(b), str(f), "--spec", str(spec), "--json"]) == 1  # spec without scales


def test_cli_plan_and_run(pair, tmp_path, capsys):
    from weightwright.cli import main

    b, f, base, _ = pair
    assert main(["merge", "plan", str(b), str(f), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["base_only"] == 2
    out = tmp_path / "cli-out"
    args = [
        "merge",
        "run",
        str(b),
        str(f),
        "--method",
        "lines",
        "--alpha",
        "0.25",
        "--out",
        str(out),
        "--json",
    ]
    assert main(args) == 0
    rec = json.loads(capsys.readouterr().out)["data"]
    assert rec["params"] == {"alpha": 0.25, "beta": 0.75, "one_d": "merge"}
    assert len(_merged(out)) == len(base)
    assert main(["merge", "plan", "no-such-dir", str(f), "--json"]) == 1
