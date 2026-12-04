"""M6 repair: generation probe on problems outside the evaluation sets (config, item selection, metrics, pairwise
differences, report) and the SVAMP normalizer. No GPU, no model."""

from __future__ import annotations

import json

import numpy as np
import pytest

from weightwright.data import fetch, normalize
from weightwright.errors import WwError
from weightwright.repair import genprobe as gp


def test_svamp_normalizer_and_source():
    rows = [
        {"ID": "chal-1", "Body": " Tom has 3 apples. ", "Question": "How many after 2 more?",
         "Equation": "( 3.0 + 2.0 )", "Answer": "5.0", "Type": "Addition"},
        {"ID": "chal-2", "Body": "A rope is 7 m long.", "Question": "Half of it is how long?",
         "Equation": "( 7.0 / 2.0 )", "Answer": 3.5, "Type": "Common-Division"},
    ]  # fmt: skip
    a, b = normalize.normalize_svamp(rows, "train")
    assert a["id"] == "svamp/train/00000" and a["question"] == "Tom has 3 apples. How many after 2 more?"
    assert a["answer"] == "5" and b["answer"] == "3.5" and b["meta"]["source_id"] == "chal-2"
    assert normalize.svamp_answer("1,200.0") == "1200" and normalize.svamp_answer("") is None
    src = fetch.get_source("svamp")
    assert src["licence"] == "mit" and src["format"] == "svamp" and len(src["files"]) == 2
    assert fetch._normalize(src, "data/test-00000-of-00001.parquet", rows)[0]["id"] == "svamp/test/00000"


def test_config_refuses_evaluation_and_training_sets(tmp_path):
    p = tmp_path / "config.json"

    def cfg(**kw):
        p.write_text(json.dumps(kw), encoding="utf-8")
        return gp.read_config(p)

    assert cfg(dataset="svamp", samples=4, n_items=100) == {"dataset": "svamp", "n_items": 100, "samples": 4}
    assert cfg(dataset="svamp", samples=1)["n_items"] is None
    for name in ("gsm8k-test", "gsm8k-train", "math-train", "ifeval", "math500", "gsm8k"):
        with pytest.raises(WwError, match="refused"):
            cfg(dataset=name, samples=4)
    for bad in (
        {"dataset": "asdiv", "samples": 4},
        {"dataset": "svamp"},
        {"dataset": "svamp", "samples": 0},
        {"dataset": "svamp", "samples": 17},
        {"dataset": "svamp", "samples": 4, "n_items": 0},
        {"dataset": "svamp", "samples": 4, "extra": 1},
    ):
        with pytest.raises(WwError):
            cfg(**bad)


def test_select_items_is_fixed_and_sorted():
    items = [{"id": f"svamp/train/{i:05d}", "answer": str(i)} for i in range(50)]
    assert gp.select_items(items, None, "svamp") == items and gp.select_items(items, 50, "svamp") == items
    a = gp.select_items(items, 10, "svamp")
    assert a == gp.select_items(list(reversed(items)), 10, "svamp") and len(a) == 10
    assert [it["id"] for it in a] == sorted(it["id"] for it in a)
    with pytest.raises(WwError, match="asked 51"):
        gp.select_items(items, 51, "svamp")
    with pytest.raises(WwError, match="without an answer"):
        gp.select_items([*items, {"id": "x", "answer": None}], None, "svamp")


def _rows(answers: dict[str, list[str]]):
    """Graded and raw rows for texts per item (strict grade computed like the suite does)."""
    from weightwright.domains import math as mathd

    gold = {"a": "5", "b": "12"}
    graded, raw = [], []
    for i, texts in answers.items():
        for s, text in enumerate(texts):
            pred = mathd.extract_answer(text)
            graded.append(
                {"id": i, "slot": s, "pred": pred, "correct": mathd.is_correct(pred, gold[i]), "cut": s == 1,
                 "loop_fired_at_tokens": None, "n_tokens": 10 + s}
            )  # fmt: skip
            raw.append({"id": i, "sample": s, "text": text})
    return graded, raw, [{"id": "a", "answer": "5"}, {"id": "b", "answer": "12"}]


def test_variant_metrics_strict_lenient_and_boxed():
    graded, raw, items = _rows(
        {
            "a": ["so \\boxed{5}", "The answer is 5."],  # second: right, not boxed
            "b": ["\\boxed{13}", "\\boxed{12.0}"],  # first: boxed, wrong
        }
    )
    m = gp.variant_metrics(graded, raw, items, 2)
    assert m["strict"] == pytest.approx(0.5) and m["lenient"] == pytest.approx(0.75)
    assert m["boxed_share"] == pytest.approx(0.75) and m["accuracy_when_boxed"] == pytest.approx(2 / 3)
    assert (
        m["cut_share"] == pytest.approx(0.5)
        and m["loop_share"] == 0
        and m["mean_tokens"] == pytest.approx(10.5)
    )
    assert m["per_item"] == {"strict": [0.5, 0.5], "lenient": [1.0, 0.5]} and m["answers"] == 4
    with pytest.raises(WwError, match="do not cover"):
        gp.variant_metrics(graded[:-1], raw, items, 2)


def test_pairwise_differences_are_paired():
    rng = np.random.default_rng(0)
    base = rng.random(400)
    per = {
        "base": {"strict": base.tolist(), "lenient": base.tolist()},
        "plus": {"strict": (base + 0.05).tolist(), "lenient": base.tolist()},
        "third": {"strict": (base - 0.02).tolist(), "lenient": (base + 0.01).tolist()},
    }
    pairs = gp.pairwise(per, 2000, 1)
    assert [(p["a"], p["b"]) for p in pairs] == [("plus", "base"), ("third", "base"), ("third", "plus")]
    p = pairs[0]
    # A constant shift has no spread in a paired comparison.
    assert p["strict"]["value"] == pytest.approx(0.05) and p["strict"]["ci95"] == pytest.approx([0.05, 0.05])
    assert p["lenient"]["value"] == pytest.approx(0.0)
    assert pairs[2]["strict"]["value"] == pytest.approx(-0.07)
    assert gp.pairwise({"only": per["base"]}, 10, 1) == []


def test_report_and_slug():
    assert (
        gp.slug(3, "upper@0.3+top64@1.5") == "v03-upper-0.3-top64-1.5" and gp.slug(0, "+++") == "v00-variant"
    )
    v = {"name": "base", "strict": 0.8, "lenient": 0.85, "boxed_share": 0.9, "accuracy_when_boxed": None,
         "cut_share": 0.0, "loop_share": 0.0, "mean_tokens": 120.0, "seconds": 300.0}  # fmt: skip
    r = {
        "dataset": {"name": "svamp", "n_items": 1000},
        "samples": 4,
        "workspace": "ws",
        "editor": "m",
        "variants": [v, {**v, "name": "cand", "accuracy_when_boxed": 0.9}],
        "pairs": [{"a": "cand", "b": "base", "strict": {"value": 0.01, "ci95": [-0.01, 0.03]},
                   "lenient": {"value": 0.0, "ci95": [-0.02, 0.02]}}],
    }  # fmt: skip
    text = "\n".join(gp.report_lines(r))
    assert "| base | 80.0 | 85.0 | 90.0 | - |" in text and "| cand | base | +1.0 (-1.0 … +3.0) |" in text
    assert "not evidence" in text


def test_genprobe_refuses_existing_output(tmp_path):
    pytest.importorskip("torch")  # run_genprobe imports torch before it checks its arguments
    from weightwright.config.settings import Settings

    settings = Settings(data_dir=tmp_path, data_dir_source="flag", config_file=tmp_path / "c.toml")
    (tmp_path / "result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(WwError, match="already exists"):
        gp.run_genprobe(settings, workspace=tmp_path, variants=tmp_path / "v.json", config=tmp_path / "c.json",
                        out=tmp_path / "result.json")  # fmt: skip
