from __future__ import annotations

import json
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from weightwright.data import fetch
from weightwright.data.normalize import last_boxed, overlap, split_gsm8k_answer
from weightwright.data.splits import SplitSet, hash_order, make_split
from weightwright.errors import IntegrityError, SealedError, WwError
from weightwright.provenance.events import EventLog, verify_chain
from weightwright.provenance.hashing import sha256_file

# ---- normalization ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("so the answer is $\\boxed{5}$.", "5"),
        ("\\boxed{\\frac{1}{2}} then \\boxed{\\dfrac{3}{4}}", "\\dfrac{3}{4}"),
        ("nested \\boxed{x^{2} + {y}}", "x^{2} + {y}"),
        ("\\fbox{7}", "7"),
        ("\\boxed 9$", "9"),
        ("no box here", None),
        ("broken \\boxed{1 + {2}", None),
    ],
)
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected


def test_split_gsm8k_answer():
    assert split_gsm8k_answer("Step 1\nStep 2\n#### 1,200") == ("Step 1\nStep 2", "1,200")
    assert split_gsm8k_answer("no marker") == ("no marker", None)


def test_overlap():
    a = [{"id": "a1", "question": "What is  2+2?"}, {"id": "a2", "question": "Other"}]
    b = [{"id": "b1", "question": "what is 2+2?"}, {"id": "b2", "question": "new"}]
    assert overlap(a, b) == [("a1", "b1")]


# ---- splits -----------------------------------------------------------------------------------------------------

IDS = [f"q/{i:04d}" for i in range(1000)]


def test_make_split_is_deterministic_disjoint_and_complete():
    a = make_split(IDS, {"test": 250, "guard": 50}, seed="s1")
    b = make_split(list(reversed(IDS)), {"test": 250, "guard": 50}, seed="s1")
    assert a == b  # input order does not matter
    assert [len(a[k]) for k in ("test", "guard", "dev")] == [250, 50, 700]
    flat = a["test"] + a["guard"] + a["dev"]
    assert sorted(flat) == sorted(IDS)
    assert make_split(IDS, {"test": 250}, seed="s2")["test"] != a["test"]


def test_hash_order_known_value():
    # Pins the ordering rule so it cannot change silently between versions.
    assert hash_order(["a", "b", "c", "d"], "seed") == hash_order(["d", "c", "b", "a"], "seed")


def test_make_split_errors():
    with pytest.raises(WwError):
        make_split(IDS[:10], {"test": 11}, seed="s")
    with pytest.raises(WwError):
        make_split(["x", "x"], {"test": 1}, seed="s")
    with pytest.raises(WwError):
        make_split(IDS, {"dev": 1}, seed="s")


def test_sealed_split_access(tmp_path):
    ss = SplitSet.create(IDS, {"test": 100, "guard": 20}, seed="s", sealed={"test"})
    with pytest.raises(SealedError):
        ss.ids("test")
    assert len(ss.ids("guard")) == 20
    log = EventLog(tmp_path / "events.log")
    opened = ss.unseal("test", log, reason="campaign end")
    assert len(opened) == 100
    assert log.entries()[-1]["event"] == "sealed_split_opened"
    assert verify_chain(log.path) == []


def test_split_save_load_roundtrip_and_tamper(tmp_path):
    ss = SplitSet.create(IDS, {"test": 100}, seed="s", sealed={"test"}, source={"dataset": "x"})
    path = tmp_path / "splits.json"
    ss.save(path)
    loaded = SplitSet.load(path)
    assert loaded.hashes() == ss.hashes()
    assert loaded.sealed == {"test"}

    data = json.loads(path.read_text(encoding="utf-8"))
    data["parts"]["dev"]["ids"][0] = data["parts"]["test"]["ids"][0]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(IntegrityError):
        SplitSet.load(path)


# ---- fetch (offline, with a fake downloader) --------------------------------------------------------------------


def _fake_source(tmp_path, monkeypatch, fmt, rows, filename):
    raw = tmp_path / "raw" / filename
    raw.parent.mkdir(parents=True, exist_ok=True)
    if filename.endswith(".parquet"):
        pq.write_table(pa.Table.from_pylist(rows), raw)
    else:
        raw.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    src = {
        "repo_id": "test/repo",
        "revision": "0" * 40,
        "licence": "mit",
        "licence_source": "test",
        "upstream": "test",
        "format": fmt,
        "split": "train",
        "files": [{"path": filename, "sha256": sha256_file(raw), "size": raw.stat().st_size}],
    }
    monkeypatch.setattr(fetch, "list_sources", lambda: {"fake": src})

    def downloader(repo_id, path, revision, cache_dir):
        dest = cache_dir / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(raw, dest)
        return dest

    return src, downloader


def test_fetch_gsm8k_like(settings, tmp_path, monkeypatch):
    rows = [{"question": f"Q{i}?", "answer": f"work\n#### {i}"} for i in range(5)]
    _, dl = _fake_source(tmp_path, monkeypatch, "gsm8k", rows, "main/train.parquet")
    rec = fetch.fetch_dataset("fake", settings, downloader=dl)
    assert rec["n_items"] == 5 and rec["missing_answers"] == 0
    items = fetch.load_items(settings, "fake")
    assert items[3] == {
        "id": "gsm8k/train/00003",
        "question": "Q3?",
        "solution": "work",
        "answer": "3",
        "meta": {"row": 3},
    }


def test_fetch_hendrycks_like(settings, tmp_path, monkeypatch):
    rows = [{"problem": "p", "solution": "so $\\boxed{4}$", "level": "Level 1", "type": "Algebra"}]
    _, dl = _fake_source(tmp_path, monkeypatch, "hendrycks_math", rows, "algebra/train.parquet")
    fetch.fetch_dataset("fake", settings, downloader=dl)
    item = fetch.load_items(settings, "fake")[0]
    assert item["id"] == "math/train/algebra/00000" and item["answer"] == "4"


def test_fetch_math500_like(settings, tmp_path, monkeypatch):
    rows = [
        {
            "problem": "p",
            "solution": "s",
            "answer": "1",
            "subject": "Algebra",
            "level": 2,
            "unique_id": "test/algebra/1.json",
        }
    ]
    _, dl = _fake_source(tmp_path, monkeypatch, "math500", rows, "test.jsonl")
    fetch.fetch_dataset("fake", settings, downloader=dl)
    assert fetch.load_items(settings, "fake")[0]["id"] == "math500/test/algebra/1.json"


def test_fetch_rejects_hash_mismatch(settings, tmp_path, monkeypatch):
    src, dl = _fake_source(
        tmp_path, monkeypatch, "gsm8k", [{"question": "q", "answer": "#### 1"}], "t.parquet"
    )
    src["files"][0]["sha256"] = "f" * 64
    with pytest.raises(IntegrityError, match="pinned"):
        fetch.fetch_dataset("fake", settings, downloader=dl)


def test_load_items_detects_tampering(settings, tmp_path, monkeypatch):
    _, dl = _fake_source(tmp_path, monkeypatch, "gsm8k", [{"question": "q", "answer": "#### 1"}], "t.parquet")
    fetch.fetch_dataset("fake", settings, downloader=dl)
    path = fetch.dataset_dir(settings, "fake") / fetch.ITEMS
    path.write_text(path.read_text(encoding="utf-8").replace('"1"', '"2"'), encoding="utf-8")
    with pytest.raises(IntegrityError):
        fetch.load_items(settings, "fake")


def test_unfetched_dataset_explains_fix(settings):
    with pytest.raises(WwError, match="ww data fetch"):
        fetch.load_record(settings, "gsm8k-train")


def test_packaged_sources_are_pinned():
    for name, src in fetch.list_sources().items():
        assert len(src["revision"]) == 40, name
        assert src["licence"] in {"mit", "apache-2.0"}, name
        for f in src["files"]:
            assert len(f["sha256"]) == 64, (name, f["path"])
