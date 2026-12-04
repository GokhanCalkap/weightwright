"""M6.2 evaluation suite: loaders, prompts, extraction, graders, splits, sandbox command, assets."""

from __future__ import annotations

import base64
import gzip
import io
import json
import os
import pickle
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

import pytest

from weightwright.bench import assets, evalplus, ifeval, livecodebench, mmlupro, splits, tasks
from weightwright.bench.sandbox import DockerSandbox, SandboxLimits
from weightwright.data import fetch
from weightwright.data.normalize import normalize_ifeval, normalize_mmlu_pro
from weightwright.errors import IntegrityError, SealedError, WwError
from weightwright.provenance.hashing import sha256_file

POSIX = os.name == "posix"


# ---- LiveCodeBench data -------------------------------------------------------------------------------------------
def _encode_private(tests: list[dict]) -> str:
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode()


def test_decode_private_tests_json_and_pickled_string():
    tests = [{"input": "1\n", "output": "2\n", "testtype": "stdin"}]
    assert livecodebench.decode_private_tests(json.dumps(tests)) == tests
    assert livecodebench.decode_private_tests(_encode_private(tests)) == tests


def test_decode_private_tests_refuses_globals():
    class Evil:
        def __reduce__(self):
            return (os.getcwd, ())

    raw = base64.b64encode(zlib.compress(pickle.dumps(Evil()))).decode()
    with pytest.raises(IntegrityError, match="refusing to unpickle"):
        livecodebench.decode_private_tests(raw)
    not_str = base64.b64encode(zlib.compress(pickle.dumps([1, 2]))).decode()
    with pytest.raises(IntegrityError, match="expected str"):
        livecodebench.decode_private_tests(not_str)


def _lcb_row(qid: str, starter: str = "", fn: str | None = None) -> dict:
    pub = [{"input": "1 2\n", "output": "3\n", "testtype": "stdin" if fn is None else "functional"}]
    priv = [{"input": "4 5\n", "output": "9\n", "testtype": pub[0]["testtype"]}]
    return {
        "question_title": "t",
        "question_content": f"Problem {qid}",
        "platform": "atcoder",
        "question_id": qid,
        "contest_id": "c1",
        "contest_date": "2024-01-01T00:00:00",
        "starter_code": starter,
        "difficulty": "easy",
        "public_test_cases": json.dumps(pub),
        "private_test_cases": _encode_private(priv),
        "metadata": json.dumps({"func_name": fn} if fn else {}),
    }


def test_normalize_lcb_file_writes_reproducible_tests(tmp_path):
    src = tmp_path / "test.jsonl"
    src.write_text("\n".join(json.dumps(_lcb_row(q)) for q in ("abc1_a", "abc1/b")) + "\n", encoding="utf-8")
    items = list(livecodebench.normalize_lcb_file(src, "v1", tmp_path / "out1"))
    again = list(livecodebench.normalize_lcb_file(src, "v1", tmp_path / "out2"))
    assert [it["id"] for it in items] == ["lcb/abc1_a", "lcb/abc1/b"]
    assert items[1]["meta"]["tests_file"] == "tests/abc1_b.json.gz"
    assert items[0]["meta"]["tests_sha256"] == again[0]["meta"]["tests_sha256"]  # gzip mtime fixed
    with gzip.open(tmp_path / "out1" / items[0]["meta"]["tests_file"], "rt", encoding="utf-8") as fh:
        t = json.load(fh)
    assert t == {"inputs": ["1 2\n", "4 5\n"], "outputs": ["3\n", "9\n"], "fn_name": None}  # public first
    assert items[0]["meta"]["n_tests"] == 2 and items[0]["meta"]["release"] == "v1"


def test_fetch_streaming_livecodebench(settings, tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "test.jsonl"
    raw.parent.mkdir()
    raw.write_text(json.dumps(_lcb_row("x1", "class Solution:\n", "f")) + "\n", encoding="utf-8")
    src = {
        "repo_id": "fake/lcb", "revision": "0" * 40, "licence": "mit", "licence_source": "test",
        "upstream": "u", "format": "livecodebench", "split": "test",
        "files": [{"path": "test.jsonl", "sha256": sha256_file(raw), "size": raw.stat().st_size, "release": "v1"}],
    }  # fmt: skip
    monkeypatch.setattr(fetch, "list_sources", lambda: {"fake": src})

    def dl(repo_id, path, revision, cache_dir):
        return raw

    rec = fetch.fetch_dataset("fake", settings, downloader=dl)
    assert rec["n_items"] == 1
    item = fetch.load_items(settings, "fake")[0]
    assert item["meta"]["fn_name"] == "f" and item["meta"]["test_types"] == ["functional"]
    assert (fetch.dataset_dir(settings, "fake") / item["meta"]["tests_file"]).is_file()


# ---- LiveCodeBench prompt and extraction ----------------------------------------------------------------------------
def test_lcb_prompt_matches_upstream_template():
    with_starter = livecodebench.user_prompt("Q", "class Solution:\n    def f(self):\n        ")
    assert with_starter.startswith("### Question:\nQ\n\n### Format: You will use the following starter code")
    assert "```python\nclass Solution:\n    def f(self):\n        \n```\n\n" in with_starter
    assert with_starter.endswith("### Answer: (use the provided format with backticks)\n\n")
    plain = livecodebench.user_prompt("Q", "")
    assert "### Format: Read the inputs from stdin solve the problem" in plain
    assert "```python\n# YOUR CODE HERE\n```\n\n" in plain
    msgs = livecodebench.messages({"question": "Q", "meta": {"starter_code": ""}})
    assert msgs[0]["role"] == "system" and msgs[0]["content"].startswith(
        "You are an expert Python programmer."
    )


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        ("text\n```python\nprint(1)\n```\nmore", "print(1)"),
        ("```python\na=1\n```\n then\n```python\nb=2\nc=3\n```", "b=2\nc=3"),
        ("no code", ""),
        ("```python\nunclosed", ""),
    ],
)
def test_lcb_extract_code(answer, code):
    assert livecodebench.extract_code(answer) == code


def test_answer_text_strips_thinking():
    assert tasks.answer_text("<think>\n```x```\n</think>\n\nfinal", True) == ("final", False)
    assert tasks.answer_text("still thinking ...", True) == ("", True)
    assert tasks.answer_text("plain answer", False) == ("plain answer", False)


# ---- LiveCodeBench grader port (runs the script directly; POSIX only: SIGALRM) ---------------------------------
@pytest.mark.skipif(not POSIX, reason="the grader uses SIGALRM (Linux; runs in WSL and in the container)")
def test_lcb_grader_port_verdicts(tmp_path):
    from weightwright.bench.selftest import CALL_TESTS, LCB_CASES, STDIN_TESTS

    tdir = tmp_path / "tests"
    tdir.mkdir()
    for name, t in (("stdin", STDIN_TESTS), ("call", CALL_TESTS)):
        with gzip.open(tdir / f"{name}.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(t, fh)
    cases = [c for c in LCB_CASES if not c[0].startswith("hostile")]  # hostile ones need the container
    jobs = tmp_path / "jobs.jsonl"
    jobs.write_text(
        "".join(
            json.dumps({"id": n, "sample": 0, "tests": f"{t}.json.gz", "code": c}) + "\n"
            for n, t, c, _ in cases
        ),
        encoding="utf-8",
    )
    out = tmp_path / "results.jsonl"
    cmd = [sys.executable, str(livecodebench.GRADER_PATH), "--jobs", str(jobs), "--tests", str(tdir),
           "--out", str(out), "--workers", "4", "--timeout", "2"]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    got = {json.loads(line)["id"]: json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()}
    for name, _, _, expected in cases:
        assert got[name]["passed"] is expected, (name, got[name])
    assert got["stdin_slow"]["results"] == [-3]
    assert got["stdin_wrong"]["results"] == [-2]
    assert got["stdin_crash"]["results"] == [-4]
    assert got["call_missing_method"]["results"] == [-4]
    # resume: a second run skips finished answers
    subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    assert len(out.read_text(encoding="utf-8").splitlines()) == len(cases)


# ---- sandbox ------------------------------------------------------------------------------------------------------
def test_sandbox_refuses_unpinned_image():
    with pytest.raises(WwError, match="not pinned"):
        DockerSandbox(image="python:3.12-slim")


def test_sandbox_command_is_locked_down(tmp_path):
    box = DockerSandbox(
        image=assets.image("python-grader"), limits=SandboxLimits(memory="2g", cpus=2, pids=64)
    )
    cmd = box.command(tmp_path / "in", tmp_path / "out", ["python", "-V"], env={"A": "1"})
    joined = " ".join(cmd)
    for flag in ("--network none", "--cap-drop ALL", "--read-only", "no-new-privileges", "--user 65534:65534",
                 "--memory 2g", "--memory-swap 2g", "--pids-limit 64", ":/in:ro", "-e A=1"):  # fmt: skip
        assert flag in joined, flag
    assert cmd[-7:] == [
        assets.image("python-grader"),
        "sh",
        "-c",
        'umask 0000 && exec "$@"',
        "sh",
        "python",
        "-V",
    ]


def test_pinned_images_and_assets():
    for name, img in assets.list_images().items():
        assert "@sha256:" in img["image"] and len(img["image"].split("@sha256:")[1]) == 64, name
    for name, a in assets.list_assets().items():
        assert len(a["sha256"]) == 64 and a["url"].startswith("https://"), name


# ---- assets -------------------------------------------------------------------------------------------------------
def _fake_assets(monkeypatch, entries):
    monkeypatch.setattr(assets, "_assets", lambda: entries)


def test_fetch_asset_zip_and_gunzip(settings, tmp_path, monkeypatch):
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("punkt_tab/english/x.txt", "data")
    zbytes = zbuf.getvalue()
    gbytes = gzip.compress(b'{"task_id": "T/0"}\n', mtime=0)
    import hashlib

    entries = {
        "z": {"url": "https://x/z.zip", "sha256": hashlib.sha256(zbytes).hexdigest(),
              "unpack": {"kind": "zip", "into": "nltk_data/tokenizers"}},
        "g": {"url": "https://x/g.jsonl.gz", "sha256": hashlib.sha256(gbytes).hexdigest(),
              "unpack": {"kind": "gunzip", "into": "ev/g.jsonl",
                         "sha256": hashlib.sha256(b'{"task_id": "T/0"}\n').hexdigest()}},
    }  # fmt: skip
    _fake_assets(monkeypatch, entries)
    blobs = {"https://x/z.zip": zbytes, "https://x/g.jsonl.gz": gbytes}

    def dl(url, dest):
        dest.write_bytes(blobs[url])

    assets.fetch_asset("z", settings, downloader=dl)
    assets.fetch_asset("g", settings, downloader=dl)
    assert (assets.asset_path(settings, "z") / "punkt_tab/english/x.txt").read_text() == "data"
    assert assets.asset_path(settings, "g").read_bytes() == b'{"task_id": "T/0"}\n'
    blobs["https://x/z.zip"] = b"tampered"
    (assets.assets_dir(settings) / "z" / "z.zip").write_bytes(b"old")  # force a re-download
    with pytest.raises(IntegrityError, match="pinned"):
        assets.fetch_asset("z", settings, downloader=dl)


def test_fetch_asset_refuses_zip_slip(settings, monkeypatch):
    import hashlib

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("../../escape.txt", "x")
    zbytes = zbuf.getvalue()
    _fake_assets(monkeypatch, {"z": {"url": "https://x/z.zip", "sha256": hashlib.sha256(zbytes).hexdigest(),
                                     "unpack": {"kind": "zip", "into": "t"}}})  # fmt: skip
    with pytest.raises(IntegrityError, match="escapes"):
        assets.fetch_asset("z", settings, downloader=lambda url, dest: dest.write_bytes(zbytes))


# ---- MMLU-Pro -----------------------------------------------------------------------------------------------------
def _mmlu_rows(n_per_cat: dict[str, int]) -> list[dict]:
    rows, qid = [], 0
    for cat, n in n_per_cat.items():
        for _ in range(n):
            rows.append({"question_id": qid, "question": f"q{qid}", "options": ["a", "b", "c", "N/A"],
                         "answer": "B", "answer_index": 1, "cot_content": "", "category": cat, "src": "s"})  # fmt: skip
            qid += 1
    return rows


def test_mmlu_normalize_prompt_and_grade():
    item = next(normalize_mmlu_pro(_mmlu_rows({"math": 1}), "test"))
    assert item["id"] == "mmlu-pro/test/00000" and item["meta"]["options"] == ["a", "b", "c"]
    msg = mmlupro.user_message(item)
    assert msg.startswith("The following are multiple choice questions (with answers) about math. Think step")
    assert "Question: q0\nOptions: A. a\nB. b\nC. c\n" in msg and msg.endswith(
        "Answer: Let's think step by step.\n\n"
    )
    assert mmlupro.grade("... so **the answer is (B)**", item)["correct"]
    g = mmlupro.grade("I pick D", item)  # D is not an option here
    assert g["pred"] == "D" and g["pattern"] == 3 and not g["correct"]
    assert mmlupro.grade("no letter here", item)["no_answer"]
    assert mmlupro.extract("Answer: C\nmore text") == ("C", 2)


def test_mmlu_normalize_rejects_inconsistent_answer():
    rows = _mmlu_rows({"math": 1})
    rows[0]["answer"] = "C"
    with pytest.raises(ValueError):
        list(normalize_mmlu_pro(rows, "test"))


def test_mmlu_stratified_is_proportional_disjoint_deterministic():
    items = list(normalize_mmlu_pro(_mmlu_rows({"math": 600, "law": 300, "history": 100}), "test"))
    a = mmlupro.stratified(items, 100, "s")
    assert a == mmlupro.stratified(list(reversed(items)), 100, "s")
    by = {it["id"]: it["meta"]["category"] for it in items}
    counts = {c: sum(by[i] == c for i in a) for c in ("math", "law", "history")}
    assert counts == {"math": 60, "law": 30, "history": 10}
    b = mmlupro.stratified(items, 100, "t", exclude=set(a))
    assert not set(a) & set(b) and len(b) == 100


# ---- IFEval -------------------------------------------------------------------------------------------------------
def _ifeval_item(ids, kwargs, prompt="Write something."):
    return next(
        normalize_ifeval([{"key": 7, "prompt": prompt, "instruction_id_list": ids, "kwargs": kwargs}])
    )


def test_ifeval_strict_and_loose():
    item = _ifeval_item(["change_case:english_lowercase", "keywords:existence"], [{}, {"keywords": ["rain"]}])
    assert item["id"] == "ifeval/00007"
    good = ifeval.grade("the rain is quiet today.", item)
    assert good["prompt_strict"] and good["inst_strict"] == [True, True]
    bad = ifeval.grade("The sun is out.", item)
    assert bad["inst_strict"] == [False, False] and not bad["correct"]
    # loose drops a first line such as "Sure! Here it is:"
    item2 = _ifeval_item(["change_case:english_lowercase"], [{}])
    resp = "Sure, Here It Is:\nthe rain falls."
    g = ifeval.grade(resp, item2)
    assert not g["prompt_strict"] and g["prompt_loose"]
    s = ifeval.summarize([good, bad])
    assert s["prompt_strict"] == 0.5 and s["inst_strict"] == 0.5 and s["instructions"] == 4


def test_ifeval_empty_response_fails():
    item = _ifeval_item(["detectable_format:number_bullet_lists"], [{"num_bullets": 0}])
    assert not ifeval.grade("   ", item)["correct"]


# ---- EvalPlus -----------------------------------------------------------------------------------------------------
def test_evalplus_items_prompt_and_files(tmp_path):
    data = tmp_path / "HumanEvalPlus.jsonl"
    rows = [{"task_id": f"HumanEval/{i}", "prompt": f"def f{i}():\n    '''doc'''\n", "entry_point": f"f{i}",
             "canonical_solution": "    return 1\n"} for i in range(2)]  # fmt: skip
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    items = evalplus.load_items(data, "humanevalplus")
    assert items[0]["id"] == "humanevalplus/HumanEval/0"
    prompt = evalplus.user_prompt(items[0]["question"])
    assert prompt.startswith(evalplus.INSTRUCTION_PREFIX + "\n```\ndef f0():")
    answers = [{"id": it["id"], "sample": s, "text": "x"} for it in items for s in (0, 1)]
    with pytest.raises(WwError, match="both release files"):
        evalplus.prepare_grading(tmp_path / "w", "humanevalplus", {"humanevalplus": data}, answers)
    mbpp = tmp_path / "MbppPlus.jsonl"
    mbpp.write_text("", encoding="utf-8")
    in_dir = evalplus.prepare_grading(
        tmp_path / "w", "humanevalplus", {"humanevalplus": data, "mbppplus": mbpp}, answers
    )
    assert (in_dir / "MbppPlus.jsonl").exists() and (in_dir / "HumanEvalPlus.jsonl").exists()
    lines = (in_dir / "samples_1.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["task_id"] for x in lines] == ["HumanEval/0", "HumanEval/1"]
    script = evalplus.grading_script("humanevalplus", [0, 1], 4)
    assert (
        "--dataset humaneval" in script
        and "--min_time_limit 1.0" in script
        and "samples_1-sanitized" in script
    )
    per = evalplus.per_answer(
        {0: {"eval": {"HumanEval/0": [{"base_status": "pass", "plus_status": "fail"}]}}}, "humanevalplus"
    )
    assert per[("humanevalplus/HumanEval/0", 0)] == {
        "base_status": "pass", "plus_status": "fail", "base_pass": True, "plus_pass": False,
    }  # fmt: skip


# ---- tasks: jobs and in-process grading -----------------------------------------------------------------------------
class FakeTokenizer:
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        body = "|".join(f"{m['role']}:{m['content']}" for m in msgs)
        return body + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")


def test_task_job_uses_suite_engine_and_mode():
    task, mode = tasks.get_task("gsm8k"), tasks.get_mode("think-general")
    items = [{"id": "gsm8k/test/00001", "question": "1+1?", "answer": "2", "meta": {}}]
    job = tasks.task_job(task, mode, FakeTokenizer(), "/m", items, [0, 1])
    assert job["engine"]["enable_prefix_caching"] is False
    assert job["engine"]["kv_cache_memory_bytes"] == 2 * 2**30 and job["engine"]["max_num_seqs"] == 32
    assert job["max_tokens"] == 32768 and job["engine"]["max_model_len"] == 32768 + tasks.PROMPT_ROOM
    assert job["sampling"]["temperature"] == 1.0 and job["suite_task"] == "gsm8k"
    assert job["items"][0]["prompt"].endswith("<think>\n") and "\\boxed{}" in job["items"][0]["prompt"]
    assert len(job["items"][0]["seeds"]) == 2


def test_grade_rows_gsm8k_and_mmlu_in_process(tmp_path):
    mode = tasks.get_mode("think-general")
    g_items = [{"id": "gsm8k/test/00001", "question": "q", "answer": "2", "meta": {}}]
    rows = [
        {"id": "gsm8k/test/00001", "sample": 0, "seed": 1, "n_tokens": 10, "finish": "stop",
         "text": "think \\boxed{3}</think>So \\boxed{2}"},
        {"id": "gsm8k/test/00001", "sample": 1, "seed": 2, "n_tokens": 32768, "finish": "length",
         "text": "endless \\boxed{2}"},
    ]  # fmt: skip
    graded, _ = tasks.grade_rows(tasks.get_task("gsm8k"), mode, rows, g_items, [0, 1], tmp_path)
    assert [g["correct"] for g in graded] == [True, False]
    assert graded[1]["think_open"] and graded[1]["cut"] and "_answer" not in graded[0]
    summ = tasks.summarize(tasks.get_task("gsm8k"), graded)
    assert summ["accuracy"]["mean"] == 0.5 and summ["think_open_share"]["mean"] == 0.5
    m_item = next(normalize_mmlu_pro(_mmlu_rows({"law": 1}), "test"))
    m_rows = [{"id": m_item["id"], "sample": 0, "seed": 1, "n_tokens": 5, "finish": "stop",
               "text": "The answer is (B)"}]  # fmt: skip
    mg, _ = tasks.grade_rows(
        tasks.get_task("mmlu-pro"), tasks.get_mode("nothink"), m_rows, [m_item], [0], tmp_path
    )
    assert mg[0]["correct"] and mg[0]["pattern"] == 1


# ---- splits -------------------------------------------------------------------------------------------------------
def test_suite_splits_deterministic_and_sealed():
    lcb_items = [{"id": f"lcb/q{i}", "meta": {"release": "v6" if i >= 880 else "v1"}} for i in range(1055)]
    ss = splits.build("lcb", lcb_items)
    assert ss.sizes() == {"sealed": 440, "dev": 440, "sealed_v6": 175}
    assert ss.hashes() == splits.build("lcb", list(reversed(lcb_items))).hashes()
    with pytest.raises(SealedError):
        ss.ids("sealed_v6")
    gsm = [{"id": f"gsm8k/train/{i:05d}"} for i in range(1000)] + [
        {"id": f"gsm8k/test/{i:05d}"} for i in range(50)
    ]
    g = splits.build("gsm8k", gsm)
    assert g.sizes() == {"sealed": 50, "dev": 500} and all(i.startswith("gsm8k/train/") for i in g.ids("dev"))
    ife = splits.build("ifeval", [{"id": f"ifeval/{i:05d}"} for i in range(541)])
    assert ife.sizes() == {"sealed": 271, "dev": 270}
    he = splits.build("humanevalplus", [{"id": f"humanevalplus/HumanEval/{i}"} for i in range(5)])
    assert he.sealed == set() and len(he.ids("dev")) == 5


def test_suite_split_round_trip(tmp_path):
    ss = splits.build("ifeval", [{"id": f"ifeval/{i:05d}"} for i in range(541)])
    ss.save(tmp_path / "s.json")
    from weightwright.data.splits import SplitSet

    back = SplitSet.load(tmp_path / "s.json")
    assert back.hashes() == ss.hashes() and back.sealed == {"sealed"}


def test_tasks_registry_complete():
    assert set(tasks.TASKS) == {"lcb", "humanevalplus", "mbppplus", "ifeval", "mmlu-pro", "gsm8k"}
    for t in tasks.TASKS.values():
        assert set(t.default_mode) == {"on", "off"}
        assert all(m in tasks.MODES for m in t.default_mode.values())
    assert Path(livecodebench.GRADER_PATH).is_file()
