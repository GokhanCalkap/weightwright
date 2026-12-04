"""LiveCodeBench code generation (``docs/PLAN.md`` §5.3): loader, prompt, code extraction and sandboxed grading.

Data: ``livecodebench/code_generation_lite`` at a pinned revision, one jsonl file per release (v1 … v6). The rows
are read as plain jsonl (the HF loader script is not run). Private tests are stored as base64 → zlib → pickle →
JSON; the pickle holds one string, so it is opened with an unpickler that refuses every global (no code can run).

Prompt and extraction follow lcb_runner at commit 28fef95 (MIT, Copyright (c) 2024 LiveCodeBench): the generic chat
style (``SYSTEM_MESSAGE_GENERIC`` and ``get_generic_question_template_answer``) and ``extract_code`` (text between
the last two lines that contain a code fence). For thinking models the code is taken from the text after
``</think>`` only.

Grading runs ``lcb_grader.py`` (our port of the upstream test harness) in the ``python-grader`` container.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import os
import pickle
import re
import shutil
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from weightwright.bench.sandbox import DockerSandbox, SandboxLimits
from weightwright.errors import IntegrityError, WwError
from weightwright.provenance.hashing import sha256_file

UPSTREAM_COMMIT = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
GRADER_PATH = Path(__file__).resolve().parent / "lcb_grader.py"
TESTS_DIR = "tests"

SYSTEM_MESSAGE_GENERIC = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will "
    "generate a correct Python program that matches the specification and passes all tests."
)
FORMATTING_MESSAGE_WITH_STARTER_CODE = (
    "You will use the following starter code to write the solution to the problem and enclose your code "
    "within delimiters."
)
FORMATTING_WITHOUT_STARTER_CODE = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the "
    "sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, "
    "it reads the inputs, runs the algorithm and writes output to STDOUT."
)

# Upstream defaults for grading (lcb_runner parser: --timeout 6, README: --num_process_evaluate 12).
DEFAULT_TIMEOUT_S = 6
DEFAULT_WORKERS = 12


# ---- data -------------------------------------------------------------------------------------------------------
class _StringOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        raise IntegrityError(f"refusing to unpickle {module}.{name}: test data may only hold strings")


def decode_private_tests(raw: str) -> list[dict[str, Any]]:
    """Private test cases: JSON, or base64 → zlib → pickle (one str) → JSON."""
    try:
        return json.loads(raw)
    except ValueError:
        pass
    blob = zlib.decompress(base64.b64decode(raw.encode("utf-8")))
    inner = _StringOnlyUnpickler(io.BytesIO(blob)).load()
    if not isinstance(inner, str):
        raise IntegrityError(f"private tests unpickled to {type(inner).__name__}, expected str")
    return json.loads(inner)


def safe_name(question_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", question_id)


def normalize_lcb_file(path: Path, release: str, out_dir: Path) -> Iterator[dict[str, Any]]:
    """Stream one release file. Writes ``out_dir/tests/<id>.json.gz`` ({inputs, outputs, fn_name}, public tests
    first as upstream) and yields one item per problem."""
    tests_dir = out_dir / TESTS_DIR
    tests_dir.mkdir(parents=True, exist_ok=True)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            public = json.loads(row["public_test_cases"])
            private = decode_private_tests(row["private_test_cases"])
            meta = json.loads(row["metadata"]) if row.get("metadata") else {}
            tests = public + private
            types = sorted({t["testtype"] for t in tests})
            fn_name = meta.get("func_name")
            payload = {
                "inputs": [t["input"] for t in tests],
                "outputs": [t["output"] for t in tests],
                "fn_name": fn_name,
            }
            fname = safe_name(row["question_id"]) + ".json.gz"
            tpath = tests_dir / fname
            # mtime=0 makes the gzip bytes, and so the recorded hash, reproducible
            with open(tpath, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
                gz.write(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            yield {
                "id": f"lcb/{row['question_id']}",
                "question": row["question_content"],
                "solution": None,
                "answer": None,
                "meta": {
                    "title": row.get("question_title"),
                    "platform": row.get("platform"),
                    "contest_id": row.get("contest_id"),
                    "contest_date": row.get("contest_date"),
                    "difficulty": row.get("difficulty"),
                    "starter_code": row.get("starter_code") or "",
                    "fn_name": fn_name,
                    "release": release,
                    "test_types": types,
                    "n_public": len(public),
                    "n_tests": len(tests),
                    "tests_file": f"{TESTS_DIR}/{fname}",
                    "tests_sha256": sha256_file(tpath),
                },
            }


# ---- prompt and extraction ----------------------------------------------------------------------------------------
def user_prompt(question: str, starter_code: str) -> str:
    prompt = f"### Question:\n{question}\n\n"
    if starter_code:
        prompt += f"### Format: {FORMATTING_MESSAGE_WITH_STARTER_CODE}\n"
        prompt += f"```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {FORMATTING_WITHOUT_STARTER_CODE}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return prompt


def messages(item: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_MESSAGE_GENERIC},
        {"role": "user", "content": user_prompt(item["question"], item["meta"]["starter_code"])},
    ]


def extract_code(answer: str) -> str:
    """lcb_runner ``extract_code`` for chat styles: the lines between the last two lines containing a fence."""
    lines = answer.split("\n")
    idx = [i for i, line in enumerate(lines) if "```" in line]
    if len(idx) < 2:
        return ""
    return "\n".join(lines[idx[-2] + 1 : idx[-1]])


# ---- grading ----------------------------------------------------------------------------------------------------
def prepare_grading(
    work: Path, jobs: list[dict[str, Any]], items_by_id: dict[str, dict], dataset_dir: Path
) -> Path:
    """Write the sandbox input folder: grader script, jobs and the test files the jobs need (hard links)."""
    in_dir = work / "in"
    if in_dir.exists():
        shutil.rmtree(in_dir)
    (in_dir / TESTS_DIR).mkdir(parents=True)
    shutil.copyfile(GRADER_PATH, in_dir / "lcb_grader.py")
    needed = {}
    with open(in_dir / "jobs.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for j in jobs:
            meta = items_by_id[j["id"]]["meta"]
            needed[meta["tests_file"]] = meta["tests_sha256"]
            fh.write(
                json.dumps(
                    {
                        "id": j["id"],
                        "sample": j["sample"],
                        "tests": Path(meta["tests_file"]).name,
                        "code": j["code"],
                    }
                )
                + "\n"
            )
    for rel, digest in sorted(needed.items()):
        src = dataset_dir / rel
        if sha256_file(src) != digest:
            raise IntegrityError(
                f"{src} does not match its recorded hash", fix="re-fetch the livecodebench dataset"
            )
        dst = in_dir / TESTS_DIR / Path(rel).name
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
    return in_dir


def run_grading(
    work: Path,
    image: str,
    workers: int = DEFAULT_WORKERS,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    limits: SandboxLimits | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Grade the prepared jobs in the sandbox. Returns per-answer results and the grader summary."""
    in_dir, out_dir = work / "in", work / "out"
    lim = limits or SandboxLimits(memory="8g", cpus=float(workers), pids=4096)
    box = DockerSandbox(image=image, limits=lim)
    argv = [
        "python",
        "/in/lcb_grader.py",
        "--jobs",
        "/in/jobs.jsonl",
        "--tests",
        "/in/tests",
        "--out",
        "/out/results.jsonl",
        "--workers",
        str(workers),
        "--timeout",
        str(timeout_s),
    ]
    info = box.run(in_dir, out_dir, argv, log_path=work / "grader.log")
    summary_path = out_dir / "results.jsonl.summary.json"
    if info["returncode"] != 0 or not summary_path.exists():
        raise WwError(
            f"LiveCodeBench grader failed (exit {info['returncode']})", fix=f"read {work / 'grader.log'}"
        )
    with open(out_dir / "results.jsonl", encoding="utf-8") as fh:
        results = [json.loads(line) for line in fh if line.strip()]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update(
        sandbox=box.describe(), grader_sha256=sha256_file(GRADER_PATH), upstream_commit=UPSTREAM_COMMIT
    )
    return results, summary
