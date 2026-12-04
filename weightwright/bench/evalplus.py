"""HumanEval+ and MBPP+ (EvalPlus, Apache-2.0): items, prompt and grading with upstream evalplus in its container.

Items come from the pinned release files (``assets.json``: HumanEvalPlus v0.1.10, MbppPlus v0.2.0); the same files
are handed to evalplus through ``HUMANEVAL_OVERRIDE_PATH`` / ``MBPP_OVERRIDE_PATH``, so it never downloads data.

Prompt: evalplus' chat instruction (``make_raw_chat_prompt``) as a plain user turn. Upstream also pre-fills the
assistant turn with a response prefix and an open code fence; that conflicts with a thinking block, so it is left out
(recorded deviation). The answer text after ``</think>`` goes to ``evalplus.sanitize`` (upstream code extraction) and
then ``evalplus.evaluate``, both inside the container.

Timing: evalplus measures reference runtimes on this machine and gives each test ``max(min_time_limit, 4 x ref)``.
``min_time_limit`` and the worker count are fixed here and recorded; the ground-truth cache is kept with the run.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from weightwright.bench.sandbox import DockerSandbox, SandboxLimits
from weightwright.errors import WwError

INSTRUCTION_PREFIX = (
    "Please provide a self-contained Python script that solves the following problem "
    "in a markdown code block:"
)
DATASETS = {
    # name: (asset, evalplus --dataset, override env var, file name inside the sandbox)
    "humanevalplus": ("humanevalplus", "humaneval", "HUMANEVAL_OVERRIDE_PATH", "HumanEvalPlus.jsonl"),
    "mbppplus": ("mbppplus", "mbpp", "MBPP_OVERRIDE_PATH", "MbppPlus.jsonl"),
}
MIN_TIME_LIMIT_S = 1.0  # v0.3.1 default (master changed it to 4.0); always passed explicitly
GT_TIME_LIMIT_FACTOR = 4.0
DEFAULT_WORKERS = 12


def load_items(path: Path, name: str) -> list[dict[str, Any]]:
    """Normalized items from a release file: question = the task prompt (function signature and docstring)."""
    items = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            items.append(
                {
                    "id": f"{name}/{row['task_id']}",
                    "question": row["prompt"],
                    "solution": row.get("canonical_solution"),
                    "answer": None,
                    "meta": {"task_id": row["task_id"], "entry_point": row["entry_point"]},
                }
            )
    return items


def user_prompt(task_prompt: str) -> str:
    return f"{INSTRUCTION_PREFIX}\n```\n{task_prompt.strip()}\n```\n"


def messages(item: dict[str, Any]) -> list[dict[str, str]]:
    return [{"role": "user", "content": user_prompt(item["question"])}]


def release_files(settings: Any) -> dict[str, Path]:
    """Paths of both pinned release files ({dataset name: path})."""
    from weightwright.bench.assets import asset_path

    return {n: asset_path(settings, spec[0]) for n, spec in DATASETS.items()}


def prepare_grading(
    work: Path, name: str, data_files: dict[str, Path], answers: list[dict[str, Any]]
) -> Path:
    """Write the sandbox input folder. ``answers``: {"id", "sample", "text"} with the post-thinking answer text.

    ``data_files`` must hold the release files of both datasets: ``evalplus.sanitize`` loads HumanEval+ and MBPP+
    whatever the dataset, and would try to download a file that is not overridden (no network in the sandbox).

    evalplus scores one samples file per run and expects every task in it, so one file per sample slot is written
    (``samples_<slot>.jsonl``) with all tasks of the release file; tasks without an answer (a subset run) get an empty
    solution and are left out by ``per_answer``."""
    missing = set(DATASETS) - set(data_files)
    if missing:
        raise WwError(f"evalplus grading needs both release files; missing {sorted(missing)}")
    in_dir = work / "in"
    if in_dir.exists():
        shutil.rmtree(in_dir)
    in_dir.mkdir(parents=True)
    for n, spec in DATASETS.items():
        shutil.copyfile(data_files[n], in_dir / spec[3])
    all_tasks = [it["meta"]["task_id"] for it in load_items(data_files[name], name)]
    slots: dict[int, dict[str, str]] = {}
    for a in answers:
        slots.setdefault(int(a["sample"]), {})[a["id"].split("/", 1)[1]] = a["text"]
    for slot, texts in sorted(slots.items()):
        unknown = set(texts) - set(all_tasks)
        if unknown:
            raise WwError(f"answers for unknown {name} tasks: {sorted(unknown)[:5]}")
        with open(in_dir / f"samples_{slot}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for task_id in all_tasks:
                fh.write(json.dumps({"task_id": task_id, "solution": texts.get(task_id, "")}) + "\n")
    return in_dir


def grading_script(name: str, slots: list[int], workers: int) -> str:
    _, ds, _, _ = DATASETS[name]
    lines = ["set -e"]
    for s in slots:
        lines += [
            f"cp /in/samples_{s}.jsonl /out/samples_{s}.jsonl",
            f"python -m evalplus.sanitize --samples /out/samples_{s}.jsonl",
            f"python -m evalplus.evaluate --dataset {ds} --samples /out/samples_{s}-sanitized.jsonl "
            f"--parallel {workers} --min_time_limit {MIN_TIME_LIMIT_S} "
            f"--gt_time_limit_factor {GT_TIME_LIMIT_FACTOR}",
        ]
    return "\n".join(lines) + "\n"


def run_grading(
    work: Path, name: str, image: str, slots: list[int], workers: int = DEFAULT_WORKERS
) -> dict[str, Any]:
    """Run sanitize + evaluate for every slot. Returns {slot: evalplus eval_results dict} plus run info."""
    (work / "in" / "grade.sh").write_text(
        grading_script(name, slots, workers), encoding="utf-8", newline="\n"
    )
    box = DockerSandbox(image=image, limits=SandboxLimits(memory="8g", cpus=float(workers), pids=4096))
    env = {spec[2]: f"/in/{spec[3]}" for spec in DATASETS.values()}  # both: sanitize loads both datasets
    env.update({"XDG_CACHE_HOME": "/out/cache", "EVALPLUS_MAX_MEMORY_BYTES": str(4 * 2**30)})
    info = box.run(work / "in", work / "out", ["sh", "/in/grade.sh"], log_path=work / "grader.log", env=env)
    if info["returncode"] != 0:
        raise WwError(
            f"evalplus grading failed (exit {info['returncode']})", fix=f"read {work / 'grader.log'}"
        )
    results = {}
    for s in slots:
        cands = sorted((work / "out").glob(f"samples_{s}-sanitized*eval_results.json"))
        if not cands:
            raise WwError(f"evalplus wrote no results for slot {s}", fix=f"read {work / 'grader.log'}")
        results[s] = json.loads(cands[-1].read_text(encoding="utf-8"))
    return {
        "results": results,
        "run": info,
        "sandbox": box.describe(),
        "min_time_limit": MIN_TIME_LIMIT_S,
        "gt_time_limit_factor": GT_TIME_LIMIT_FACTOR,
        "workers": workers,
    }


def per_answer(
    results: dict[int, dict[str, Any]], name: str, answered: set[tuple[str, int]] | None = None
) -> dict[tuple[str, int], dict[str, Any]]:
    """{(item id, slot): {"base_pass", "plus_pass", "base_status", "plus_status"}} from evalplus result files,
    restricted to ``answered`` (item id, slot) pairs when given (the filler tasks of a subset run are dropped)."""
    out = {}
    for slot, res in results.items():
        for task_id, rows in res["eval"].items():
            if answered is not None and (f"{name}/{task_id}", slot) not in answered:
                continue
            r = rows[0]
            out[(f"{name}/{task_id}", slot)] = {
                "base_status": r.get("base_status"),
                "plus_status": r.get("plus_status"),
                "base_pass": r.get("base_status") == "pass",
                "plus_pass": r.get("base_status") == "pass" and r.get("plus_status") == "pass",
            }
    return out
