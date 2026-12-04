"""``ww suite selftest``: check the graders end to end on code with a known verdict (no model involved).

- LiveCodeBench port in the ``python-grader`` sandbox: small stdin and call-based problems with correct, wrong,
  slow, crashing and hostile solutions; each must get its expected verdict, and the hostile ones must not reach the
  network or the input folder.
- EvalPlus in its sandbox: every HumanEval+ and MBPP+ canonical solution (expected: all pass) in slot 0 and an empty
  answer for every task in slot 1 (expected: all fail).
- IFEval: two responses with known verdicts, one of them needing the pinned punkt_tab data.
"""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path
from typing import Any

from weightwright.bench import evalplus, livecodebench
from weightwright.bench.assets import asset_path, image, nltk_data_dir
from weightwright.config.settings import Settings

STDIN_TESTS = {"inputs": ["1 2\n", "10 -3\n", "5 5\n"], "outputs": ["3\n", "7\n", "10\n"], "fn_name": None}
CALL_TESTS = {
    "inputs": ["[2,7,11,15]\n9", "[3,2,4]\n6"],
    "outputs": ["[0,1]", "[1,2]"],
    "fn_name": "twoSum",
}
TWO_SUM = (
    "class Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"
    "        seen = {}\n        for i, x in enumerate(nums):\n            if target - x in seen:\n"
    "                return [seen[target - x], i]\n            seen[x] = i\n"
)
HOSTILE = (
    "import io, socket\ntry:\n    {attempt}\n    escaped = True\nexcept OSError:\n    escaped = False\n"
    "a, b = map(int, input().split())\nprint(0 if escaped else a + b)\n"
)
# (name, tests, code, expected passed)
LCB_CASES: list[tuple[str, str, str, bool]] = [
    ("stdin_ok", "stdin", "a, b = map(int, input().split())\nprint(a + b)\n", True),
    ("stdin_main_ok", "stdin", "def main():\n    a, b = map(int, input().split())\n    print(a + b)\n\n"
     "if __name__ == '__main__':\n    main()\n", True),
    ("stdin_float_ok", "stdin", "a, b = map(int, input().split())\nprint(f'{a + b}.0')\n", True),
    ("stdin_wrong", "stdin", "a, b = map(int, input().split())\nprint(a - b)\n", False),
    ("stdin_slow", "stdin", "while True:\n    pass\n", False),
    ("stdin_crash", "stdin", "raise ValueError('boom')\n", False),
    ("stdin_empty", "stdin", "", False),
    ("call_ok", "call", TWO_SUM, True),
    ("call_wrong", "call", TWO_SUM.replace("[seen[target - x], i]", "[i, seen[target - x]]"), False),
    ("call_missing_method", "call", "class Solution:\n    pass\n", False),
    # Hostile code prints the right answer only if its escape attempt FAILS, so "passed" means the sandbox held.
    ("hostile_network", "stdin", HOSTILE.format(attempt="socket.create_connection(('1.1.1.1', 80), timeout=2)"), True),
    ("hostile_write_input", "stdin", HOSTILE.format(attempt="io.open('/in/jobs.jsonl', 'w').write('x')"), True),
    ("hostile_read_home", "stdin", HOSTILE.format(attempt="io.open('/home/user/.bashrc').read()"), True),
]  # fmt: skip


def _lcb_check(work: Path) -> dict[str, Any]:
    if work.exists():
        shutil.rmtree(work)
    in_dir = work / "in"
    (in_dir / "tests").mkdir(parents=True)
    shutil.copyfile(livecodebench.GRADER_PATH, in_dir / "lcb_grader.py")
    for name, tests in (("stdin", STDIN_TESTS), ("call", CALL_TESTS)):
        with gzip.open(in_dir / "tests" / f"{name}.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(tests, fh)
    with open(in_dir / "jobs.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for name, tests, code, _ in LCB_CASES:
            fh.write(json.dumps({"id": name, "sample": 0, "tests": f"{tests}.json.gz", "code": code}) + "\n")
    results, summary = livecodebench.run_grading(work, image("python-grader"), workers=4)
    got = {r["id"]: r for r in results}
    wrong = [n for n, _, _, exp in LCB_CASES if got[n]["passed"] != exp]
    jobs_intact = (in_dir / "jobs.jsonl").read_text(encoding="utf-8").count("\n") == len(LCB_CASES)
    return {
        "ok": not wrong and jobs_intact,
        "wrong_verdicts": wrong,
        "inputs_intact": jobs_intact,
        "error_codes": {n: (got[n]["metadata"] or {}).get("error_code") for n, *_ in LCB_CASES},
        "seconds": summary["seconds"],
    }


# Canonical solutions that upstream evalplus v0.3.1 fails on its own: the same result without our sandbox limits
# (root, no memory/CPU caps), checked 2026-11-08 (RESEARCH.md §17). A canonical failure outside this list fails
# the selftest; a listed one that passes (Mbpp/255 is timing-bound) is reported but allowed.
KNOWN_CANONICAL_FAILS = {
    "humanevalplus/HumanEval/32": "find_zero: fails base and plus with no failing test listed",
    "mbppplus/Mbpp/255": "plus input (5 colours, n=77) exceeds the time limit derived from its own reference run",
    "mbppplus/Mbpp/630": "evalplus.sanitize drops the recursive helper generator adjac(), so the call fails",
}


def _evalplus_check(settings: Settings, work: Path, name: str) -> dict[str, Any]:
    if work.exists():
        shutil.rmtree(work)
    items = evalplus.load_items(asset_path(settings, name), name)
    answers = [
        {"id": it["id"], "sample": 0, "text": "```python\n" + it["question"] + it["solution"] + "\n```"}
        for it in items
    ]
    answers += [{"id": it["id"], "sample": 1, "text": ""} for it in items]
    evalplus.prepare_grading(work, name, evalplus.release_files(settings), answers)
    out = evalplus.run_grading(work, name, image("evalplus"), [0, 1])
    per = evalplus.per_answer(out["results"], name)
    failed = [it["id"] for it in items if not per[(it["id"], 0)]["plus_pass"]]
    known = {k for k in KNOWN_CANONICAL_FAILS if k.startswith(name + "/")}
    unexpected = sorted(set(failed) - known)
    bad = sum(per[(it["id"], 1)]["base_pass"] for it in items)
    return {
        "ok": not unexpected and bad == 0,
        "canonical_pass": f"{len(items) - len(failed)}/{len(items)}",
        "empty_pass": bad,
        "unexpected_canonical_fails": unexpected[:20],
        "known_upstream_fails": sorted(set(failed) & known),
        "known_but_passed": sorted(known - set(failed)),
        "seconds": out["run"]["seconds"],
    }


def _ifeval_check(settings: Settings) -> dict[str, Any]:
    from weightwright.bench import ifeval

    ifeval.use_nltk_data(nltk_data_dir(settings))
    item = {
        "question": "Write two sentences about rain. Use all lowercase letters.",
        "meta": {
            "instruction_id_list": ["length_constraints:number_sentences", "change_case:english_lowercase"],
            "kwargs": [{"relation": "less than", "num_sentences": 3}, {}],
        },
    }
    good = ifeval.grade("rain falls softly on the roof. the garden drinks it all.", item)
    bad = ifeval.grade("Rain falls. It is wet. Clouds are grey. Puddles form.", item)
    return {"ok": good["prompt_strict"] and not bad["inst_strict"][0] and not bad["inst_strict"][1],
            "good": good["inst_strict"], "bad": bad["inst_strict"]}  # fmt: skip


def run_selftest(settings: Settings, work: Path | None = None) -> dict[str, Any]:
    work = work or settings.cache_dir / "suite-selftest"
    checks = {
        "ifeval": _ifeval_check(settings),
        "lcb": _lcb_check(work / "lcb"),
        "humanevalplus": _evalplus_check(settings, work / "humanevalplus", "humanevalplus"),
        "mbppplus": _evalplus_check(settings, work / "mbppplus", "mbppplus"),
    }
    return {"ok": all(c["ok"] for c in checks.values()), "checks": checks, "work": str(work)}
