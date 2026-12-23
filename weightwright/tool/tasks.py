"""The user's evaluation set: one JSON object per line.

    {"id": "math-1", "set": "gain", "split": "dev", "prompt": "What is 17 + 25?", "answer": "42", "grader": "number"}

``set``: ``gain`` for what the fine-tune should be better at, ``keep`` for what it should not have lost. ``split``:
``dev`` (used by probe, search and propose) or ``test`` (only for the final check). ``messages`` may replace ``prompt``.
``target``: an optional full reference reply, used by ``probe``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from weightwright.errors import WwError

SETS = ("gain", "keep")
SPLITS = ("dev", "test")
THINK_END = "</think>"
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _last_number(text: str) -> float | None:
    found = _NUMBER.findall(text)
    return float(found[-1].replace(",", "")) if found else None


def _number(reply: str, answer: str) -> bool:
    got, want = _last_number(reply), _last_number(answer)
    return got is not None and want is not None and math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-9)


def _boxed(reply: str, answer: str) -> bool:
    from weightwright.domains.math import extract_answer, is_correct

    return is_correct(extract_answer(reply), answer)


GRADERS: dict[str, Callable[[str, str], bool]] = {
    "exact": lambda reply, answer: reply.strip() == answer.strip(),
    "contains": lambda reply, answer: answer in reply,
    "regex": lambda reply, answer: re.search(answer, reply) is not None,
    "number": _number,
    "boxed": _boxed,
}


@dataclass(frozen=True)
class Task:
    id: str
    set: str
    split: str
    messages: tuple[dict, ...]
    answer: str
    grader: str
    target: str | None = None


def load_tasks(
    source: str | Path | list[dict], split: str | None = None, graders: dict[str, Any] | None = None
) -> list[Task]:
    """Read and check a task file. ``split``: keep only that split. ``graders``: extra ``name -> f(reply, answer)``."""
    known = {**GRADERS, **(graders or {})}
    if isinstance(source, list):
        rows = list(enumerate(source, 1))
        where = "tasks"
    else:
        path = Path(source)
        if not path.is_file():
            raise WwError(f"no task file at {path}", fix="see docs/tasks.md for the format")
        where, rows = path.name, []
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    rows.append((n, json.loads(line)))
                except ValueError as exc:
                    raise WwError(f"{where} line {n}: not valid JSON ({exc})") from exc
    out, seen = [], set()
    for n, r in rows:

        def bad(what: str, n: int = n) -> WwError:
            return WwError(f"{where} line {n}: {what}", fix="see docs/tasks.md for the format")

        if not isinstance(r, dict):
            raise bad("each line must be a JSON object")
        if ("prompt" in r) == ("messages" in r):
            raise bad("needs exactly one of 'prompt' and 'messages'")
        msgs = r.get("messages") or [{"role": "user", "content": str(r.get("prompt"))}]
        if not all(isinstance(m, dict) and {"role", "content"} <= set(m) for m in msgs):
            raise bad("'messages' must be a list of {role, content}")
        if "answer" not in r:
            raise bad("needs 'answer'")
        t = Task(
            id=str(r.get("id", n)),
            set=str(r.get("set", "")),
            split=str(r.get("split", "dev")),
            messages=tuple(msgs),
            answer=str(r["answer"]),
            grader=str(r.get("grader", "contains")),
            target=None if r.get("target") is None else str(r["target"]),
        )
        if t.set not in SETS:
            raise bad(f"'set' must be one of {list(SETS)}")
        if t.split not in SPLITS:
            raise bad(f"'split' must be one of {list(SPLITS)}")
        if t.grader not in known:
            raise bad(f"unknown grader {t.grader!r}, choose from {sorted(known)}")
        if t.grader == "regex":
            try:
                re.compile(t.answer)
            except re.error as exc:
                raise bad(f"bad regex: {exc}") from exc
        if t.id in seen:
            raise bad(f"id {t.id!r} is used twice")
        seen.add(t.id)
        out.append(t)
    picked = [t for t in out if split in (None, t.split)]
    if not picked:
        raise WwError(f"{where}: no tasks" + (f" with split {split!r}" if split else ""))
    return picked


def grade(task: Task, reply: str, graders: dict[str, Any] | None = None) -> bool:
    """Grade the reply; for reasoning models only the text after the last ``</think>`` counts."""
    text = reply.rsplit(THINK_END, 1)[-1]
    return bool({**GRADERS, **(graders or {})}[task.grader](text, task.answer))
