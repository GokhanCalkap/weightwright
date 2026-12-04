"""Turn raw dataset rows into Weightwright items.

An item is ``{"id", "question", "solution", "answer", "meta"}``:
- ``id`` is stable for a pinned dataset revision;
- ``solution`` is the reference solution text (the free "teacher text" for math);
- ``answer`` is the final answer the grader compares against, or None if it could not be extracted.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from typing import Any

_GSM8K_SEP = "####"


def last_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` (or ``\\fbox{...}``) in ``text``, with nested braces handled."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    return _boxed_at(text, idx)


def _boxed_at(text: str, idx: int) -> str | None:
    """Content of the ``\\boxed`` / ``\\fbox`` command that starts at ``idx``."""
    i = idx + (len("\\boxed") if text.startswith("\\boxed", idx) else len("\\fbox"))
    while i < len(text) and text[i] == " ":
        i += 1
    if i >= len(text):
        return None
    if text[i] != "{":
        # "\boxed 5" form: the answer runs to the next "$" or whitespace.
        m = re.match(r"([^\s$]+)", text[i:])
        return m.group(1) if m else None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None


def all_boxed(text: str) -> list[str]:
    """Contents of every ``\\boxed{...}`` / ``\\fbox{...}`` in ``text``, in order (nested braces handled)."""
    out: list[str] = []
    end = len(text)
    while True:
        idx = max(text.rfind("\\boxed", 0, end), text.rfind("\\fbox", 0, end))
        if idx < 0:
            break
        got = _boxed_at(text, idx)
        if got is not None:
            out.append(got)
        end = idx
    return out[::-1]


def split_gsm8k_answer(raw: str) -> tuple[str, str | None]:
    """GSM8K stores "reasoning ... #### 72". Returns (solution, final answer)."""
    if _GSM8K_SEP not in raw:
        return raw.strip(), None
    solution, _, final = raw.rpartition(_GSM8K_SEP)
    final = final.strip()
    return solution.strip(), final or None


def normalize_gsm8k(rows: Iterable[dict[str, Any]], split: str) -> Iterator[dict[str, Any]]:
    for i, row in enumerate(rows):
        solution, answer = split_gsm8k_answer(row["answer"])
        yield {
            "id": f"gsm8k/{split}/{i:05d}",
            "question": row["question"],
            "solution": solution,
            "answer": answer,
            "meta": {"row": i},
        }


def normalize_hendrycks_math(
    rows: Iterable[dict[str, Any]], split: str, subject: str
) -> Iterator[dict[str, Any]]:
    for i, row in enumerate(rows):
        yield {
            "id": f"math/{split}/{subject}/{i:05d}",
            "question": row["problem"],
            "solution": row["solution"],
            "answer": last_boxed(row["solution"]),
            "meta": {"row": i, "level": row.get("level"), "type": row.get("type"), "subject": subject},
        }


def normalize_math500(rows: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for i, row in enumerate(rows):
        yield {
            "id": f"math500/{row['unique_id']}",
            "question": row["problem"],
            "solution": row["solution"],
            "answer": row.get("answer"),
            "meta": {"row": i, "level": row.get("level"), "subject": row.get("subject")},
        }


def svamp_answer(raw: Any) -> str | None:
    """SVAMP stores answers as floats ("145.0"); whole numbers are written without the fraction."""
    if raw is None or str(raw).strip() == "":
        return None
    try:
        x = float(str(raw).replace(",", ""))
    except ValueError:
        return str(raw).strip()
    return str(int(x)) if x == int(x) else repr(x)


def normalize_svamp(rows: Iterable[dict[str, Any]], part: str) -> Iterator[dict[str, Any]]:
    """SVAMP (Patel et al., NAACL 2021): the question is Body + " " + Question, as in the paper's own input."""
    for i, row in enumerate(rows):
        body, question = str(row["Body"]).strip(), str(row["Question"]).strip()
        yield {
            "id": f"svamp/{part}/{i:05d}",
            "question": f"{body} {question}".strip(),
            "solution": str(row.get("Equation") or ""),
            "answer": svamp_answer(row.get("Answer")),
            "meta": {"row": i, "part": part, "source_id": row.get("ID"), "type": row.get("Type")},
        }


def question_key(text: str) -> str:
    """Normalized question text for overlap checks between pools."""
    return re.sub(r"\s+", " ", text).strip().lower()


def overlap(items_a: Iterable[dict[str, Any]], items_b: Iterable[dict[str, Any]]) -> list[tuple[str, str]]:
    """Pairs of (id in a, id in b) whose questions are identical after normalization."""
    index: dict[str, str] = {}
    for it in items_a:
        index.setdefault(question_key(it["question"]), it["id"])
    return [(index[k], it["id"]) for it in items_b if (k := question_key(it["question"])) in index]


def normalize_ifeval(rows: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """IFEval (google/IFEval): the prompt is the question; the instructions and their arguments go to ``meta``."""
    for i, row in enumerate(rows):
        yield {
            "id": f"ifeval/{int(row['key']):05d}",
            "question": row["prompt"],
            "solution": None,
            "answer": None,
            "meta": {
                "row": i,
                "key": int(row["key"]),
                "instruction_id_list": list(row["instruction_id_list"]),
                "kwargs": [dict(k) for k in row["kwargs"]],
            },
        }


MMLU_LETTERS = "ABCDEFGHIJ"


def normalize_mmlu_pro(rows: Iterable[dict[str, Any]], split: str) -> Iterator[dict[str, Any]]:
    """MMLU-Pro (TIGER-Lab/MMLU-Pro): options as in upstream ``preprocess`` ("N/A" padding dropped); the answer is
    the letter."""
    for i, row in enumerate(rows):
        options = [o for o in row["options"] if o != "N/A"]
        idx = int(row["answer_index"])
        if idx >= len(options) or MMLU_LETTERS[idx] != row["answer"]:
            raise ValueError(
                f"MMLU-Pro row {row['question_id']}: answer {row['answer']!r} does not match its options"
            )
        yield {
            "id": f"mmlu-pro/{split}/{int(row['question_id']):05d}",
            "question": row["question"],
            "solution": row.get("cot_content") or None,
            "answer": row["answer"],
            "meta": {
                "row": i,
                "question_id": int(row["question_id"]),
                "options": options,
                "category": row["category"],
                "src": row["src"],
            },
        }
