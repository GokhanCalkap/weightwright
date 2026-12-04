"""MMLU-Pro as a zero-shot chat guard: prompt, answer extraction and stratified subsets.

Prompt: the single-turn wording of TIGER-AI-Lab/MMLU-Pro ``evaluate_from_api.py`` (commit f418b11, Apache-2.0)
without the five worked examples (zero-shot; the model reasons on its own, with or without a thinking block).
Extraction: upstream's three patterns in order, on the text after ``</think>`` with ``**`` removed. Upstream picks a
random letter when nothing matches; here that answer scores 0 and is counted (``no_answer``). Which pattern matched
is recorded, so a change in the share of the lenient third pattern is visible as a format change.
"""

from __future__ import annotations

import re
from typing import Any

from weightwright.data.normalize import MMLU_LETTERS
from weightwright.data.splits import hash_order

UPSTREAM_COMMIT = "f418b116db00b065c2aea046518d8fcf74d39872"
HEADER = (
    "The following are multiple choice questions (with answers) about {}. Think step by step and then output the "
    'answer in the format of "The answer is (X)" at the end.\n\n'
)

_P1 = re.compile(r"answer is \(?([A-J])\)?")
_P2 = re.compile(r".*[aA]nswer:\s*([A-J])")
_P3 = re.compile(r"\b[A-J]\b(?!.*\b[A-J]\b)", re.DOTALL)


def user_message(item: dict[str, Any]) -> str:
    meta = item["meta"]
    text = HEADER.format(meta["category"])
    text += "Question: {}\nOptions: ".format(item["question"])
    for letter, opt in zip(MMLU_LETTERS, meta["options"], strict=False):
        text += f"{letter}. {opt}\n"
    return text + "Answer: Let's think step by step.\n\n"  # upstream format_example with empty cot_content


def messages(item: dict[str, Any]) -> list[dict[str, str]]:
    return [{"role": "user", "content": user_message(item)}]


def extract(answer: str) -> tuple[str | None, int | None]:
    """(letter, pattern number 1-3) or (None, None)."""
    text = answer.replace("**", "")
    m = _P1.search(text)
    if m:
        return m.group(1), 1
    m = _P2.search(text)
    if m:
        return m.group(1), 2
    m = _P3.search(text)
    if m:
        return m.group(0), 3
    return None, None


def grade(answer: str, item: dict[str, Any]) -> dict[str, Any]:
    pred, pattern = extract(answer)
    n_opts = len(item["meta"]["options"])
    pred_valid = pred is not None and MMLU_LETTERS.index(pred) < n_opts
    return {
        "correct": pred_valid and pred == item["answer"],
        "pred": pred,
        "pattern": pattern,
        "no_answer": pred is None,
        "category": item["meta"]["category"],
    }


def stratified(items: list[dict[str, Any]], n: int, seed: str, exclude: set[str] | None = None) -> list[str]:
    """``n`` ids drawn per category in proportion to its size (largest remainder), by hash order within category."""
    pool = [it for it in items if it["id"] not in (exclude or set())]
    by_cat: dict[str, list[str]] = {}
    for it in pool:
        by_cat.setdefault(it["meta"]["category"], []).append(it["id"])
    total = len(pool)
    quotas = {c: n * len(ids) / total for c, ids in by_cat.items()}
    take = {c: int(q) for c, q in quotas.items()}
    rest = n - sum(take.values())
    for c in sorted(quotas, key=lambda c: (-(quotas[c] - take[c]), c))[:rest]:
        take[c] += 1
    out: list[str] = []
    for c in sorted(by_cat):
        out += hash_order(by_cat[c], f"{seed}:{c}")[: take[c]]
    return sorted(out)
