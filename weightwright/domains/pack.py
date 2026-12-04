"""Domain packs: a dataset loader, a prompt, a grader, ``max_tokens``, sampling and loop rules.

A pack is a frozen description. Everything a run needs to reproduce an answer and its grade comes from the pack
and the item, and the pack's ``describe()`` goes into the run manifest.

Grading follows ``weightspace`` exp8 so our base numbers stay comparable with its published replication
(docs/RESEARCH.md §10.2): the last ``\\boxed{}`` (after ``</think>`` if present) is compared with the reference
answer by ``math-verify``. An answer cut at ``max_tokens`` is graded the same way; the report shows cut answers
separately (gain breakdown).

Goodhart checks, covered by ``tests/test_domain_packs.py``:
- empty output, an empty ``\\boxed{}`` and an answer with no ``\\boxed{}`` score 0;
- hedged answers (``72, 73``, ``72 or 73``, ``72 \\pm 1``, intervals) score 0, because math-verify parses them as
  sets or intervals;
- with several ``\\boxed{}``, only the last one counts; disagreeing boxes are counted in the format stats;
- a ``\\boxed{}`` inside a thinking block does not count when the block is closed.
Known false negatives of the grader (kept, for comparability; visible in the format stats as ``unparsed``):
bare words after the number (``72 cookies``) and ``10\\,000``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from weightwright.data.normalize import all_boxed
from weightwright.domains import math as mathd
from weightwright.runtime.loops import MAX_PERIOD, MIN_REPEATS, MIN_SPAN, loop_end

LOOP_RULE = {
    "max_period": MAX_PERIOD,
    "min_repeats": MIN_REPEATS,
    "min_span": MIN_SPAN,
    "check_every_chars": 512,
}


@dataclass(frozen=True)
class DomainPack:
    name: str
    description: str
    dataset: str  # pool the items come from (dataset name in data/sources.json)
    thinking: bool
    sampling: dict[str, float]
    sampling_source: str
    max_tokens: int
    loop_mode: str = "shadow"  # off | shadow | abort; abort stays off until calibrated
    loop_rule: dict[str, int] = field(default_factory=lambda: dict(LOOP_RULE))
    instruction: str = mathd.INSTRUCTION
    grader: str = "math-verify on the last \\boxed{} (after </think> if present), exp8 rule"

    def user_message(self, question: str) -> str:
        return question + "\n" + self.instruction

    def chat_prompt(self, tokenizer: Any, question: str) -> str:
        msgs = [{"role": "user", "content": self.user_message(question)}]
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=self.thinking
        )

    def grade(self, text: str, gold: str | None, finish: str | None, n_tokens: int) -> dict[str, Any]:
        """Grade one answer. Returns the verdict plus the answer format and length fields."""
        pred = mathd.extract_answer(text)
        cut = finish == "length" or n_tokens >= self.max_tokens
        return {
            "pred": pred,
            "correct": mathd.is_correct(pred, gold),
            "cut": cut,
            "loop_end": loop_end(text) if cut else False,
            **answer_format(text, pred),
        }

    def describe(self) -> dict[str, Any]:
        return asdict(self)


def answer_format(text: str, pred: str | None) -> dict[str, Any]:
    """Format fields for the Goodhart statistics: how the answer was written, not whether it is right."""
    tail = text.split(mathd.THINK_END)[-1] if mathd.THINK_END in text else text
    boxes = [b.strip() for b in all_boxed(tail)]
    parsed, plain = _parse_info(pred) if pred is not None else (False, False)
    return {
        "n_chars": len(text),
        "empty": not text.strip(),
        "n_boxed": len(boxes),
        "boxed_disagree": len(set(boxes)) > 1,
        "unparsed": pred is not None and not parsed,
        # The box holds something other than one number (a word, a set, an equation). For GSM8K, whose answers are
        # numbers, a change in this share means a format change, not a quality change.
        "not_plain_number": pred is not None and not plain,
    }


def _parse_info(pred: str) -> tuple[bool, bool]:
    """(math-verify parsed the answer, the parsed value is a single number)."""
    from math_verify import parse

    try:
        res = parse("\\boxed{" + pred + "}", parsing_timeout=mathd.grading_timeout())
    except Exception:
        return False, False
    if not res:
        return False, False
    return True, bool(getattr(res[0], "is_number", False))


# ---- the packs ------------------------------------------------------------------------------------------------
GSM8K_NO_THINKING = DomainPack(
    name="gsm8k-nothink",
    description="GSM8K grade-school math, Qwen3.5 thinking off (E2-mini task)",
    dataset="gsm8k-train",
    thinking=False,
    sampling=dict(mathd.SAMPLING_NO_THINKING_EXP8),
    sampling_source="weightspace exp8 thinking-off baseline (docs/RESEARCH.md §10.2)",
    max_tokens=8192,
)

MATH_GUARD_NO_THINKING = DomainPack(
    name="math-guard-nothink",
    description="MATH train items as the E2-mini guard set, thinking off",
    dataset="math-train",
    thinking=False,
    sampling=dict(mathd.SAMPLING_NO_THINKING_EXP8),
    sampling_source="weightspace exp8 thinking-off baseline (docs/RESEARCH.md §10.2)",
    max_tokens=8192,
)

PACKS = {p.name: p for p in (GSM8K_NO_THINKING, MATH_GUARD_NO_THINKING)}


def get_pack(name: str) -> DomainPack:
    from weightwright.errors import WwError

    if name not in PACKS:
        raise WwError(f"unknown domain pack {name!r}", fix=f"use one of: {', '.join(sorted(PACKS))}")
    return PACKS[name]
