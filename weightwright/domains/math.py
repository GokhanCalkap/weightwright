"""Math domain: prompt, answer extraction and grading.

This is the minimal part needed by the M2 pilot. Milestone M4 grows it into a full domain pack (grader tests,
Goodhart checks, cheap baselines).

The instruction text and the seed rule follow ``weightspace`` exp8 (see NOTICE) so that numbers stay comparable
with its published replication (docs/RESEARCH.md §10.2).
"""

from __future__ import annotations

import hashlib
import os
import threading
from typing import Any

from weightwright.data.normalize import last_boxed

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
THINK_END = "</think>"

# docs/RESEARCH.md §10.2 (weightspace exp8) and §10.1 (Qwen3.5-0.8B card).
SAMPLING_THINKING_EXP8 = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
SAMPLING_THINKING_CARD = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
SAMPLING_NO_THINKING_EXP8 = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}


def user_message(question: str) -> str:
    return question + "\n" + INSTRUCTION


def chat_prompt(tokenizer: Any, question: str, thinking: bool) -> str:
    msgs = [{"role": "user", "content": user_message(question)}]
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )


def extract_answer(text: str) -> str | None:
    """The last ``\\boxed{}`` after the thinking block (or anywhere, if there is no ``</think>``)."""
    if THINK_END in text:
        text = text.split(THINK_END)[-1]
    ans = last_boxed(text)
    ans = ans.strip() if ans is not None else None
    return ans or None


def is_correct(pred: str | None, gold: str | None) -> bool:
    """Grade with math-verify. Both sides are wrapped in ``\\boxed{}`` before parsing."""
    if pred is None or gold is None:
        return False
    from math_verify import parse, verify

    t = grading_timeout()
    try:
        g = parse("\\boxed{" + gold + "}", parsing_timeout=t)
        p = parse("\\boxed{" + pred + "}", parsing_timeout=t)
        return bool(g and p and verify(g, p, timeout_seconds=t))
    except Exception:
        return False


GRADING_TIMEOUT_S = 5


def grading_timeout() -> int | None:
    """math-verify's timeout uses SIGALRM on POSIX (cheap, main thread only). On Windows it spawns a process per
    call, which is slow and breaks under some runners, so grading there runs without a timeout. Real grading
    runs in WSL2/Linux on the main thread."""
    if os.name == "posix" and threading.current_thread() is threading.main_thread():
        return GRADING_TIMEOUT_S
    return None


def seed_of(item_id: str, sample: int) -> int:
    """Per-(item, sample) seed: the same answer gets the same seed in every run."""
    return int(hashlib.sha256(f"{item_id}:{sample}".encode()).hexdigest()[:8], 16)
