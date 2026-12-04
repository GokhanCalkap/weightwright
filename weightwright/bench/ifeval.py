"""IFEval grading with Google's reference code (vendored in ``ifeval_google/``, Apache-2.0, commit e6890f8).

Four metrics as in ``evaluation_lib``: prompt-level and instruction-level, strict and loose. ``grade`` returns all of
them for one response; the suite's headline is prompt-level strict (``correct``).

Reproducibility: tokenization uses the pinned punkt_tab data (``NLTK_DATA`` must point at the fetched asset);
langdetect is seeded in the vendored module; ``random`` is re-seeded before every instruction is built, so an
instruction whose arguments are missing could not pick different random arguments between runs (the pinned data
gives every argument, so this is a guard only).
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

UPSTREAM = (
    "google-research/google-research instruction_following_eval @ e6890f85757dd84e27ca6df2dd30651dafad28e0"
)


def use_nltk_data(path: str | Path) -> None:
    """Point NLTK at the pinned data folder (holds ``tokenizers/punkt_tab``)."""
    import nltk

    p = str(path)
    os.environ["NLTK_DATA"] = p
    if p not in nltk.data.path:
        nltk.data.path.insert(0, p)


def _loose_variants(response: str) -> list[str]:
    r = response.split("\n")
    first = "\n".join(r[1:]).strip()
    last = "\n".join(r[:-1]).strip()
    both = "\n".join(r[1:-1]).strip()
    return [
        response,
        response.replace("*", ""),
        first,
        last,
        both,
        first.replace("*", ""),
        last.replace("*", ""),
        both.replace("*", ""),
    ]


def _instruction(instruction_id: str, kwargs: dict[str, Any], prompt: str) -> Any:
    from weightwright.bench.ifeval_google import instructions_registry

    random.seed(0)
    inst = instructions_registry.INSTRUCTION_DICT[instruction_id](instruction_id)
    inst.build_description(**kwargs)
    args = inst.get_instruction_args()
    if args and "prompt" in args:
        inst.build_description(prompt=prompt)
    return inst


def grade(response: str, item: dict[str, Any]) -> dict[str, Any]:
    """Strict and loose verdicts for one response, following ``evaluation_lib.test_instruction_following_*``."""
    meta = item["meta"]
    prompt = item["question"]
    variants = _loose_variants(response)
    strict, loose = [], []
    for inst_id, kw in zip(meta["instruction_id_list"], meta["kwargs"], strict=True):
        inst = _instruction(inst_id, kw, prompt)
        strict.append(bool(response.strip() and inst.check_following(response)))
        loose.append(any(v.strip() and inst.check_following(v) for v in variants))
    return {
        "correct": all(strict),
        "prompt_strict": all(strict),
        "prompt_loose": all(loose),
        "inst_strict": strict,
        "inst_loose": loose,
        "instruction_ids": list(meta["instruction_id_list"]),
    }


def summarize(graded: list[dict[str, Any]]) -> dict[str, Any]:
    """The four IFEval numbers over all graded answers (each answer counts as one prompt)."""
    n = len(graded)
    inst_s = [x for g in graded for x in g["inst_strict"]]
    inst_l = [x for g in graded for x in g["inst_loose"]]
    return {
        "prompts": n,
        "instructions": len(inst_s),
        "prompt_strict": sum(g["prompt_strict"] for g in graded) / n if n else None,
        "prompt_loose": sum(g["prompt_loose"] for g in graded) / n if n else None,
        "inst_strict": sum(inst_s) / len(inst_s) if inst_s else None,
        "inst_loose": sum(inst_l) / len(inst_l) if inst_l else None,
    }
