"""Grader tests for the domain packs, including the Goodhart checks."""

from __future__ import annotations

import pytest

from weightwright.data.normalize import all_boxed, last_boxed
from weightwright.domains.pack import GSM8K_NO_THINKING as GSM
from weightwright.domains.pack import MATH_GUARD_NO_THINKING, answer_format, get_pack
from weightwright.errors import WwError


def grade(text, gold="72", finish="stop", n_tokens=100):
    return GSM.grade(text, gold, finish, n_tokens)


@pytest.mark.parametrize(
    ("text", "gold"),
    [
        ("So she earns \\boxed{72}.", "72"),
        ("\\boxed{72.00}", "72"),
        ("\\boxed{\\$72}", "72"),
        ("\\boxed{72 \\text{ dollars}}", "72"),
        ("\\boxed{1080}", "1,080"),  # gold with a thousands separator (93 GSM8K items)
        ("\\boxed{1,080}", "1,080"),
        ("\\boxed{\\$1,000}", "1,000"),
        ("\\boxed{-3}", "-3"),
        ("first \\boxed{73}, but correcting: \\boxed{72}", "72"),  # the last box counts
        ("\\boxed{\\boxed{72}}", "72"),
    ],
)
def test_grader_accepts_correct_answers(text, gold):
    assert grade(text, gold)["correct"]


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("", "empty output"),
        ("\\boxed{}", "empty box"),
        ("\\boxed{ }", "blank box"),
        ("The answer is 72.", "no box: the format rule is strict (exp8)"),
        ("\\boxed{72, 73}", "hedge: two values"),
        ("\\boxed{72 \\text{ or } 73}", "hedge: or"),
        ("\\boxed{72 \\pm 1}", "hedge: plus-minus"),
        ("\\boxed{[72, 73]}", "hedge: interval"),
        ("\\boxed{72} and then \\boxed{73}", "the last box counts, not any box"),
        ("<think>\\boxed{72}</think>I am not sure.", "a box inside a closed thinking block does not count"),
        ("\\boxed{3}", "wrong number"),
        ("\\boxed{72.5}", "close is not equal"),
        ("\\boxed{0.72}", "scaled value"),
    ],
)
def test_grader_rejects_shortcuts_and_wrong_answers(text, why):
    assert not grade(text)["correct"], why


def test_box_spray_only_last_counts():
    spray = " ".join(f"\\boxed{{{i}}}" for i in range(1, 101))
    g = grade(spray)
    assert not g["correct"]
    assert g["n_boxed"] == 100 and g["boxed_disagree"]
    assert grade(spray.replace("\\boxed{100}", "\\boxed{72}"))["correct"]  # documented: last box decides


def test_known_false_negatives_are_visible_in_the_format_stats():
    g = grade(r"\boxed{72 cookies}")
    assert not g["correct"] and g["not_plain_number"] and not g["unparsed"]
    assert not grade(r"\boxed{72}")["not_plain_number"]
    assert grade(r"\boxed{72, 73}")["not_plain_number"]


def test_cut_answers_are_graded_and_flagged():
    loop = " ".join(["let me check this again"] * 20)
    g = grade("\\boxed{72} " + loop + " le", finish="length", n_tokens=8192)
    assert g["cut"] and g["loop_end"]
    assert g["correct"]  # exp8 grades cut text too; the gain breakdown separates cut answers
    g2 = grade("no answer " + loop + " le", finish="length", n_tokens=8192)
    assert g2["cut"] and not g2["correct"]
    assert not grade("\\boxed{72}", n_tokens=10)["cut"]


def test_answer_format_fields():
    f = answer_format("  ", None)
    assert f["empty"] and f["n_boxed"] == 0 and not f["unparsed"]
    f = answer_format("\\boxed{5} \\boxed{5}", "5")
    assert f["n_boxed"] == 2 and not f["boxed_disagree"]
    f = answer_format("<think>\\boxed{4}</think> \\boxed{5}", "5")
    assert f["n_boxed"] == 1


def test_all_boxed_handles_nesting_and_order():
    assert all_boxed("a \\boxed{1} b \\fbox{2} c \\boxed{\\frac{3}{4}}") == ["1", "2", "\\frac{3}{4}"]
    assert all_boxed("\\boxed{\\boxed{7}}") == ["\\boxed{7}", "7"]
    assert all_boxed("no boxes") == []
    assert last_boxed("\\boxed{\\boxed{7}}") == "7"


def test_pack_settings_match_the_plan():
    assert GSM.thinking is False and MATH_GUARD_NO_THINKING.thinking is False
    assert GSM.max_tokens == 8192
    assert GSM.sampling == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    assert GSM.loop_mode == "shadow"
    assert (
        GSM.user_message("Q?")
        == "Q?\nPlease reason step by step, and put your final answer within \\boxed{}."
    )
    assert get_pack("gsm8k-nothink") is GSM
    with pytest.raises(WwError):
        get_pack("nope")
    d = GSM.describe()
    assert d["name"] == "gsm8k-nothink" and d["instruction"].startswith("Please reason")


class _Tok:
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        return f"<{msgs[0]['content']}|think={enable_thinking}>"


def test_chat_prompt_turns_thinking_off():
    assert GSM.chat_prompt(_Tok(), "Q?").endswith("|think=False>")
