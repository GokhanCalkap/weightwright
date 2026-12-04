from __future__ import annotations

import pytest

from weightwright.domains import math as m
from weightwright.runtime.loops import StreamingLoopDetector, loop_end, tail_words_needed

BLOCK = "so the answer is maybe seven but let me check again"  # 11 words


def test_loop_end_detects_repeated_block():
    text = "Some reasoning first. " + " ".join([BLOCK] * 4) + " so th"  # cut mid-word
    assert loop_end(text)


def test_loop_end_needs_40_words_for_short_blocks():
    assert not loop_end("intro " + " ".join(["wait"] * 30) + " x")
    assert loop_end("intro " + " ".join(["wait"] * 45) + " x")


def test_loop_end_ignores_normal_text():
    text = " ".join(f"step {i} computes value {i * i} and moves on" for i in range(200))
    assert not loop_end(text)


def test_loop_end_requires_three_repeats():
    long_block = " ".join(f"w{i}" for i in range(50))
    assert not loop_end("start " + long_block + " " + long_block + " end")
    assert loop_end("start " + " ".join([long_block] * 3) + " end")


def test_tail_words_needed():
    assert tail_words_needed() == 601  # 3 x 200 words, plus the dropped last word


def _stream(text, chunk=97):
    det = StreamingLoopDetector(check_every_chars=256)
    for end in range(chunk, len(text) + chunk, chunk):
        det.update(text[:end], n_tokens=end // 4)
    return det


def test_streaming_detector_fires_on_loop_and_records_position():
    prefix = " ".join(f"step {i} is fine" for i in range(100))
    text = prefix + " " + " ".join([BLOCK] * 40)
    det = _stream(text)
    assert det.fired
    assert len(prefix) < det.fired_at_chars < len(text)
    assert det.fired_at_tokens is not None


def test_streaming_detector_quiet_on_normal_text():
    text = " ".join(f"step {i} computes value {i * i} and moves on" for i in range(500))
    assert not _stream(text).fired


def test_streaming_matches_batch_rule_on_final_text():
    text = "x " * 3 + " ".join([BLOCK] * 10) + " tail"
    det = StreamingLoopDetector(check_every_chars=1)
    det.update(text, 100)
    assert det.fired == loop_end(text)


def test_streaming_handles_very_long_text_fast():
    text = " ".join(f"token{i}" for i in range(200_000)) + " " + " ".join([BLOCK] * 20) + " z"
    det = StreamingLoopDetector(check_every_chars=1)
    assert det.update(text, 10**6)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<think>maybe \\boxed{3}</think>So the answer is \\boxed{4}.", "4"),
        ("<think>I think \\boxed{3} but the thinking never ends", "3"),
        ("</think>no box", None),
        ("\\boxed{ }", None),
    ],
)
def test_extract_answer(text, expected):
    assert m.extract_answer(text) == expected


def test_is_correct_with_math_verify():
    assert m.is_correct("\\frac{1}{2}", "0.5")
    assert m.is_correct("2", "2")
    assert not m.is_correct("3", "2")
    assert not m.is_correct(None, "2")


def test_seed_of_is_stable():
    assert m.seed_of("gsm8k/test/00000", 0) == m.seed_of("gsm8k/test/00000", 0)
    assert m.seed_of("gsm8k/test/00000", 0) != m.seed_of("gsm8k/test/00000", 1)
    assert 0 <= m.seed_of("a", 0) < 2**32


def test_user_message_contains_instruction():
    assert m.user_message("What is 1+1?").endswith(m.INSTRUCTION)


def test_feed_in_deltas_equals_update_on_full_text():
    prefix = " ".join(f"step {i} is fine" for i in range(100))
    text = prefix + " " + " ".join([BLOCK] * 40)
    a = StreamingLoopDetector(check_every_chars=256)
    b = StreamingLoopDetector(check_every_chars=256)
    for start in range(0, len(text), 37):
        a.feed(text[start : start + 37], n_tokens=start)
        b.update(text[: start + 37], n_tokens=start)
    assert a.fired and a.fired_at_chars == b.fired_at_chars
    assert a.n_checks == b.n_checks
