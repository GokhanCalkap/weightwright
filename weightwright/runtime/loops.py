"""Loop detection for long generations.

``loop_end`` is the rule from ``weightspace`` (experiments/exp8/common.py, commit a0391973, Apache-2.0; see
NOTICE): the text ends with one block of words repeated verbatim at least 3 times, over at least 40 words. The
last word is ignored because a cut answer usually ends mid-word. Using the same rule keeps our loop shares
comparable with the published replication.

``StreamingLoopDetector`` applies the same rule while an answer is being generated, so a looping answer can be
aborted early. In M2 it runs in *shadow* mode (record where it would fire, do not stop) to measure its
false-stop rate before it is allowed to abort anything.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_PERIOD = 200
MIN_REPEATS = 3
MIN_SPAN = 40


def _ends_in_loop(words: list[str], max_period: int, min_repeats: int, min_span: int) -> bool:
    n = len(words)
    for p in range(1, max_period + 1):
        reps = max(min_repeats, -(-min_span // p))
        if reps * p > n:
            break
        blk = words[n - p :]
        if all(words[n - (j + 1) * p : n - j * p] == blk for j in range(1, reps)):
            return True
    return False


def loop_end(
    text: str, max_period: int = MAX_PERIOD, min_repeats: int = MIN_REPEATS, min_span: int = MIN_SPAN
) -> bool:
    """True if the text ends with a block of words repeated verbatim (weightspace rule, last word dropped)."""
    return _ends_in_loop(text.split()[:-1], max_period, min_repeats, min_span)


def tail_words_needed(
    max_period: int = MAX_PERIOD, min_repeats: int = MIN_REPEATS, min_span: int = MIN_SPAN
) -> int:
    """How many trailing words the rule can ever look at (plus the dropped last word)."""
    return max(max(min_repeats, -(-min_span // p)) * p for p in range(1, max_period + 1)) + 1


@dataclass
class StreamingLoopDetector:
    """Checks the growing text every ``check_every`` new characters; remembers the first firing position.

    ``fired_at_chars`` and ``fired_at_tokens`` record where the rule first fired. The caller decides whether to
    abort (``abort`` mode) or only record (``shadow`` mode).
    """

    check_every_chars: int = 512
    max_period: int = MAX_PERIOD
    min_repeats: int = MIN_REPEATS
    min_span: int = MIN_SPAN
    fired_at_chars: int | None = None
    fired_at_tokens: int | None = None
    n_checks: int = 0
    _last_check: int = 0
    _length: int = 0
    _tail: str = ""

    def __post_init__(self) -> None:
        # Enough trailing characters to hold the longest block the rule can test. Words are rarely longer than
        # 40 characters; the check is exact on the words it sees, so a short tail can only miss a loop, never
        # invent one.
        self._tail_chars = tail_words_needed(self.max_period, self.min_repeats, self.min_span) * 40

    @property
    def fired(self) -> bool:
        return self.fired_at_chars is not None

    def _check(self, n_tokens: int) -> bool:
        self._last_check = self._length
        self.n_checks += 1
        words = self._tail.split()
        if self._length > len(self._tail):
            words = words[1:]  # the first word of the tail may be cut
        if _ends_in_loop(words[:-1], self.max_period, self.min_repeats, self.min_span):
            self.fired_at_chars = self._length
            self.fired_at_tokens = n_tokens
            return True
        return False

    def feed(self, delta: str, n_tokens: int) -> bool:
        """Feed newly generated text. Returns True the first time the rule fires. Cost per check is O(tail)."""
        if self.fired or not delta:
            return False
        self._length += len(delta)
        self._tail = (self._tail + delta)[-self._tail_chars :]
        if self._length - self._last_check < self.check_every_chars:
            return False
        return self._check(n_tokens)

    def update(self, text: str, n_tokens: int) -> bool:
        """Feed the full text so far (convenience for callers that keep the whole text)."""
        return self.feed(text[self._length :], n_tokens)
