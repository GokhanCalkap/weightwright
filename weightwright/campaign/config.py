"""Campaign settings.

For a Phase A campaign the values come from the locked pre-registration's ``campaign`` section, so every arm of
an experiment runs under the same rules and budgets. The defaults here are for tests only.

Generation budget per round (fixed by the protocol, so equal across arms):
- discovery: ``discovery_n`` items × len(``seed_indices``) answers from the current version;
- validation: successive halving (``halving``) on the round's validation items, paired against the current
  version with the same seeds (common random numbers);
- guard: ``guard_n`` items × len(``guard_seed_indices``) answers after a commit (plus the base model once).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

from weightwright.errors import WwError


@dataclass(frozen=True)
class CampaignConfig:
    max_rounds: int = 3
    plateau_rounds: int = 2  # stop after this many consecutive rounds without a committed gain
    discovery_n: int = 64
    validation_n: int = 512
    seed_indices: tuple[int, ...] = (0, 1, 2, 3)  # discovery and validation samples per item
    # Successive halving: (number of candidates, cumulative validation items) per stage.
    halving: tuple[tuple[int, int], ...] = ((4, 128), (2, 512))
    max_screened: int = 12  # candidate edits screened per round (rejected ones count too)
    prefill_budget: int = 20_000_000  # tokens per round for diagnosis and analysis (screening not counted)
    kl_limit_step: float = 0.1  # nats/token on the drift texts, candidate vs the current version
    kl_limit_total: float = 0.2  # nats/token on the drift texts, candidate vs the base model
    drift_n: int = 64  # drift texts per source (GSM8K calibration slice, MATH guard set)
    guard_n: int = 200
    guard_seed_indices: tuple[int, ...] = (0, 1)
    alpha: float = 0.05  # two-sided; commit if the lower CI bound of the winner's gain is above 0
    rounds_seed: str = "E2-mini-rounds"
    drift_seed: str = "E2-mini-drift"
    max_prefill_answer_tokens: int = 2048  # longer student answers are left out of prefill diagnosis
    # Blind arm (RESEARCH §14.2): a random matrix (chosen per `blind_choice`) and a random rank-`blind_rank`
    # direction; its size is set so that the KL from the current version on `blind_calib_texts` drift texts hits a
    # target drawn log-uniform from `blind_kl`, by bisection on log(size) within `blind_scale` (times the matrix's
    # top singular value). No task signal is used.
    blind_scale: tuple[float, float] = (0.1, 100.0)
    blind_kl: tuple[float, float] = (0.003, 0.1)
    blind_calib_texts: int = 16
    blind_calib_steps: int = 10
    blind_choice: str = "size"  # "size": probability proportional to the weight count; "uniform": per matrix
    blind_rank: int = 1
    closedform_texts: int = 32
    # Development smoke only (Phase A campaigns refuse it): commit the validation winner whatever its CI, so the
    # commit, guard and final-test paths run on the GPU.
    force_commit: bool = False

    @property
    def max_candidates(self) -> int:
        return self.halving[0][0]

    def check(self) -> None:
        stages = self.halving
        if not stages:
            raise WwError("halving needs at least one stage")
        keeps = [k for k, _ in stages]
        items = [n for _, n in stages]
        if any(k < 1 for k in keeps) or keeps != sorted(keeps, reverse=True):
            raise WwError("halving: candidate counts must be >= 1 and not increase")
        if any(n < 2 for n in items) or items != sorted(set(items)):
            raise WwError("halving: cumulative item counts must increase")
        if items[-1] != self.validation_n:
            raise WwError("halving: the last stage must use all validation items")
        if not self.seed_indices or not self.guard_seed_indices:
            raise WwError("seed indices must not be empty")
        if self.max_screened < self.max_candidates:
            raise WwError("max_screened must be at least the number of candidates in the first stage")
        lo, hi = self.blind_scale
        if not 0 < lo <= hi:
            raise WwError("blind_scale must be 0 < low <= high")
        klo, khi = self.blind_kl
        if not 0 < klo <= khi <= self.kl_limit_step:
            raise WwError("blind_kl must be 0 < low <= high <= kl_limit_step")
        if self.blind_choice not in ("size", "uniform"):
            raise WwError("blind_choice must be 'size' or 'uniform'")
        if self.blind_calib_texts < 1 or self.blind_calib_steps < 1:
            raise WwError("blind_calib_texts and blind_calib_steps must be >= 1")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CampaignConfig:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise WwError(f"unknown campaign settings: {sorted(unknown)}")
        conv: dict[str, Any] = {}
        for k, v in d.items():
            if k == "halving":
                v = tuple((int(a), int(b)) for a, b in v)
            elif isinstance(v, list):
                v = tuple(v)
            conv[k] = v
        cfg = cls(**conv)
        cfg.check()
        return cfg

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["halving"] = [list(s) for s in self.halving]
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    def answers_per_round(self) -> dict[str, int]:
        """Generated answers per round by purpose (validation includes the current version's side)."""
        k = len(self.seed_indices)
        val, prev_items = 0, 0
        for keep, items in self.halving:
            val += keep * (items - prev_items) * k
            prev_items = items
        val += self.validation_n * k  # the current version, once per item
        return {
            "discovery": self.discovery_n * k,
            "validation": val,
            "guard_after_commit": self.guard_n * len(self.guard_seed_indices),
        }
