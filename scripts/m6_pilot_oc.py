"""Operating characteristics of the M6 pilot decision rules (prereg/M6-pilot.yaml), on synthetic data.

Uses the pilot's own ``boot_means``, ``gate`` and ``repair``. Not evidence about any model: it answers "if the true
effects were X, how often would the pilot say Y?" at the pilot's item counts.

Data model: per task, every item has a latent difficulty u ~ N(0, sigma) on the logit scale shared by all models (so
model differences are paired, as on real items); model m answers correctly with probability
sigmoid(logit0 + d_m + u), one sample per item. d_m is solved so the model's mean accuracy over the items moves by
the target number of points. Base accuracies are the thinking-off suite smoke values (RESEARCH.md §18.1, rounded).

Run: uv run python scripts/m6_pilot_oc.py [sims] (default 200; seeds fixed, output deterministic).
"""

from __future__ import annotations

import sys

import numpy as np

from weightwright.experiments import m6_pilot as P

N = {"humanevalplus": 164, "mbppplus": 378, "lcb": 200, "ifeval": 270, "mmlu-pro": 300, "gsm8k": 500}
BASE_ACC = {
    "humanevalplus": 0.67,
    "mbppplus": 0.60,
    "lcb": 0.52,
    "ifeval": 0.80,
    "mmlu-pro": 0.70,
    "gsm8k": 0.92,
}
SIGMA = 2.0
DRAWS = 2000  # the pilot uses 10,000; 2,000 is enough for the quantiles here and keeps this fast
MERGES = ["m1", "m2", "m3"]


def _sig(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _solve(logit0: float, u: np.ndarray, target: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _sig(logit0 + mid + u).mean() < target else (lo, mid)
    return (lo + hi) / 2


def simulate(rng: np.random.Generator, deltas: dict[str, dict[str, float]]) -> dict:
    scores: dict = {m: {} for m in deltas}
    for t, n in N.items():
        u = rng.normal(0, SIGMA, n)
        for m, d in deltas.items():
            target = min(max(BASE_ACC[t] + d.get(t, 0.0), 0.01), 0.99)
            p = _sig(_solve(0.0, u, target) + u)
            scores[m][t] = (rng.random(n) < p).astype(float)
    return scores


def arms(gap: float, share: float | None) -> dict[str, dict[str, float]]:
    d = {"base": {}, "ft": {**{t: gap for t in P.CODING}, **{t: -gap for t in P.GENERAL}}}
    if share is not None:  # every merge keeps `share` of the gain and recovers `share` of the loss
        for m in MERGES:
            d[m] = {**{t: share * gap for t in P.CODING}, **{t: -(1 - share) * gap for t in P.GENERAL}}
    return d


def stage1(rng: np.random.Generator, gap: float, sims: int) -> dict[str, float]:
    counts = {"qualifies": 0, "small_tradeoff": 0, "no_clear_tradeoff": 0}
    for _ in range(sims):
        bm = P.boot_means(simulate(rng, arms(gap, None)), DRAWS, int(rng.integers(1 << 31)))
        counts[P.gate(bm, "base", ["ft"])["per_fine_tune"]["ft"]["class"]] += 1
    return {k: round(v / sims, 2) for k, v in counts.items()}


def stage2(rng: np.random.Generator, gap: float, share: float, sims: int) -> dict[str, float]:
    counts = {"gate_not_passed": 0, "hope": 0, "no_repair_by_simple_merges": 0, "undetermined": 0}
    for _ in range(sims):
        bm = P.boot_means(simulate(rng, arms(gap, share)), DRAWS, int(rng.integers(1 << 31)))
        g = P.gate(bm, "base", ["ft"])
        if g["chosen"] is None:
            counts["gate_not_passed"] += 1
            continue
        s = g["per_fine_tune"]["ft"]
        counts[
            P.repair(bm, "base", "ft", MERGES, s["gain"]["metric_tasks"], s["loss"]["metric_tasks"])[
                "verdict"
            ]
        ] += 1
    return {k: round(v / sims, 2) for k, v in counts.items()}


def main() -> None:
    sims = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(20261108)
    print(f"sigma {SIGMA}, {sims} simulated pilots per row, {DRAWS} bootstrap draws")
    print("stage 1 (true per-task gain = true per-task loss):")
    for gap in (0.0, 0.03, 0.05, 0.08, 0.10, 0.12):
        print(f"  {gap * 100:4.0f} points: {stage1(rng, gap, sims)}")
    print("stage 2 (three merges, all with the same true shares; sum of shares = 2 x share; line = 1.0):")
    for gap in (0.10, 0.15):
        for share in (0.5, 0.65, 0.8):
            print(f"  gap {gap * 100:.0f}, sum {2 * share:.1f}: {stage2(rng, gap, share, sims)}")


if __name__ == "__main__":
    main()
