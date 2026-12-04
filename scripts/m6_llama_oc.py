"""Operating characteristics of the M6 Llama pilot rules (prereg/M6-llama.yaml), on SYNTHETIC data (not measured).

Data model: each item has a latent difficulty on the logit scale, N(0, sigma^2), shared by every model; a model's
accuracy on a task is set by a logit shift fitted to its target accuracy; each item gets four Bernoulli samples.
Base GSM8K 0.726, IFEval 0.673 (FeatCal's published base values); the fine-tune gains ``gain`` on GSM8K and loses
``loss`` on IFEval; a merge keeps share ``k`` of the gain and recovers share ``r`` of the loss.

Usage: uv run python scripts/m6_llama_oc.py [SIMS]
"""

from __future__ import annotations

import sys

import numpy as np

from weightwright.experiments import m6_llama as p

N = {"gsm8k": 660, "ifeval": 270}
BASE = {"gsm8k": 0.726, "ifeval": 0.673}
SIGMA = 2.0
K = len(p.SEED_INDICES)


def expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def shift_for(acc: float, z: np.ndarray) -> float:
    """Logit shift s with mean(expit(z + s)) = acc (bisection; the mean grows with s)."""
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if expit(z + mid).mean() < acc:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sim_scores(rng, accs: dict[str, dict[str, float]]) -> dict:
    out: dict = {m: {} for m in accs}
    for t, n in N.items():
        z = rng.normal(0, SIGMA, n)
        for m, a in accs.items():
            prob = expit(z + shift_for(a[t], z))
            out[m][t] = rng.binomial(K, prob) / K
    return out


def run(gain: float, loss: float, merges: dict[str, tuple[float, float]], sims: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ft = {"gsm8k": BASE["gsm8k"] + gain, "ifeval": BASE["ifeval"] - loss}
    counts: dict[str, int] = {}
    for _ in range(sims):
        accs = {"base": BASE, "ft": ft}
        for name, (k, r) in merges.items():
            accs[name] = {"gsm8k": BASE["gsm8k"] + k * gain, "ifeval": ft["ifeval"] + r * loss}
        bm = p.boot_means(sim_scores(rng, accs), draws=2000, seed=int(rng.integers(1 << 31)))
        g = p.gate(bm, "base", "ft")
        key = (
            g["outcome"] if g["class"] != "qualifies" else p.repair(bm, "base", "ft", list(merges))["verdict"]
        )
        counts[key] = counts.get(key, 0) + 1
    return {k: round(v / sims, 2) for k, v in sorted(counts.items())}


def main() -> None:
    sims = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    print(f"sims per row {sims}; sigma {SIGMA}; {K} samples per item; synthetic, not measured")
    print("stage 1 (merges on the line):")
    for gain, loss in [(0.0, 0.0), (0.03, 0.03), (0.05, 0.07), (0.08, 0.143)]:
        print(f"  gain {gain:.3f} loss {loss:.3f}:", run(gain, loss, {"m": (0.5, 0.5)}, sims, 1))
    print("stage 2 at the published gap (gain 0.080, loss 0.143), five merges with the same shares:")
    for k, r in [(0.5, 0.5), (0.65, 0.65), (0.8, 0.8)]:
        merges = {f"m{i}": (k, r) for i in range(5)}
        print(f"  kept {k} recovered {r} (sum {k + r:.1f}):", run(0.08, 0.143, merges, sims, 2))


if __name__ == "__main__":
    main()
