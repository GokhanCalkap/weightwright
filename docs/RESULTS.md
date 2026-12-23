# What the record shows

State of 2026-11-11, unchanged since. This file is the short statement of what Weightwright's pre-registered runs
show and what they do not. Every number is copied from a run report through `docs/RESEARCH.md` (sections given);
every Phase A run named here is in `proof/` and passes `ww proof verify`. The statement was fixed on 2026-11-11
(`docs/DECISIONS.md` D47).

## The claim

> On one material (Llama-3.2-3B-Instruct and its MergeBench math fine-tune), in a pre-registered final on held-out
> items, a training-free weight edit chosen by an LLM editor's reasoning kept the fine-tune's gain, recovered 94 %
> of its instruction-following damage, and gave a better balance than plain WiSE-FT merges. This result has not
> been replicated on a second material.

In two parts:

1. **Editing weights after fine-tuning, without any training, keeps most of a fine-tune's gain and takes back
   most of its damage.** Shown with the plain merge alone (WiSE-FT, a published method) in three pre-registered
   measurements, on two model families.
2. **An edit that the editor places by reasoning (some components fully, others not at all) does better than the
   plain merge.** Shown once, on held-out items, on one material.

Not claimed: that an LLM is needed to find such an edit, that it beats an automatic search or other published
training-free methods, or that the gain it keeps is a skill rather than an answer format.

## 1. The plain merge

WiSE-FT with one scale for the whole model: `θ = θ_base + α (θ_fine-tune − θ_base)`. Accuracy in %, per-item mean
over the samples.

| material, items | model | GSM8K strict | IFEval | gain kept | damage recovered |
|---|---|---|---|---|---|
| Llama math, dev (pilot, §20.6) | base / fine-tune | 71.3 / 78.9 | 68.6 / 57.4 | | |
| | WiSE-FT 0.3 | 80.8 | 66.4 | all | 81 % |
| Llama math, held-out (final, §20.11) | base / fine-tune | 69.3 / 78.9 | 70.1 / 57.0 | | |
| | WiSE-FT 0.3 | 79.1 | 66.9 | 102 % | 76 % |
| | WiSE-FT 0.5 | 81.7 | 64.6 | 129 % | 58 % |
| Gemma math, dev (block 1, §21.7) | base / fine-tune | 39.3 / 63.2 | 54.7 / 47.5 | | |
| | WiSE-FT 0.3 | 53.9 | 53.5 | 61 % | 84 % |
| | WiSE-FT 0.5 | 67.0 | 53.3 | 116 % | 81 % |

- The gain comes early along α and the damage late, so a merge sits well above the straight line between the two
  models. On Gemma, WiSE-FT 0.5 is 3.9 points (+2.3 … +5.4) above the fine-tune itself on strict GSM8K.
- The α that works differs by material; it has to be measured.
- This is a re-measurement of a known method (Wortsman et al. 2022), not a new one (`RESEARCH.md` §20.2).

## 2. The editor's edit against the plain merge

Final run `20261110T133041Z-m6-llama-final-e4b98e` (prereg `M6-llama-final` v1): GSM8K test half B (659 items, 8
samples) and the IFEval sealed half (271 prompts, 16 samples), opened once. The candidate was chosen on other
items before the run: the fine-tune's change kept in full in the MLPs of blocks 12–23 and dropped everywhere else.

| model | GSM8K strict | GSM8K lenient | IFEval |
|---|---|---|---|
| base | 69.3 | 77.9 | 70.1 |
| fine-tune | 78.9 | 82.2 | 57.0 |
| WiSE-FT 0.3 | 79.1 | 80.7 | 66.9 |
| WiSE-FT 0.5 | 81.7 | 81.9 | 64.6 |
| control recipe (WiSE-FT 0.5, blocks 0–11 and MLPs 24–27 at the base) | 80.1 | 81.2 | 68.1 |
| **editor's candidate** | 80.7 | 81.3 | 69.3 |

Candidate minus each model, points, paired 95 % bootstrap intervals over items:

| against | GSM8K strict | IFEval |
|---|---|---|
| base | +11.4 (+9.7 … +13.1) | −0.8 (−2.2 … +0.5) |
| WiSE-FT 0.3 | +1.6 (+0.4 … +2.7) | +2.3 (+1.0 … +3.8) |
| WiSE-FT 0.5 | −1.0 (−2.1 … +0.0) | +4.7 (+2.8 … +6.6) |
| control recipe | +0.6 (−0.4 … +1.5) | +1.2 (+0.0 … +2.4) |

- All three pre-registered criteria hold (outcome `positive`). The candidate keeps the strict gain (share kept
  1.18, 1.03 … 1.37) and recovers 94 % of the damage (0.84 … 1.04); the plain merges recover 58–76 %.
- It is ahead of WiSE-FT 0.3 on both tasks. Against WiSE-FT 0.5 it trades about one GSM8K point (not clear) for
  4.7 IFEval points. It is not the best single score on either task: WiSE-FT 0.5 is higher on GSM8K, the base on
  IFEval (not distinguishable from the candidate).
- No side effect was flagged on MMLU-Pro or HumanEval+ (dev, §20.11).

## 3. What is not shown

- **Reasoning against search.** No automatic-search arm and no other training-free baseline (for example DG-Hard)
  was run. A simple pre-specified rule taken from the editor's own probe map (the control recipe) is close to the
  candidate, so the map carries most of the result and the exact choice of tensors little.
- **A kept skill.** On both math fine-tunes most of the strict GSM8K gain is the habit of writing the answer in
  `\boxed{}`. With the lenient grader the fine-tune's gain is 4.3 points on Llama's held-out items (the candidate
  keeps 3.4, about 79 % of it, WiSE-FT 0.5 4.0) and 5.7 (+3.7 … +7.7) on Gemma (WiSE-FT 0.5 keeps 3.8); point values where no
  interval is given.
- **A second material.** Gate 2, block 1 (§21) measured three more MergeBench fine-tunes. Neither coding
  fine-tune shows a coding gain on HumanEval+ and MBPP+ (Llama +1.5 (−1.8 … +4.8), Gemma −0.6 (−4.5 … +3.3); 271
  items, 16 samples), though both lose IFEval clearly (17.9 and 9.4 points), so there was no test-graded gain to
  keep. The Gemma math fine-tune qualifies, but the plain merge already leaves only about 1.4 IFEval points to
  the base, the size of the noise; no editor round was run on it.
- **The original aim** (WiSE-FT 0.5's GSM8K together with the base's IFEval) was not reached.
- Earlier null results stay in the record: no trade-off in two Qwen3.5-4B coding fine-tunes with thinking off
  (§19.3), and no gain from one-round editor campaigns on GSM8K quality (§14.5).

## 4. Limits

One final, on one pair of models of 3.2B parameters; the second family (2.6B) was measured on dev items only and
without an editor round. Small models, our prompts and sampling. Secondary comparisons are not corrected for their
number. The editor is one model (`claude-fable-5-2`) in one round with two candidates.

## 5. Runs behind this file

| run | prereg | outcome |
|---|---|---|
| `20261109T143739Z-m6-llama-ffca5d` | `M6-llama` v2 | `hope`: simple merges repair the math fine-tune |
| `20261110T133041Z-m6-llama-final-e4b98e` | `M6-llama-final` v1 | `positive` on held-out items |
| `20261110T224254Z-m6-gate2-llama-coding-10f502` | `M6-gate2-llama-coding` v1 | `not_measurable`: no clear coding gain |
| `20261111T012922Z-m6-gate2-gemma-72f0fc` | `M6-gate2-gemma` v1 | `measurable`: math fine-tune; coding fine-tune shows no gain |
| `20261108T021026Z-m6-pilot-29710b` | `M6-pilot` v2 | `stop_no_clear_tradeoff` (Qwen3.5-4B coding fine-tunes) |

Check them with `ww proof verify`. The editor's round (transcript, notes, probe maps, candidates) is stored as
run `20261110T210457Z-m6-llama-repair-record-7efa91`. That record is not part of this repository, so how the editor
reached its choice cannot be checked from the public files.

The earlier finished experiments (engine parity, the planted-defect test, the evaluation noise run, the editor
pilots on GSM8K and the first M6 pilot) are described in [`RESULTS_EARLIER.md`](RESULTS_EARLIER.md).
