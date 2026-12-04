# Earlier results (M2 to the M6 pilot, 2026-11-05 to 2026-11-08)

The finished experiments before the fine-tune repair material of `RESULTS.md`: engine parity, the planted-defect
test of the attribution method, the noise of the evaluation, the editor pilots on GSM8K and the first M6 pilot. This
file was written on 2026-11-09 and is kept as it was then; the current statement of what the project shows is
[`RESULTS.md`](RESULTS.md).

**Where the numbers come from.** Every number in the Phase A sections is read from the run's `results.json` or its
generated `report.md` in [`proof/`](../proof/). The run's **fingerprint** is the SHA-256 of its
`checksums.sha256`; `ww proof verify` checks every copied file against it. Sections marked *development* come from
the measured sections of [`RESEARCH.md`](RESEARCH.md); those runs are **not evidence** and are reported only
because they shaped the plan.

**Outcomes.** *pass* / *fail*: a pre-registered decision rule was applied. *null*: the pre-registered question was
answered with "no effect / nothing to act on". *measurement*: the run only measures (no pass/fail rule). Failed and
null results are part of the record and are listed in the same way as passes.

All Phase A runs below used one laptop GPU (12 GB, WSL2 Ubuntu), vLLM 0.33.0 and BF16 weights.

## Summary

| # | Experiment | Pre-registration | Run | Outcome |
|---|---|---|---|---|
| 1 | M2 parity, attempt 1 | `prereg/M2.yaml` | `20261105T220653Z-m2-parity-1e2e5e` | **failed run** (code bug before any measurement; kept) |
| 2 | M2 parity: vLLM vs torch log-probabilities | `prereg/M2.yaml` | `20261105T220818Z-m2-parity-074dcc` | **pass** |
| 3 | M2 loop-symptom pilot (Qwen3.5-0.8B, thinking on) | `prereg/M2.yaml` | `20261105T221000Z-m2-pilot-loops-eae40d` | **pass** (symptom reproduced) |
| 4 | M2 throughput bench | `prereg/M2.yaml` | `20261105T222428Z-m2-bench-ce832c` | measurement |
| 5 | M3 A2 planted-defect test, v1 (direct-logit attribution) | `prereg/M3-A2.yaml` | `20261105T225840Z-m3-a2-planted-10a4e6` | **FAIL** |
| 6 | M3 A2 planted-defect test, v2 (total-effect attribution, unseen layers) | `prereg/M3-A2v2.yaml` | `20261105T231326Z-m3-a2v2-planted-316fa4` | **pass** |
| 7 | M4 A/A noise run | `prereg/M4-AA.yaml` | `20261106T230017Z-m4-aa-noise-6d9b8d` | measurement; harness check **flagged** |
| 8 | M5 editor pilots on GSM8K | draft (never approved) | development runs | **no gain** (development, not evidence) |
| 9 | M6 pilot attempt 1 | `prereg/M6-pilot.yaml` v2 | `20261108T020748Z-m6-pilot-18b301` | **failed run** (code bug; kept in the data directory) |
| 10 | M6 pilot: is there damage to repair? | `prereg/M6-pilot.yaml` v2 | `20261108T021026Z-m6-pilot-29710b` | **null**: `stop_no_clear_tradeoff` |

Fingerprints (SHA-256 of `checksums.sha256`, from `proof/index.json`):

| Run | Fingerprint |
|---|---|
| `20261105T220653Z-m2-parity-1e2e5e` | `90e6c2e5ae086575f0c7a9e4cfd32d15c8037b1b3124dae8e9eb13c3ddcc8eb1` |
| `20261105T220818Z-m2-parity-074dcc` | `0c54f399cef1453b8f45ca4ea6d7eab53cc65bb377dfb854231c8a7a2ca44a15` |
| `20261105T221000Z-m2-pilot-loops-eae40d` | `99777bdf726e1792f6060bfcb085624910d4a1d43c4d3da36d406fae326a0def` |
| `20261105T222428Z-m2-bench-ce832c` | `f253e810a6f9602643f4533dfbbce3f98d55903d61df761d48bd95bfbd9f2159` |
| `20261105T225840Z-m3-a2-planted-10a4e6` | `4d2fdc418d99cf72d8a18c77d79b4c2d800b107c9fafff96f05ac8078f3e12a5` |
| `20261105T231326Z-m3-a2v2-planted-316fa4` | `dd3d48107834e58ce5de2fc8e2bc9771306025877ff05ab98b679a1e507a1520` |
| `20261106T230017Z-m4-aa-noise-6d9b8d` | `ac88389848861f18be92bcde6e6a0290f22042bb2dc9ae8f3ddba4a81fa18e3c` |
| `20261108T021026Z-m6-pilot-29710b` | `0cf2d386bd1bbee2e10385851d990e73ca49f071996b7c48eb84107094748ae6` |

SHA-256 of the pre-registration files (they match the hashes recorded in each run's `prereg.json`):
`M2.yaml` `d69e9f06…`, `M3-A2.yaml` `de94c02b…`, `M3-A2v2.yaml` `306d2f9d…`, `M4-AA.yaml` `82cac690…`,
`M6-pilot.yaml` `7a8e14d2…`.

---

## 1–2. M2 parity: do vLLM and torch agree?

**Question.** Generation runs in vLLM, diagnosis runs in torch. Do the two engines give the same teacher-forced
log-probabilities on Qwen3.5-0.8B, so that a diagnosis in one is valid for the other?

**Result: pass** (run `…220818Z-m2-parity-074dcc`). 16 MATH-train reference solutions, 4,180 scored tokens:

| Metric | Measured | Pre-registered threshold |
|---|---|---|
| mean \|Δ log-prob\| | 0.0167 nats | ≤ 0.05 |
| mean signed Δ (vLLM − torch) | −0.0008 | \|x\| ≤ 0.02 |
| top-1 agreement | 0.9888 | ≥ 0.97 |
| p99 / max \|Δ log-prob\| | 0.1406 / 0.3809 | reported |
| approximate KL on vLLM top-20 | 0.00052 | reported |

The first attempt (`…220653Z-m2-parity-1e2e5e`) stopped on a code bug before measuring anything. It is kept in the
proof pack, marked failed.

## 3. M2 loop-symptom pilot: does the published failure reproduce?

**Question.** The MIT CSAIL work reports that Qwen3.5-0.8B with thinking on runs into endless loops on math. Does that
symptom reproduce on our setup and on different items? Pre-registered rule: cut share ≥ 0.5.

**Result: pass, symptom reproduced** (run `…221000Z-m2-pilot-loops-eae40d`). 30 MATH-train items, thinking on,
32,768-token cap:

- cut at the token cap: **0.867** (SE 0.063); every cut answer ended in a verbatim loop (`loop_end` 0.867);
- accuracy 0.133 (SE 0.063): the 4 answers that finished were all correct;
- mean 28,865 tokens per answer.

Early-stop calibration (loop detector in shadow mode): fired on 26 answers, 26 true stops, 0 false stops (of only 4
finished answers), 0 missed loops; abort mode would have saved 666,646 tokens (77.0 % of the generated tokens).
Pooled with the M4 run (below), the detector had 1 false stop in 6,830 answers, which meets the pre-registered limit;
the pooled count is computed in `RESEARCH.md` §13.1 from the two runs' results.

## 4. M2 throughput bench (measurement)

Run `…222428Z-m2-bench-ce832c`, Qwen3.5-0.8B BF16:

| Concurrency × new tokens | Generated tokens/s |
|---|---|
| 1 × 1,024 | 107.9 |
| 16 × 1,024 | 1,279.4 |
| 64 × 1,024 | 3,828.7 |
| 32 × 8,192 | 2,887.4 |

Torch prefill: 14,091 tokens/s at 512 tokens, 17,981 tokens/s at 4,096 tokens.

## 5. M3 A2 planted-defect test, version 1: FAILED

**Question.** If we plant a known rank-1 defect `W += α d kᵀ` in an MLP down projection of Qwen3.5-0.8B, does the
diagnosis find the planted layer and direction, and does directional ablation repair it? Rule: at least 6
measurable conditions, all must pass.

**Result: FAIL** (run `…225840Z-m3-a2-planted-10a4e6`). **2 of 7 measurable conditions passed.**

- Defects in the late layer 20 were found (planted MLP ranked 1st, direction cosine 0.996, recovery 1.000 and 0.988).
- Defects in the early and middle layers 4 and 12 were not: the planted MLP ranked 4th to 20th, the top component was
  `L23.mixer` or `L21.mlp`, and recovery was at most 0.04.
- Secondary generation check (layer 12, GSM8K train, n = 128, thinking off): clean 0.617, defect 0.000,
  "repaired" 0.008. Fail.

**Cause.** The diagnosis used direct logit attribution, which measures only a component's *direct* path to the
logits. An early-layer defect does its harm through later layers, which that method cannot see. The negative control
(clean model) ranked the same late components at the top (`L23.mixer` 0.650, `L20.mixer` 0.508).

The failed version stays in the record. The fix was developed only on the v1 conditions and tested under a new
pre-registration on layers and seeds never used before.

## 6. M3 A2 planted-defect test, version 2: PASSED

**Question.** Same as v1, with total-effect attribution (attribution patching, gradients through all later layers),
tested on **unseen** layers 2, 9 and 16, new seeds and a new token. Rule: all 6 conditions at strength r = 1.0 are
measurable and pass; r = 0.5 is reported as a detection curve.

**Result: pass** (run `…231326Z-m3-a2v2-planted-316fa4`). **6 of 6 rule conditions passed.**

| Strength | Result |
|---|---|
| r = 1.0 (the rule) | all 6 measurable (harm 0.40–3.91 nats/token); planted MLP ranked 1st in all 6; direction cosine 0.915 (layer 2), 0.995–0.997 (layers 9, 16); recovery 0.987–1.034 |
| r = 0.5 (reported) | 3 of 6 measurable (harm 0.05–0.09); found once (layer 16 random: rank 1, cosine 0.979, recovery 0.881); the other two ranked 2nd and 4th |

- Secondary generation check (layer 9, GSM8K train, n = 128, thinking off): clean 0.594, defect 0.000, repaired
  0.531; repaired − clean −0.062 (SE 0.041). Pass.
- Detection limit: defects with harm below about 0.1 nats/token compete with the attribution background of the model's
  own errors (clean top scores 0.18–0.34) and are not reliably found.
- The same 128 items, seeds and clean checkpoint scored 0.617 in v1 and 0.594 in v2: vLLM batching differs between
  runs, so headline numbers need repeated seeds.

Note: `results.json` and `events.log` of both A2 runs are withheld from this snapshot (see
[`proof/README.md`](../proof/README.md)); the numbers above come from their `report.md`.

## 7. M4 A/A noise run: how much do two runs of the same model differ?

**Question.** Before any edit is judged, how large a difference appears between two runs of the **unchanged** model?
Qwen3.5-0.8B, thinking off, 500 GSM8K-train items × 4 samples per run (A: seed indices 0–3, B: 4–7, replay: 0–3
again in a fresh engine process), plus a 200-item MATH-train guard set × 2 samples. 6,800 answers.

**Result: measurement; the pre-registered harness check flagged the A/A difference.**

| | A | B |
|---|---|---|
| accuracy (SE) | 57.5 % (1.7) | 60.05 % (1.7) |
| cut at 8,192 tokens | 3.5 % | 4.3 % |

- **A/A difference B − A = +2.55 points, SE 1.14, 95 % CI [0.32, 4.78], z = 2.24.** The interval excludes zero, so the
  pre-registered check (`calibration_aa_ci_includes_zero`) is `False`. Two 500 × 4 runs of the same model differed by
  2.55 points with no change at all. The per-seed accuracies do not differ more than chance (exploratory check in
  `RESEARCH.md` §13.1), so this is read as a chance event (about 1 in 40), not a harness defect.
- Flip rate p_d 0.274 over 2,000 answer pairs; per-item SD of the 4-sample difference 0.254; mean within-item
  variance 0.133.
- **Minimum detectable gain** (80 % power, α = 0.05, 4 samples, measured SD): 2.0 points on 1,319 items, 3.2 on 500,
  4.1 on 300.
- **Replay with the same seeds in a fresh engine process: 100 % identical texts.** With common seeds, an unchanged
  model gives exactly zero difference.
- Base accuracy (A and B pooled) 58.8 % vs 56.6 % reported by `weightspace`; z = 0.62, consistent (rule |z| ≤ 2;
  different items).
- Guard set: A 41.25 %, B 42.5 %; difference +1.25 points (SE 2.49), the CI includes zero; minimum detectable change
  7.0 points.

**Consequence.** No decision in this project is made on a single pair of runs; every comparison is paired with
common seeds and reported with its interval.

## 8. M5 editor pilots on GSM8K (development, not evidence)

**Question.** Can a reasoning editor (an LLM coding agent in a fresh session with a fixed brief) raise GSM8K accuracy
of Qwen3.5 beyond loop removal, with thinking off?

**Result: no gain in one round, twice** (`RESEARCH.md` §14.5; development runs, not evidence).

- Qwen3.5-0.8B (run `20261107T044107Z-e2-mini-editor-smoke-08bf5f`): the editor screened one edit damping the
  "Wait, …" re-checking pattern; validation stage 2: +0.44 and −0.24 points (SE 0.83–0.86).
- Qwen3.5-2B (run `20261107T061825Z-e2-mini-editor-smoke-35fbdd`): the editor removed an error-weighted direction
  written by `L22.mlp`; validation stage 2: +0.05 and −0.05 points (SE 0.76).
- In both cases the editor read the remaining errors as comprehension slips (a dropped clause, a missed unit
  conversion) that no single direction carries.

The planned pre-registered GSM8K experiment (E2-mini) was shelved before any Phase A run; the project moved to
coding. One round per pilot is not evidence either way.

## 9–10. M6 pilot: is there damage to repair?

**Question.** Fine-tune repair needs material with a trade-off: a fine-tune that gains in coding and loses general
skills. Do two public coding fine-tunes of Qwen3.5-4B show such a trade-off on our suite? Stage 1 measures base,
Aztec-Coder-4B and smirki terminal-v1 on the same dev items (thinking off, one sample, 1,812 answers per model).
Stage 2 (simple merges) runs only if a fine-tune passes the gate.

**Result: null, `stop_no_clear_tradeoff`** (run `…021026Z-m6-pilot-29710b`; stage 2 not run).

Accuracy:

| Model | HumanEval+ | MBPP+ | LCB | coding mean | IFEval | MMLU-Pro | GSM8K | general mean |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B (base) | 0.774 | 0.651 | 0.560 | 0.662 | 0.822 | 0.730 | 0.942 | 0.831 |
| Aztec-Coder-4B | 0.762 | 0.638 | 0.385 | 0.595 | 0.741 | 0.707 | 0.942 | 0.796 |
| smirki terminal-v1 | 0.780 | 0.659 | 0.565 | 0.668 | 0.807 | 0.720 | 0.954 | 0.827 |

Gate (paired bootstrap; gain = fine-tune − base on coding, loss = base − fine-tune on general):

| Fine-tune | Coding gain (95 % CI) | General loss (95 % CI) | Class |
|---|---|---|---|
| Aztec-Coder-4B | −0.067 (−0.100 … −0.033) | +0.035 (+0.013 … +0.058) | no_clear_tradeoff |
| smirki terminal-v1 | +0.006 (−0.021 … +0.034) | +0.004 (−0.015 … +0.023) | no_clear_tradeoff |

- Per task (99 % CI), the only clear differences are Aztec's **LCB −0.175 (−0.270 … −0.080)** and **IFEval −0.081**
  (loss +0.081, +0.022 … +0.144). All other task differences of both fine-tunes have intervals that include zero.
- Aztec-Coder-4B is **worse than the base on both sides** in this mode; smirki terminal-v1 cannot be told apart from
  the base. Neither offers a trade-off to repair.
- What this does **not** say: nothing about repair methods, and nothing about these models with thinking on or on
  agentic terminal tasks, which are what they were trained for.
- Diagnostics (not used in the decision): cut share on LCB 20–24 % for all three models, loop share ≤ 1 %.
- GPU telemetry: max 88.7 °C, mean 84.6 °C; power max 141.8 W, mean 98.2 W; software thermal slowdown in 84 % of
  samples, hardware thermal slowdown 0 %.

**Failed attempt.** Attempt 1 (`20261108T020748Z-m6-pilot-18b301`) was refused by vLLM at the first engine start:
the GPU memory share was computed from `nvidia-smi`, which under WSL2 did not show the memory held by the Windows
desktop. The fix asks CUDA for free memory. The failed run is kept in the data directory; it is not yet in the proof
pack (`RESEARCH.md` §19.2).

**Next step** (pre-committed in the pre-registration): choose between measuring with thinking on (needs a larger
GPU), other material, or a controlled fine-tune of our own that gives a known trade-off to repair.
