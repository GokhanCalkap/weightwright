# M6 gate 2, block 1 (gemma): is there a gain and a damage to repair?

Run `20261111T012922Z-m6-gate2-gemma-72f0fc`. Every number below is read from `results.json`.

**Outcome: measurable** (rule fixed in the prereg before this run; points, paired 95 % bootstrap intervals over items)

## Stage 1: gate

- **coding** (`mergebench-gemma-2-2b-it-coding`): gain on humanevalplus + mbppplus -0.6 (-4.5 … +3.3), clear: False; damage on ifeval +9.4 (+6.0 … +12.9), clear: True, at least 3 points: True; **qualifies: False** (gain_not_clear)
  - gain per task (reported): humanevalplus +6.7 (-0.6 … +14.3); mbppplus -3.8 (-8.3 … +0.7)
- **math** (`mergebench-gemma-2-2b-it-math`): gain on gsm8k +23.8 (+21.2 … +26.3), clear: True; damage on ifeval +7.2 (+4.1 … +10.4), clear: True, at least 3 points: True; **qualifies: True**
  - GSM8K gain with the lenient grader (reported): +5.7 (+3.7 … +7.7)
- selected expert: math

## Accuracy (mean over items of the per-item mean of 16 samples)

| model | ifeval | humanevalplus | mbppplus | gsm8k | gsm8k-lenient |
|---|---|---|---|---|---|
| gemma-2-2b-it | 0.547 | 0.404 | 0.429 | 0.393 | 0.664 |
| mergebench-gemma-2-2b-it-coding | 0.453 | 0.471 | 0.391 | - | - |
| mergebench-gemma-2-2b-it-math | 0.475 | - | - | 0.632 | 0.721 |
| wise-ft-0.3 | 0.535 | - | - | 0.539 | 0.693 |
| wise-ft-0.5 | 0.533 | - | - | 0.670 | 0.702 |

Items: ifeval 270, humanevalplus 82, mbppplus 189, gsm8k 660

## Stage 2: merges of the math expert (reported, no decision)

| merge | gain − base | gain − expert | guard − base | guard − expert | gain kept | loss recovered |
|---|---|---|---|---|---|---|
| wise-ft-0.3 | +14.5 (+12.5 … +16.5) | -9.3 (-11.3 … -7.4) | -1.2 (-2.5 … +0.1) | +6.0 (+3.1 … +9.0) | 0.61 (0.55 … 0.67) | 0.84 (0.65 … 1.02) |
| wise-ft-0.5 | +27.7 (+25.2 … +30.1) | +3.9 (+2.3 … +5.4) | -1.4 (-3.2 … +0.3) | +5.8 (+3.2 … +8.5) | 1.16 (1.10 … 1.24) | 0.81 (0.61 … 1.05) |

## Diagnostics (not used in decisions)

| model | task | cut share | loop share | mean tokens | no code fence | base tests | no boxed answer |
|---|---|---|---|---|---|---|---|
| gemma-2-2b-it | ifeval | 0.014 | 0.007 | 359 | - | - | - |
| gemma-2-2b-it | humanevalplus | 0.001 | 0.000 | 483 | 0.000 | 0.449 | - |
| gemma-2-2b-it | mbppplus | 0.000 | 0.000 | 454 | 0.000 | 0.528 | - |
| gemma-2-2b-it | gsm8k | 0.004 | 0.000 | 208 | - | - | 0.445 |
| mergebench-gemma-2-2b-it-coding | ifeval | 0.011 | 0.009 | 313 | - | - | - |
| mergebench-gemma-2-2b-it-coding | humanevalplus | 0.000 | 0.000 | 235 | 0.001 | 0.504 | - |
| mergebench-gemma-2-2b-it-coding | mbppplus | 0.003 | 0.002 | 222 | 0.001 | 0.470 | - |
| mergebench-gemma-2-2b-it-math | ifeval | 0.147 | 0.133 | 912 | - | - | - |
| mergebench-gemma-2-2b-it-math | gsm8k | 0.026 | 0.012 | 339 | - | - | 0.154 |
| wise-ft-0.3 | ifeval | 0.017 | 0.013 | 383 | - | - | - |
| wise-ft-0.3 | gsm8k | 0.011 | 0.001 | 262 | - | - | 0.252 |
| wise-ft-0.5 | ifeval | 0.020 | 0.015 | 400 | - | - | - |
| wise-ft-0.5 | gsm8k | 0.008 | 0.001 | 268 | - | - | 0.067 |

## Evaluation seconds

| evaluation | seconds |
|---|---|
| gemma-2-2b-it__ifeval | 1409 |
| gemma-2-2b-it__humanevalplus | 869 |
| gemma-2-2b-it__mbppplus | 1394 |
| gemma-2-2b-it__gsm8k | 1566 |
| mergebench-gemma-2-2b-it-coding__ifeval | 1156 |
| mergebench-gemma-2-2b-it-coding__humanevalplus | 613 |
| mergebench-gemma-2-2b-it-coding__mbppplus | 928 |
| mergebench-gemma-2-2b-it-math__ifeval | 7187 |
| mergebench-gemma-2-2b-it-math__gsm8k | 4033 |
| wise-ft-0.3__ifeval | 1685 |
| wise-ft-0.3__gsm8k | 2475 |
| wise-ft-0.5__ifeval | 1805 |
| wise-ft-0.5__gsm8k | 2396 |
| total | 27516 |

Meaning and next step (from the prereg): An expert of gemma-2-2b-it has a gain and an IFEval damage clearly above zero on our graders, with a damage of at least 3 points (the report names the selected expert). Next (owner's decision of 2026-11-11): the two WiSE-FT merges of this run are the plain baselines; the build session stops and reports. If the selected expert is the math expert, the owner decides whether a gain that may be mostly answer format is material worth a repair round. Tools for the Gemma architecture (probe, search arm, workspace) are built only after the owner's go-ahead.


GPU: max 89.8 °C (mean 84.5), power max 139.36 W (mean 91.0), thermal slowdown share hw 0.0 / sw 0.8998, 1827 samples

Reproduce: see `prereg.yaml` and the job files in `prompts/`; check with `ww verify 20261111T012922Z-m6-gate2-gemma-72f0fc`.
