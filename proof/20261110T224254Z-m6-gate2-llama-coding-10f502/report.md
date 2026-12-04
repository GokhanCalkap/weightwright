# M6 gate 2, block 1 (llama-coding): is there a gain and a damage to repair?

Run `20261110T224254Z-m6-gate2-llama-coding-10f502`. Every number below is read from `results.json`.

**Outcome: not_measurable** (rule fixed in the prereg before this run; points, paired 95 % bootstrap intervals over items)

## Stage 1: gate

- **coding** (`mergebench-llama-3.2-3b-coding`): gain on humanevalplus + mbppplus +1.5 (-1.8 … +4.8), clear: False; damage on ifeval +17.9 (+14.1 … +21.8), clear: True, at least 3 points: True; **qualifies: False** (gain_not_clear)
  - gain per task (reported): humanevalplus -0.8 (-6.2 … +4.4); mbppplus +2.5 (-1.7 … +6.6)
- selected expert: none

## Accuracy (mean over items of the per-item mean of 16 samples)

| model | ifeval | humanevalplus | mbppplus |
|---|---|---|---|
| llama-3.2-3b-instruct | 0.684 | 0.544 | 0.530 |
| mergebench-llama-3.2-3b-coding | 0.505 | 0.536 | 0.555 |

Items: ifeval 270, humanevalplus 82, mbppplus 189

## Diagnostics (not used in decisions)

| model | task | cut share | loop share | mean tokens | no code fence | base tests | no boxed answer |
|---|---|---|---|---|---|---|---|
| llama-3.2-3b-instruct | ifeval | 0.004 | 0.003 | 367 | - | - | - |
| llama-3.2-3b-instruct | humanevalplus | 0.000 | 0.000 | 383 | 0.000 | 0.582 | - |
| llama-3.2-3b-instruct | mbppplus | 0.001 | 0.001 | 244 | 0.000 | 0.651 | - |
| mergebench-llama-3.2-3b-coding | ifeval | 0.003 | 0.004 | 259 | - | - | - |
| mergebench-llama-3.2-3b-coding | humanevalplus | 0.000 | 0.000 | 229 | 0.001 | 0.580 | - |
| mergebench-llama-3.2-3b-coding | mbppplus | 0.004 | 0.000 | 175 | 0.002 | 0.651 | - |

## Evaluation seconds

| evaluation | seconds |
|---|---|
| llama-3.2-3b-instruct__ifeval | 1403 |
| llama-3.2-3b-instruct__humanevalplus | 807 |
| llama-3.2-3b-instruct__mbppplus | 1103 |
| mergebench-llama-3.2-3b-coding__ifeval | 943 |
| mergebench-llama-3.2-3b-coding__humanevalplus | 640 |
| mergebench-llama-3.2-3b-coding__mbppplus | 1041 |
| total | 5937 |

Meaning and next step (from the prereg): The gate did not pass: the coding gain, the IFEval damage, or both are not clearly above zero on our graders, or the damage is below 3 points (the report says which). This material cannot test whether the repair keeps a real skill. Next (owner's decision of 2026-11-11): the build session prepares the MergeBench experts of gemma-2-2b-it (math and coding; base from a mirror only if its weight hashes equal Google's) and runs their block 1 under their own pre-registration with this same gate, if every check passes and it can start before 12:00 local time; otherwise it stops and reports.


GPU: max 89.4 °C (mean 77.4), power max 139.68 W (mean 70.9), thermal slowdown share hw 0.0 / sw 0.6263, 396 samples

Reproduce: see `prereg.yaml` and the job files in `prompts/`; check with `ww verify 20261110T224254Z-m6-gate2-llama-coding-10f502`.
