# M6 Llama pilot: does a simple merge repair the math expert's damage?

Run `20261109T143739Z-m6-llama-ffca5d`. Every number below is read from `results.json`.

## Accuracy (mean over items of the per-item mean of 8 samples)

| model | gsm8k | ifeval | mmlu-pro | humanevalplus |
|---|---|---|---|---|
| llama-3.2-3b-instruct | 0.713 | 0.686 | 0.384 | 0.528 |
| mergebench-llama-3.2-3b-math | 0.789 | 0.574 | 0.339 | 0.514 |
| wise-ft-0.3 | 0.808 | 0.664 | 0.379 | 0.535 |
| wise-ft-0.5 | 0.832 | 0.632 | 0.379 | 0.530 |
| wise-ft-0.7 | 0.824 | 0.618 | 0.349 | 0.526 |
| lines-0.3 | 0.824 | 0.634 | 0.370 | 0.538 |
| lines-0.5 | 0.821 | 0.620 | 0.357 | 0.529 |

## Stage 1 gate

- gain (gsm8k): +0.076 (95 % CI +0.056 … +0.096); clearly above zero: True; passed: True
- loss (ifeval): +0.112 (95 % CI +0.076 … +0.149); clearly above zero: True; passed: True
- class: qualifies

## Stage 2: merges

| merge | gain kept | loss recovered | sum | sum bounds | draws without gap | hope |
|---|---|---|---|---|---|---|
| wise-ft-0.3 | 1.25 | 0.81 | 2.06 | 1.77 … 2.50 | 0 | True |
| wise-ft-0.5 | 1.57 | 0.52 | 2.09 | 1.77 … 2.57 | 0 | True |
| wise-ft-0.7 | 1.47 | 0.40 | 1.86 | 1.59 … 2.28 | 0 | False |
| lines-0.3 | 1.46 | 0.54 | 2.00 | 1.72 … 2.41 | 0 | True |
| lines-0.5 | 1.42 | 0.42 | 1.84 | 1.58 … 2.21 | 0 | False |

## Diagnostics (not used in decisions): cut share / loop share / mean tokens

| model | gsm8k | ifeval | mmlu-pro | humanevalplus | gsm8k no answer |
|---|---|---|---|---|---|
| llama-3.2-3b-instruct | 0.003 / 0.001 / 222 | 0.006 / 0.004 / 375 | 0.068 / 0.048 / 693 | 0.000 / 0.000 / 376 | 0.133 |
| mergebench-llama-3.2-3b-math | 0.023 / 0.020 / 298 | 0.015 / 0.021 / 415 | 0.087 / 0.130 / 913 | 0.001 / 0.001 / 383 | 0.060 |
| wise-ft-0.3 | 0.005 / 0.003 / 233 | 0.006 / 0.005 / 374 | 0.117 / 0.080 / 872 | 0.000 / 0.000 / 372 | 0.034 |
| wise-ft-0.5 | 0.006 / 0.004 / 237 | 0.005 / 0.007 / 369 | 0.122 / 0.092 / 893 | 0.000 / 0.000 / 368 | 0.013 |
| wise-ft-0.7 | 0.014 / 0.009 / 267 | 0.008 / 0.009 / 380 | 0.138 / 0.116 / 970 | 0.000 / 0.000 / 379 | 0.018 |
| lines-0.3 | 0.006 / 0.005 / 231 | 0.006 / 0.010 / 373 | 0.098 / 0.121 / 926 | 0.000 / 0.000 / 369 | 0.011 |
| lines-0.5 | 0.012 / 0.010 / 256 | 0.009 / 0.014 / 385 | 0.090 / 0.116 / 900 | 0.000 / 0.000 / 379 | 0.019 |

**Conclusion:** hope

Meaning and next step (from the prereg): A simple merge keeps at least half of the gain and recovers at least half of the damage, clearly better than the straight line: weight-space repair works on this material. Next: prereg the full repair comparison on this material (stronger baselines such as DG-Hard, a matched automatic search, and the editor arm), with half B of the GSM8K test and the IFEval sealed half as the final test.


GPU: max 89.9 °C (mean 85.4), power max 140.3 W (mean 98.4), thermal slowdown share hw 0.0 / sw 0.9328, 3469 samples

Reproduce: see `prereg.yaml` and the job files in `prompts/`; check with `ww verify 20261109T143739Z-m6-llama-ffca5d`.
