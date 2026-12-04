# M6 pilot: is there damage to repair, and does a simple merge repair it?

Run `20261108T021026Z-m6-pilot-29710b`. Every number below is read from `results.json`.

## Accuracy (dev items, thinking off, one sample)

| model | humanevalplus | mbppplus | lcb | coding_mean | ifeval | mmlu-pro | gsm8k | general_mean |
|---|---|---|---|---|---|---|---|---|
| qwen3.5-4b | 0.774 | 0.651 | 0.560 | 0.662 | 0.822 | 0.730 | 0.942 | 0.831 |
| aztec-coder-4b | 0.762 | 0.638 | 0.385 | 0.595 | 0.741 | 0.707 | 0.942 | 0.796 |
| smirki-terminal-v1 | 0.780 | 0.659 | 0.565 | 0.668 | 0.807 | 0.720 | 0.954 | 0.827 |

## Stage 1 gate

- aztec-coder-4b gain: domain -0.067 (95 % CI -0.100 … -0.033); passed via None []; clearly above zero: False
- aztec-coder-4b loss: domain +0.035 (95 % CI +0.013 … +0.058); passed via None []; clearly above zero: True
- aztec-coder-4b class: no_clear_tradeoff
- smirki-terminal-v1 gain: domain +0.006 (95 % CI -0.021 … +0.034); passed via None []; clearly above zero: False
- smirki-terminal-v1 loss: domain +0.004 (95 % CI -0.015 … +0.023); passed via None []; clearly above zero: False
- smirki-terminal-v1 class: no_clear_tradeoff
- qualified: []; chosen: None

## Diagnostics (not used in decisions): cut share / loop share / mean tokens

| model | humanevalplus | mbppplus | lcb | ifeval | mmlu-pro | gsm8k |
|---|---|---|---|---|---|---|
| qwen3.5-4b | 0.000 / 0.000 / 301 | 0.005 / 0.003 / 395 | 0.235 / 0.000 / 3543 | 0.000 / 0.000 / 276 | 0.027 / 0.003 / 1387 | 0.000 / 0.000 / 454 |
| aztec-coder-4b | 0.000 / 0.000 / 278 | 0.005 / 0.000 / 373 | 0.200 / 0.010 / 2580 | 0.000 / 0.000 / 303 | 0.027 / 0.000 / 1409 | 0.000 / 0.000 / 385 |
| smirki-terminal-v1 | 0.000 / 0.000 / 391 | 0.008 / 0.000 / 396 | 0.210 / 0.000 / 3263 | 0.000 / 0.000 / 312 | 0.037 / 0.003 / 1445 | 0.000 / 0.000 / 478 |

**Conclusion:** stop_no_clear_tradeoff

Meaning and next step (from the prereg): No fine-tune shows both a coding gain and a general loss clearly above zero on this suite (thinking off, single turn; at these sizes a domain difference of about 4 points is the smallest clear one). An answer about this material in this mode, not about repair methods. Next: decide with the owner between measuring the trade-off with thinking on (rented GPU), other material, or our own controlled fine-tune (PLAN §11).


GPU: max 88.7 °C (mean 84.6), power max 141.76 W (mean 98.2), thermal slowdown share hw 0.0 / sw 0.8412, 724 samples

Reproduce: see `prereg.yaml` and the job files in `prompts/`; check with `ww verify 20261108T021026Z-m6-pilot-29710b`.
