# M4 A/A noise run: Qwen3.5-0.8B, thinking off

Run `20261106T230017Z-m4-aa-noise-6d9b8d`. Every number below is read from `results.json`.

## Calibration slice (GSM8K train, thinking off)

| | A | B | replay (A's seeds) |
|---|---|---|---|
| items × samples | 500 × [4] | 500 × [4] | 500 |
| accuracy | 57.5 % (SE 1.7 %) | 60.1 % (SE 1.7 %) | 57.5 % (SE 1.7 %) |
| cut at max tokens | 3.5 % (SE 0.5 %) | 4.3 % (SE 0.6 %) | 3.5 % (SE 0.5 %) |
| loop_end | 0.2 % (SE 0.1 %) | 0.5 % (SE 0.2 %) | 0.2 % (SE 0.1 %) |
| mean / median / p99 tokens | 1086 / 424 / 8192 | 1129 / 440 / 8192 | 1086 / 424 / 8192 |

- **A/A difference (B − A):** 2.5 %, SE 1.1 %, 95 % CI [0.3 %, 4.8 %]; includes zero: **False**
- **flip rate p_d** (one answer vs one answer, matched by slot): 0.274 over 2000 pairs
- per-item sd of the k-sample difference: 0.2542; mean within-item variance E[p(1−p)] (A and B pooled): 0.1333
- minimum detectable gain (80 % power, α = 0.05, same k, measured sd): n = 500: 3.2 %, n = 300: 4.1 %, n = 1319: 2.0 %
- gain breakdown of the A/A difference: finished answers 2.7 % (SE 1.1 %), cut changed -0.1 %
- **replay with the same seeds** (fresh engine process): identical texts 100.0 %; grade flips 0.000
- **base accuracy vs weightspace** (A and B pooled): 58.8 % vs 56.6 %; z = 0.62; consistent: **True** (rule |z| ≤ 2; different items: GSM8K train here, test there)

### Projected minimum detectable gain (from E[p(1−p)], A/A lower bound)

| items | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|
| 64 | 18.1 % | 12.8 % | 9.0 % | 6.4 % |
| 128 | 12.8 % | 9.0 % | 6.4 % | 4.5 % |
| 256 | 9.0 % | 6.4 % | 4.5 % | 3.2 % |
| 300 | 8.4 % | 5.9 % | 4.2 % | 3.0 % |
| 512 | 6.4 % | 4.5 % | 3.2 % | 2.3 % |
| 1000 | 4.6 % | 3.2 % | 2.3 % | 1.6 % |
| 1319 | 4.0 % | 2.8 % | 2.0 % | 1.4 % |

## Guard set (200 MATH train items, thinking off)

- accuracy A 41.2 % (SE 2.9 %), B 42.5 %; cut A 32.2 %, B 33.2 %
- A/A difference 1.2 % (SE 2.5 %); CI includes zero: **True**; p_d 0.258
- minimum detectable change (n = 200, [2] samples, measured sd): 7.0 %

## Answer format (Goodhart statistics, calibration A)

| empty | no box (finished) | several boxes | boxes disagree | unparsed | not one number | < 50 chars |
|---|---|---|---|---|---|---|
| 0.0 % | 0.0 % | 4.4 % | 0.8 % | 0.0 % | 0.3 % | 0.0 % |

## Loop detector, shadow mode (all answers of this run)

- answers 6800, finished 6310; fired 43: true stops 40, false stops 1, missed loops 0

**Harness checks:** calibration_aa_ci_includes_zero = False, guard_aa_ci_includes_zero = True, consistent_with_weightspace = True

Reproduce: see `prereg.yaml` and the job files in `prompts/`; check with `ww verify 20261106T230017Z-m4-aa-noise-6d9b8d`.
