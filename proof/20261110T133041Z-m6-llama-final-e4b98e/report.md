# M6 Llama final: candidate 1 against the base and the merges on the held-out items

Run `20261110T133041Z-m6-llama-final-e4b98e`. Every number below is read from `results.json`.

**Outcome: positive** (criteria fixed in the prereg before this run; points, paired 95 % bootstrap interval over items)

- P1, damage repaired: IFEval, candidate 1 minus WiSE-FT 0.5 = +4.7 (+2.8 … +6.6); above zero with an interval that excludes zero: **True**
- P2, at the base's level: IFEval, candidate 1 minus base = -0.8 (-2.2 … +0.5); lower end at or above -3.0: **True**
- P3, gain kept: GSM8K strict, candidate 1 minus base = +11.4 (+9.7 … +13.1); above zero with an interval that excludes zero: True; candidate 1 minus WiSE-FT 0.3 = +1.6 (+0.4 … +2.7); lower end at or above -2.0: True; both: **True**

Meaning (from the prereg): P1, P2 and P3 hold on the held-out items: candidate 1 repairs the instruction-following damage clearly better than WiSE-FT 0.5, is at the base's level on IFEval and keeps the GSM8K strict gain. This is one material and a gain that is mostly an answer format; it is not a comparison with an automatic search. Next (the owner's three-gate path): the owner reviews the closing; gate 2 (the same workflow on a small model whose fine-tune gain is a real skill) is decided at that review and is started by nobody before.


Owner's aim (information, point values): GSM8K 80.7 vs WiSE-FT 0.5 81.7; IFEval 69.3 vs base 70.1; both reached: False

## Accuracy (%; GSM8K half B, 659 items × 8 samples; IFEval sealed half, 271 prompts × 16 samples)

| model | GSM8K strict | GSM8K lenient | IFEval |
|---|---|---|---|
| **cand-mlp12-23-full** | 80.7 | 81.3 | 69.3 |
| llama-3.2-3b-instruct | 69.3 | 77.9 | 70.1 |
| wise-ft-0.5 | 81.7 | 81.9 | 64.6 |
| wise-ft-0.3 | 79.1 | 80.7 | 66.9 |
| ctrl-wise05-blocks12-27 | 80.1 | 81.2 | 68.1 |
| mergebench-llama-3.2-3b-math | 78.9 | 82.2 | 57.0 |

## Candidate 1 minus each model (points, paired 95 % interval)

| reference | GSM8K strict | GSM8K lenient | IFEval |
|---|---|---|---|
| llama-3.2-3b-instruct | +11.4 (+9.7 … +13.1) | +3.4 (+2.1 … +4.8) | -0.8 (-2.2 … +0.5) |
| wise-ft-0.5 | -1.0 (-2.1 … +0.0) | -0.6 (-1.7 … +0.4) | +4.7 (+2.8 … +6.6) |
| wise-ft-0.3 | +1.6 (+0.4 … +2.7) | +0.6 (-0.4 … +1.7) | +2.3 (+1.0 … +3.8) |
| ctrl-wise05-blocks12-27 | +0.6 (-0.4 … +1.5) | +0.1 (-0.9 … +1.0) | +1.2 (+0.0 … +2.4) |
| mergebench-llama-3.2-3b-math | +1.7 (+0.3 … +3.1) | -0.9 (-2.2 … +0.4) | +12.2 (+9.4 … +15.1) |

## Shares (straight line between base and fine-tune: kept + recovered = 1)

| model | GSM8K gain kept | IFEval loss recovered | sum |
|---|---|---|---|
| cand-mlp12-23-full | 1.18 (1.03 … 1.37) | 0.94 (0.84 … 1.04) | 2.12 (1.94 … 2.33) |
| wise-ft-0.3 | 1.02 (0.88 … 1.20) | 0.76 (0.66 … 0.87) | 1.78 (1.61 … 1.99) |
| wise-ft-0.5 | 1.29 (1.14 … 1.48) | 0.58 (0.46 … 0.70) | 1.86 (1.68 … 2.10) |

## Diagnostics (sample level, not used in the criteria)

| model | GSM8K boxed share | accuracy when boxed | GSM8K cut / loop / mean tokens | IFEval cut / loop / mean tokens |
|---|---|---|---|---|
| cand-mlp12-23-full | 97.7 | 82.6 | 0.8 / 0.5 / 238 | 1.0 / 0.8 / 379 |
| llama-3.2-3b-instruct | 84.8 | 81.7 | 0.4 / 0.2 / 226 | 0.8 / 0.6 / 378 |
| wise-ft-0.5 | 98.3 | 83.2 | 1.1 / 0.7 / 258 | 1.3 / 1.3 / 393 |
| wise-ft-0.3 | 95.1 | 83.2 | 0.7 / 0.4 / 244 | 1.2 / 1.0 / 389 |
| ctrl-wise05-blocks12-27 | 96.6 | 82.9 | 0.6 / 0.4 / 233 | 0.9 / 1.0 / 382 |
| mergebench-llama-3.2-3b-math | 93.9 | 84.0 | 2.0 / 1.7 / 284 | 1.5 / 2.0 / 416 |

## IFEval by instruction type (instruction level, strict, %; n = instructions of that type per sample)

| instruction | n | cand-mlp12-23-full | llama-3.2-3b-instruct | wise-ft-0.5 | wise-ft-0.3 | ctrl-wise05-blocks12-27 | mergebench-llama-3.2-3b-math |
|---|---|---|---|---|---|---|---|
| change_case:capital_word_frequency | 11 | 66 | 71 | 61 | 64 | 67 | 55 |
| change_case:english_capital | 12 | 64 | 58 | 72 | 64 | 67 | 67 |
| change_case:english_lowercase | 23 | 83 | 81 | 86 | 85 | 83 | 85 |
| combination:repeat_prompt | 20 | 62 | 62 | 55 | 57 | 62 | 42 |
| combination:two_responses | 10 | 69 | 71 | 57 | 71 | 65 | 36 |
| detectable_content:number_placeholders | 15 | 69 | 77 | 68 | 68 | 69 | 61 |
| detectable_content:postscript | 15 | 95 | 94 | 90 | 94 | 93 | 83 |
| detectable_format:constrained_response | 3 | 100 | 100 | 100 | 100 | 100 | 98 |
| detectable_format:json_format | 11 | 52 | 56 | 41 | 52 | 52 | 26 |
| detectable_format:multiple_sections | 9 | 86 | 88 | 81 | 87 | 85 | 74 |
| detectable_format:number_bullet_lists | 13 | 81 | 82 | 79 | 79 | 84 | 78 |
| detectable_format:number_highlighted_sections | 23 | 89 | 93 | 83 | 86 | 87 | 77 |
| detectable_format:title | 13 | 95 | 95 | 91 | 93 | 94 | 94 |
| keywords:existence | 21 | 85 | 86 | 86 | 86 | 81 | 81 |
| keywords:forbidden_words | 27 | 78 | 77 | 71 | 75 | 76 | 72 |
| keywords:frequency | 23 | 83 | 84 | 78 | 80 | 82 | 73 |
| keywords:letter_frequency | 14 | 68 | 70 | 64 | 65 | 65 | 59 |
| language:response_language | 17 | 89 | 89 | 92 | 92 | 90 | 89 |
| length_constraints:nth_paragraph_first_word | 8 | 53 | 49 | 55 | 53 | 48 | 53 |
| length_constraints:number_paragraphs | 14 | 42 | 47 | 31 | 33 | 42 | 16 |
| length_constraints:number_sentences | 22 | 65 | 61 | 62 | 61 | 67 | 60 |
| length_constraints:number_words | 25 | 84 | 85 | 75 | 80 | 83 | 68 |
| punctuation:no_comma | 32 | 88 | 94 | 87 | 87 | 88 | 67 |
| startend:end_checker | 10 | 88 | 88 | 78 | 84 | 85 | 72 |
| startend:quotation | 22 | 87 | 86 | 81 | 86 | 87 | 79 |

## Evaluation seconds

| evaluation | seconds |
|---|---|
| cand-mlp12-23-full__gsm8k | 1319 |
| cand-mlp12-23-full__ifeval | 1803 |
| llama-3.2-3b-instruct__gsm8k | 1098 |
| llama-3.2-3b-instruct__ifeval | 1742 |
| wise-ft-0.5__gsm8k | 1538 |
| wise-ft-0.5__ifeval | 1965 |
| wise-ft-0.3__gsm8k | 1384 |
| wise-ft-0.3__ifeval | 1920 |
| ctrl-wise05-blocks12-27__gsm8k | 1236 |
| ctrl-wise05-blocks12-27__ifeval | 1825 |
| mergebench-llama-3.2-3b-math__gsm8k | 2139 |
| mergebench-llama-3.2-3b-math__ifeval | 2169 |

GPU: max 89.6 °C (mean 86.2), power max 139.63 W, thermal slowdown share hw 0.0 / sw 0.9634, 1338 samples; attempts: 1

Reproduce: see `prereg.yaml` and the job files in `prompts/`; check with `ww verify 20261110T133041Z-m6-llama-final-e4b98e`.
