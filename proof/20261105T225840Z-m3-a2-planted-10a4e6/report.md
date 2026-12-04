# A2 planted-defect test (Qwen3.5-0.8B)

Run `20261105T225840Z-m3-a2-planted-10a4e6`. Every number below is read from `results.json`.

**A2 FAILED**: 2 of 7 measurable conditions passed (rule: at least 6 measurable, all pass).

| condition | harm ΔNLL (SE) | measurable | top component | rank of planted | cos primary | cos secondary | recovery | pass |
|---|---|---|---|---|---|---|---|---|
| L04-token-r0.25 | -0.0232 (0.0055) | False | L23.mixer | 19 | 0.077 | 0.086 | 0.384 | None |
| L04-token-r1.0 | 0.2542 (0.0342) | True | L23.mixer | 4 | 0.021 | 0.035 | -0.179 | False |
| L04-random-r0.25 | 0.0111 (0.0040) | False | L23.mixer | 22 | 0.018 | 0.011 | -0.243 | None |
| L04-random-r1.0 | 0.3787 (0.0317) | True | L23.mixer | 14 | 0.072 | 0.061 | -0.099 | False |
| L12-token-r0.25 | -0.0154 (0.0094) | False | L23.mixer | 15 | 0.070 | 0.078 | 0.484 | None |
| L12-token-r1.0 | 0.6376 (0.0418) | True | L21.mlp | 4 | 0.113 | 0.116 | -0.042 | False |
| L12-random-r0.25 | 0.0487 (0.0035) | True | L23.mixer | 20 | 0.061 | 0.053 | 0.040 | False |
| L12-random-r1.0 | 0.7306 (0.0329) | True | L23.mixer | 7 | 0.113 | 0.109 | -0.016 | False |
| L20-token-r0.25 | -0.0067 (0.0057) | False | L20.mlp | 1 | 0.933 | 0.932 | 1.760 | None |
| L20-token-r1.0 | 17.5427 (0.4125) | True | L20.mlp | 1 | 0.996 | 0.996 | 1.000 | True |
| L20-random-r0.25 | 0.0128 (0.0032) | False | L23.mixer | 5 | 0.070 | 0.067 | -0.225 | None |
| L20-random-r1.0 | 0.5852 (0.0317) | True | L20.mlp | 1 | 0.996 | 0.996 | 0.988 | True |

Negative control (clean model, same diagnosis): top components L23.mixer 0.650, L20.mixer 0.508, L18.mlp 0.485, L21.mixer 0.433, L21.mlp 0.392

Secondary generation check (L12-token-r1.0, GSM8K train, thinking off, n = 128): clean 0.617, defect 0.000, repaired 0.008; defect − clean -0.617 (SE 0.043), repaired − clean -0.609 (SE 0.043); fail.

Elapsed: 416.0 s.

Reproduce: see `prereg.yaml` and the job files in `prompts/`; check with `ww verify 20261105T225840Z-m3-a2-planted-10a4e6`.
