# A2 planted-defect test v2 (Qwen3.5-0.8B)

Run `20261105T231326Z-m3-a2v2-planted-316fa4`. Every number below is read from `results.json`.

**A2 v2 PASSED**: 6 of 6 rule conditions passed (9 of 12 measurable). Rule: all 6 conditions with r = 1.0 are measurable and pass all three; r = 0.5 conditions are reported (detection curve), not part of the rule.

| condition | harm ΔNLL (SE) | measurable | top component | rank of planted | cos primary | cos secondary | recovery | pass |
|---|---|---|---|---|---|---|---|---|
| L02-token-r0.5 | -0.0170 (0.0106) | False | L23.mixer | 4 | 0.017 | 0.022 | 1.111 | False |
| L02-token-r1.0 | 0.4754 (0.0312) | True | L02.mlp | 1 | 0.915 | 0.911 | 1.003 | True |
| L02-random-r0.5 | -0.0344 (0.0107) | False | L23.mixer | 47 | 0.027 | 0.028 | 0.867 | False |
| L02-random-r1.0 | 0.4480 (0.0379) | True | L02.mlp | 1 | 0.915 | 0.915 | 1.003 | True |
| L09-token-r0.5 | 0.0872 (0.0110) | True | L22.mixer | 4 | 0.025 | 0.025 | 0.005 | False |
| L09-token-r1.0 | 0.7426 (0.0306) | True | L09.mlp | 1 | 0.997 | 0.997 | 1.017 | True |
| L09-random-r0.5 | 0.0071 (0.0084) | False | L23.mixer | 38 | 0.028 | 0.029 | -4.222 | False |
| L09-random-r1.0 | 0.4036 (0.0262) | True | L09.mlp | 1 | 0.997 | 0.997 | 1.034 | True |
| L16-token-r0.5 | 0.0521 (0.0067) | True | L22.mixer | 2 | 0.091 | 0.091 | 0.606 | False |
| L16-token-r1.0 | 3.9115 (0.2121) | True | L16.mlp | 1 | 0.995 | 0.995 | 0.997 | True |
| L16-random-r0.5 | 0.0699 (0.0068) | True | L16.mlp | 1 | 0.979 | 0.976 | 0.881 | False |
| L16-random-r1.0 | 0.6263 (0.0408) | True | L16.mlp | 1 | 0.995 | 0.995 | 0.987 | True |

Negative control (clean model, same diagnosis): top components L22.mixer 0.342, L23.mixer 0.270, L18.mlp 0.243, L03.mlp 0.213, L21.mixer 0.180

Secondary generation check (L09-token-r1.0, GSM8K train, thinking off, n = 128): clean 0.594, defect 0.000, repaired 0.531; defect − clean -0.594 (SE 0.044), repaired − clean -0.062 (SE 0.041); pass.

Elapsed: 397.3 s.

Reproduce: see `prereg.yaml` and the job files in `prompts/`; check with `ww verify 20261105T231326Z-m3-a2v2-planted-316fa4`.
