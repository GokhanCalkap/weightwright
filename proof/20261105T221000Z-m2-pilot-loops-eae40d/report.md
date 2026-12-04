# M2 pilot: Qwen3.5-0.8B thinking-loop symptom

Run `20261105T221000Z-m2-pilot-loops-eae40d`. Every number below is read from `results.json`.

- answers: 30 (MATH train, thinking on, exp8 sampling, max 32768 tokens)
- cut at max tokens: 0.867 (SE 0.063)
- cut and ending in a verbatim loop (loop_end): 0.867
- accuracy: 0.133 (SE 0.063)
- mean tokens per answer: 28865
- throughput: 1110.9 generated tokens/s over 779.52 s

**Symptom reproduced: yes** (pre-registered rule: cut_share >= 0.5).

## Early-stop calibration data (interim; abort mode stays off)
- detector fired: 26; true stops: 26; false stops: 0 (of 4 finished answers); missed loops: 0
- tokens that abort mode would have saved: 666646 (77.0% of generated)

Reproduce: see `prereg.yaml` and the job files in `prompts/`; check with `ww verify 20261105T221000Z-m2-pilot-loops-eae40d`.
