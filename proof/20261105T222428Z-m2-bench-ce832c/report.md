# M2 bench: throughput on this machine

Run `20261105T222428Z-m2-bench-ce832c`. Every number below is read from `results.json`.

| concurrency | new tokens | generated tokens/s | generation s | engine init s |
|---|---|---|---|---|
| 1 | 1024 | 107.9 | 9.49 | 44.18 |
| 16 | 1024 | 1279.4 | 12.81 | 42.99 |
| 64 | 1024 | 3828.7 | 17.12 | 44.67 |
| 32 | 8192 | 2887.4 | 90.79 | 42.91 |

| prefill tokens | s per pass | tokens/s |
|---|---|---|
| 512 | 0.0363 | 14091.3 |
| 4096 | 0.2278 | 17981.0 |

Reproduce: see `prereg.yaml` and the job files in `prompts/`; check with `ww verify 20261105T222428Z-m2-bench-ce832c`.
