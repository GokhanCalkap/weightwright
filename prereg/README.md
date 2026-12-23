# Pre-registrations

Each file here fixed the question, items, samples, arms and decision rule of one Phase A (evidence) run **before**
that run started. A Phase A command refuses to run unless its pre-registration is committed and unchanged, and the
run records the file's SHA-256 and commit (`prereg.json` in the run folder; copies in `proof/<run_id>/`).

**What an outside reader can and cannot check.** The files here can be checked against the SHA-256 that each run
recorded. The recorded commit IDs belong to the development repository, which is not public; this repository starts
with a single release commit. The order in time (committed first, run second) therefore cannot be confirmed from this
repository alone.

The files are kept exactly as they were committed, so their hashes still match the runs. Their wording is that of
the working notes at the time: they mention the project's operator ("the owner"), working sessions, the editor's working
folder and internal planning documents that are not part of this repository. They are records, not documentation; the current
description of each experiment is in `docs/RESULTS.md`, `docs/RESULTS_EARLIER.md` and `docs/RESEARCH.md`.

| File | Run(s) | Outcome |
|---|---|---|
| `M2.yaml` | M2 parity (two attempts), loop-symptom pilot, throughput bench | failed run (attempt 1), pass, pass, measurement (`docs/RESULTS_EARLIER.md` §1–4) |
| `M3-A2.yaml`, `M3-A2v2.yaml` | planted-defect test v1 and v2 | fail, then pass (`docs/RESULTS_EARLIER.md` §5–6) |
| `M4-AA.yaml` | A/A noise run | measurement (`docs/RESULTS_EARLIER.md` §7) |
| `M6-pilot.yaml` | M6 pilot on Qwen3.5-4B coding fine-tunes | `stop_no_clear_tradeoff` (`docs/RESULTS_EARLIER.md` §9–10) |
| `M6-llama.yaml` | M6 Llama pilot | `hope` (`docs/RESEARCH.md` §20.6) |
| `M6-llama-final.yaml` | the pre-registered final on held-out items | `positive` (`docs/RESULTS.md` §2) |
| `M6-gate2-llama-coding.yaml` | gate 2, block 1, Llama coding expert | `not_measurable` (`docs/RESEARCH.md` §21.4) |
| `M6-gate2-gemma.yaml` | gate 2, block 1, gemma-2-2b-it experts | `measurable` (`docs/RESEARCH.md` §21.7) |
