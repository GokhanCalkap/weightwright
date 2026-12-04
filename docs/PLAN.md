# Weightwright plan (v3)

Plan v3 dates from 2026-11-07; status updated to 2026-11-11. It replaced an earlier plan centred on GSM8K quality
through reasoning-only edits (decisions D40, D41 in `DECISIONS.md`). Research behind every choice is in
`RESEARCH.md` §14–§21; results are in `RESULTS.md`.

**State (2026-11-11, D46, D47).** M6 (fine-tune repair) is closed at what the record shows (`RESULTS.md`). In short:
the plain merge keeps most of a fine-tune's gain and takes back most of its damage (three pre-registered
measurements, two model families); an edit placed by the editor's reasoning did better than the plain merge once,
on held-out items of one material; not shown are an advantage over an automatic search, a kept skill, and a
replication (gate 2, block 1 found no second material with a test-graded gain, §5.6). M7–M9 below were never
started; they stay as written, as plans.

## 1. Goal

Weightwright is becoming a **toolkit that improves open models, first in coding**, that others can reuse for other
domains. It changes models by:

1. **Fine-tune repair** (M6): given a base model and a fine-tune of it, keep the fine-tune's gain and undo its damage
   elsewhere, by comparing and recombining their weights. First experiment: E4.
2. **Task-aware structured pruning with recovery** (M7): find the units a task uses, remove the rest, recover with
   closed-form compensation and/or LoRA or distillation. Experiment: E5.
3. **Speed from tables and drafts** (M8): speculative decoding with the model's MTP head, retrieval drafts from a code
   datastore, n-gram tables built from a model or corpus. Speed only, never a quality claim. Experiment: E6.
4. **N-gram memory** (M9, research): can a lookup table stand in for part of a model? Starts with a cheap feasibility
   test; continues only on a "go". Experiment: E7.
5. **Reasoning-driven edit campaigns** (built in M5, `weightwright/campaign/`): an editor agent diagnoses and edits
   weights. On GSM8K quality it found no gain in two one-round development pilots (`RESULTS_EARLIER.md` §8); on a planted
   defect (M3) and on loop symptoms it works. It stays as a tool for behaviour fixes and as the editor arm of the
   other modules.

**Rule: a module enters the toolkit only after its own pre-registered experiment shows it works** (Phase A evidence,
§3). Null results are published too.

**Training (D40):** gradient methods (LoRA, distillation, fine-tuning) are allowed as labelled modules. Every report
attributes gains to their method ("edit +X, training +Y"). Experiments that ask whether reasoning-driven edits help
keep a no-training condition. Model outputs are used as training data only where the model's licence and terms allow
it (D21).

## 2. What exists (M1–M6 done)

- Evidence chain: run folders, manifests, append-only `events.log`, checksums, fingerprints, `ww verify`, proof pack
  (`proof/`), pre-registration lock (Phase A refuses an uncommitted pre-registration), failure guard (failed runs are
  kept).
- Engines: vLLM 0.33 generation worker (fresh process per evaluation, streaming loop detector, resource events),
  torch session with hooks (`runtime/`, `lab/`), parity test, bench.
- Edits: rank-1 / low-rank / sparse / dense intents, edit-program runner (CPU-only subprocess), scope rules, patch
  stack with bit-exact apply/revert/export.
- Evaluation: GSM8K and MATH packs (thinking off), k-sample evaluator, sealed-split evaluator, paired statistics, gain
  breakdown (finished vs cut answers), power tables.
- Campaign loop (`weightwright/campaign/`): rounds, discovery, diagnosis, analysis scripts, candidates, KL screening,
  successive-halving validation, commit rule, guard, stopping rule, editor workspace and brief, blind (KL-sized) and
  closed-form arms, detached jobs (`scripts/ww-detached.sh`).
- M6: `weightwright/merge/` (checkpoint-pair reader, WiSE-FT, LiNeS, per-component scales, task-vector statistics,
  streaming writer), `weightwright/bench/` (evaluation suite with sandboxed graders), `weightwright/repair/` (editor
  workspace, forward-only and generation probes, candidate evaluation, round record), the M6 experiments
  (`weightwright/experiments/m6_*.py`).
- Pinned data: GSM8K train/test, MATH train, MATH-500, LiveCodeBench lite, HumanEval+, MBPP+, IFEval, MMLU-Pro. Pinned
  models: the Qwen3.5 family and the fine-tune material in `models/registry.json`.

## 3. Evidence standard

Every Phase A run creates a run folder in the data directory: `manifest.json` (tool commit and dirty flag, `uv.lock`
hash, environment, GPU, model repo/revision/file hashes, dataset revisions and id-list hashes, seeds, sampling,
budgets, licences, authorizations), `prereg.yaml`, `prompts/`, `outputs/*.jsonl` (every raw output with seed, tokens,
finish reason, grade), `patches/` (with programs and rationales), `artifacts/`, `events.log`, `results.json` (every
metric with n, mean, SE and item ids), `report.md` (generated, no hand-typed numbers), `checksums.sha256`.

- **Pre-registration:** hypotheses, metrics, sample sizes, decision rules and thresholds are committed before the run.
  Before a Phase A run, a short `phase="dev"` smoke run measures lengths and time.
- **Reproduction:** every report gives the command to reproduce it; `ww verify` re-checks all hashes.
- **Never decide on a point estimate:** paired comparisons over items, several samples per item, common seeds,
  confidence intervals. M4 showed two 500-item runs of the same model differing by 2.55 points (`RESULTS_EARLIER.md` §7).
- **Labels:** every number traces to saved data; estimates are labelled as estimates; development runs are never
  evidence.
- **Third-party claims** (model cards, papers) are never reported as our results; we re-measure what we use.

## 4. Hardware

- One laptop GPU: NVIDIA RTX 5070 Ti Laptop, 12 GB VRAM (Blackwell). Windows 11 + WSL2 Ubuntu; WSL capped at 16 GB
  RAM and 8 GB swap. Data directory on the WSL ext4 disk.
- Qwen3.5-4B in BF16 loads in vLLM with 7.94 GiB for the text weights; generation fits with prefix caching off and a
  fixed 2 GiB KV cache; full fine-tuning does not fit; bf16 LoRA is about 10 GB (third-party figure, to be measured).
- Long jobs run detached inside WSL (`scripts/ww-detached.sh`) and are watched for errors, heat and throttling.

## 5. M6: fine-tune repair and experiment E4

### 5.1 Question
Can Weightwright take a coding fine-tune of Qwen3.5-4B and produce a model that **keeps (most of) its coding gain
while recovering general skills it lost**, better than the published data-free methods? And does a reasoning
editor, using measurements of where the gain and the damage sit, beat those methods?

### 5.2 Material (`RESEARCH.md` §15.1–15.2)
- Base: `Qwen/Qwen3.5-4B` @ `851bf6e8…` (instruct; every candidate descends from it).
- Candidate fine-tunes: `jsbaicenter/Aztec-Coder-4B` (full SFT + GRPO), `smirki/qwen3.5-4b-terminal-v1` (published
  LoRA delta). Control: `allenai/tmax-4b` (low-drift RL).
- **The fine-tune for E4 is chosen by measurement:** it must show, on our suite, a significant coding gain over the
  base AND a significant loss on at least one general guard. Without a measured trade-off there is nothing to repair.

### 5.3 Evaluation suite (`RESEARCH.md` §15.3, §17)
- **Coding:** LiveCodeBench lite v1–v6 split by a fixed hash into dev and sealed parts; graded in Docker by a port of
  the `lcb_runner` harness (identical to upstream on 93/93 answers). EvalPlus HumanEval+ (164) and MBPP+ (378) as a
  cheap check, graded by the unmodified upstream container.
- **General guards:** IFEval (541, rule-based), an MMLU-Pro subset (pinned revision, stratified), GSM8K.
- **Mode:** thinking on vs off is fixed in each pre-registration. Thinking-on answers are about 8× longer, and a full
  thinking-on suite costs about 70 GPU hours per model on this GPU [estimate, `RESEARCH.md` §18.2].
- **Terminal-Bench** is not part of the suite: a 4B model scores near the floor with wide intervals.
- **Contamination:** LiveCodeBench has no window newer than Qwen3.5, so absolute LCB scores are never reported as
  "unseen"; before/after comparisons on the same items are still valid.

### 5.4 Methods (`weightwright/merge/`, own code)
Streaming, tensor by tensor, over two checkpoints with a name map (`model.language_model.*` vs `model.*` prefixes;
missing MTP or vision tensors; BF16 vs F32 `A_log`; tied embeddings), writing a full checkpoint for vLLM. mergekit is
LGPL-3.0 and does not support Qwen3.5, so methods are re-implemented from the papers (`RESEARCH.md` §15.4):
1. WiSE-FT (α) and LiNeS (α, β by layer index). **Built.**
2. Spectral Unforgetting DG-Hard (per-matrix SVD of Δ, Marchenko–Pastur threshold; data-free).
3. Sparsifiers on Δ: TIES trim, DARE, Breadcrumbs, top-k% graft (Localize-and-Stitch).
4. AIM (base activation magnitudes from a calibration pass; applied after another method).
5. RegMean for base + one fine-tune.
6. HMA (three layer groups with their own α).
- **Diagnostics for the editor (the "map"):** per tensor and per layer: ‖Δ‖, relative ‖Δ‖/‖W‖, effective rank,
  spectrum, cosine to other fine-tunes; and component ablations (revert one component's Δ and measure the change on
  cheap prefill-only proxies, then confirm with generation on dev items).
- Every candidate passes the existing screens: KL limits on drift texts, cut share (loops), guard set.

### 5.5 E4 design (outline; exact numbers in a future `prereg/E4.yaml`)
- **Arms, all on the same sealed items with common seeds:** base; fine-tune; WiSE-FT; LiNeS; DG-Hard; TIES/DARE;
  **editor** (a campaign in a fresh session with a fixed brief: it reads the map and writes repair programs that set
  per-component scales or masks; no training in this arm); blind (random per-component scales, matched in distance).
- **Primary outcomes:** coding retention = (repaired − base) / (fine-tune − base) on the sealed coding set; general
  recovery = repaired − fine-tune on the guards. Both with paired CIs.
- **Selection bias:** every arm that tunes on dev gets the same dev budget; sealed items are opened once.

### 5.6 M6 status
1. **M6.0 merge module: done.** Reader, pair plan, writer, WiSE-FT, LiNeS, `ww merge plan|run`, registry with pinned
   weight hashes.
2. **M6.1 feasibility: done** (development run): Qwen3.5-4B fits with prefix caching off and a fixed 2 GiB KV cache;
   42 tokens/s at 1 request, 627 at 32 (`RESEARCH.md` §16).
3. **M6.2 evaluation suite: done.** Data fetched, `ww suite selftest` passes, LCB port identical to upstream on 93/93
   answers, split files committed, development smoke run (`RESEARCH.md` §17–§18).
4. **M6 pilot: done, null result `stop_no_clear_tradeoff`** (`RESEARCH.md` §19). With thinking off, Aztec-Coder-4B
   is worse than the base on both sides and smirki terminal-v1 equals the base: no repairable trade-off in this
   material in this mode.
5. **M6 Llama pilot (D44): done, `hope`** (run `20261109T143739Z-m6-llama-ffca5d`, `RESEARCH.md` §20.6). Material:
   Llama-3.2-3B-Instruct and the MergeBench math expert (published GSM8K +8.0, IFEval −14.3, third-party). Gate:
   GSM8K +7.6, IFEval −11.2 points; WiSE-FT 0.3 keeps all of the GSM8K gain and recovers 81 % of the IFEval loss.
   Caveat: most of the strict GSM8K gain is `\boxed{}` format compliance (lenient grader: +1.5).
6. **Editor round and pre-registered final: done, `positive`** (`RESEARCH.md` §20.7–20.11). The editor (an LLM in its
   own workspace, two candidates on dev items) mapped the task vector with forward-only probes; its candidate 1 (base
   plus the task vector in the MLPs of blocks 12–23) went to the final `prereg/M6-llama-final.yaml` (run
   `20261110T133041Z-m6-llama-final-e4b98e`): IFEval +4.7 against WiSE-FT 0.5 and at the base's level; GSM8K strict
   +11.4 against the base, +1.6 against WiSE-FT 0.3. Not reached: WiSE-FT 0.5's GSM8K together with the base's IFEval.
   Not tested: a matched automatic search and DG-Hard; a pre-specified control recipe from the same map is close to
   candidate 1.
7. **Gate 2, block 1 (D46): done, no second material** (`RESEARCH.md` §21). The Llama coding expert does not qualify
   (run `20261110T224254Z-m6-gate2-llama-coding-10f502`, `not_measurable`: coding gain +1.5, interval includes zero;
   IFEval damage 17.9). The gemma-2-2b-it experts (run `20261111T012922Z-m6-gate2-gemma-72f0fc`, `measurable`,
   selected: math): the coding expert shows no coding gain either (−0.6); the math expert gains 23.8 strict GSM8K
   points (5.7 lenient) and loses 7.2 IFEval points, and plain WiSE-FT 0.5 already gives more strict GSM8K than the
   expert with IFEval within 1.4 points of the base, so little headroom is left above the plain merge.
8. **Closed (D47).** No editor round on the Gemma math expert, no search arm, no further material.
9. **Not done, the main open question:** a matched automatic search, an arm that searches the editor's
   per-component space (random search or CMA-ES) with the same dev data and number of evaluations (`RESEARCH.md`
   §20.2). Without it an editor result can be explained as plain search.
10. **Quantization repair (E4-Q), written down, not started (D52):** how much of the quality lost between a 4-bit and a
   2-bit build can be won back by editing the 2-bit build under a byte budget (which components get 4 bits, which
   stay at 2, optionally a low-rank part of the difference in full precision). Same tools as fine-tune repair; a
   natural automatic arm (rank components by the probe's gain per byte); baselines are a uniform 3-bit build of the
   same size and the quantizer's own mixed recipe. Compensating quantization error is a mature field, so the
   established methods are read first.

## 6. M7: task-aware structured pruning and experiment E5
- **Units** (`RESEARCH.md` §15.5): MLP neurons; Gated DeltaNet value heads in equal numbers per key-head group;
  full-attention heads by GQA group; hidden channels (the embedding is 16 % of 4B). Depth pruning is avoided (it
  harms math and code in the literature). Head dims stay 128/256. Pruning is uniform per axis (the config has no
  per-layer sizes).
- **Importance:** Minitron-style activation scores on a coding and a general calibration set, standardised and
  combined (keep a unit if either set needs it).
- **Compensation without training:** least-squares refit of the following projection; FLAP-style statistics.
- **Recovery (labelled):** LoRA on all projections with gradient checkpointing; distillation from the unpruned model
  with teacher logits cached offline; chunked KL over the 248K vocabulary. Budget about 10⁸ tokens on this GPU [est].
- **First check:** a pruned Qwen3.5-0.8B must load and run in vLLM and transformers with a consistent smaller config.
- **E5:** e.g. 4B → about 3B "coding-focused"; outcomes: coding retained, general lost, speed and memory gained;
  arms: no recovery / LS compensation / LoRA / KD.
- **Guards learned from prior practice** (`RESEARCH.md` §15.8): a loop battery and a long-tail knowledge probe
  (PopQA), where pruned models lost most.

## 7. M8: speed from tables and drafts, experiment E6
- **MTP speculative decoding** (`{"method": "mtp", "num_speculative_tokens": 1}`), prefix caching off (open vLLM bug
  #53912). `ngram` prompt lookup is avoided on Qwen3.5 (open bug #39273).
- **Retrieval drafts (REST-style)** from a licence-clean code datastore; **n-gram tables built from a model**.
- **E6:** speed-up and acceptance length on the coding suite, and a hard check that outputs are identical to decoding
  without speculation (greedy) or distribution-equivalent (sampled). No quality claims in this module.

## 8. M9: n-gram memory research, experiment E7 (go/no-go first)
- **E7.0 feasibility:** on Qwen3.5-0.8B, record MLP outputs at several layers; key each position by its last n tokens
  (n = 0…4, with back-off); report held-out R² per layer and n; replace one MLP output with the lookup and measure the
  change in loss and KL. Go only if a layer's output is largely explained by n ≤ 3 and the functional check holds.
- **If go:** training-free insertion, then trained retrofits as labelled options. All published retrofits needed
  training (`RESEARCH.md` §15.7), and their gains are mostly factual, so expectations for coding are low.

### 8.1 Later idea (not planned): looped-layer models
If weight editing or fine-tune repair works on ordinary transformers, test the same methods on **looped
(recurrent-depth) transformers**, where one block of layers with shared weights runs several times per token. An
edit to a shared block acts at every loop step, so its effect may compound (a small edit, a large change) or the
damage may compound instead. Both are open questions, so this would be an exploratory study with its own
pre-registration, measuring besides the usual suite the effect against the number of loop steps, KL and drift per
step, and loops or repetition in the output.

## 9. Architecture
```
weightwright/
  provenance/ run folders, manifests, event log, checksums, proof pack
  protocol/   pre-registration lock
  config/, data/, models/  settings, pinned datasets, pinned model registry
  runtime/    vLLM worker, torch model session, loop detector
  lab/        activation capture, attribution scoring, drift/KL
  edits/      edit intents, programs, patch stack
  eval/       evaluators and paired statistics
  domains/    GSM8K and MATH packs
  campaign/   edit campaigns (editor, blind, closed-form arms)
  merge/      checkpoint pairs, repair methods
  bench/      evaluation suite: LCB, EvalPlus, IFEval, MMLU-Pro, GSM8K (Docker graders)
  experiments/ pre-registered experiments (ww exp …)
  (planned) prune/, speed/, memory/
```
Dependencies: Apache-2.0-compatible only (`DEPENDENCIES.md`); no code from LGPL/GPL projects.

## 10. Milestones

| M | Content | Done when |
|---|---|---|
| M1–M5 | Skeleton, engines, edits, evaluation, campaign loop | **Done** |
| M6 | Fine-tune repair: `merge/`, evaluation suite, material measurements, editor round, final | **Closed** at `RESULTS.md` (D47) |
| M7 | Structured pruning + recovery, E5 | E5 report |
| M8 | Speed: MTP, retrieval drafts, n-gram tables, E6 | E6 report (speed and identity checks) |
| M9 | N-gram memory: E7.0 feasibility, then E7 if go | E7.0 verdict; E7 report if go |
| M10 | Toolkit packaging: CLI polish, docs, a test with an agent that only has the docs | A fresh agent completes a repair and a prune from the docs |
| M11 | Release: public repository, PyPI, proof pack | Public release |

## 11. Risks
- **E4 may find that simple methods (DG-Hard, LiNeS) already do the job:** then the module ships them as defaults
  with our measurements, and the editor's value is the map and the audit trail, not a better score.
- **The third-party material shows no repairable trade-off** on our single-turn suite with thinking off (this is
  what the M6 pilot found). Options: thinking on (rented GPU), other material, or our own controlled fine-tune.
- **No time box per module yet.**
- **Merging can fail on large drift** (arXiv 2510.17776: degenerate repetition after merging): every candidate passes
  the cut-share screen.
- **Third-party fine-tunes:** claims unverified, licences vary, some are previews. We measure before we choose.
- **Hardware:** 4B generation with long thinking is slow on 12 GB.
- **Pruning a hybrid Gated DeltaNet model is unpublished**; vLLM loading of pruned configs is untested.
- **Evaluation contamination** (LCB older than Qwen3.5): only paired before/after comparisons are reported.
- **Scope creep:** five modules; each needs its own evidence before it enters the toolkit.
