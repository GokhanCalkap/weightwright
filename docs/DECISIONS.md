# Design decisions

The decisions that shaped Weightwright, with their reasons, oldest first. The numbers (D2, D21, …) are kept because
code comments and other documents cite them; a few internal, administrative entries are left out of this public
version, so the numbering has gaps. Decisions that were later replaced are marked as such.

## Starting design (2026-11-05)

| # | Topic | Decision |
|---|---|---|
| D2 | Teacher-guided editing | A stronger "teacher" model is used as a **diagnostician**, not as a mechanism to copy. Compare the models; triage each failure (ability present but suppressed vs ability missing); locate the failure in the student by teacher-forcing the teacher's text; derive a direction in the **student's own** activation space; turn it into a small weight edit that an editor LLM chooses and explains; verify against baselines. Reasons: `RESEARCH.md` §1.3, §2–§6. |
| D3 | Relation to `weightspace` | Own core; reuse ideas and, where useful, Apache-2.0 code with attribution in `NOTICE`; no runtime dependency on the package (`RESEARCH.md` §1.2.1). |
| D4 | Usage scenario | An LLM coding agent uses the tool through a CLI, asks the user for the model and budget, shows a cost estimate from a measured pilot, runs within the budget and writes a report. |
| D6 | Teacher isolation | The teacher runs with zero context: its own system prompt, no editor context, no tools beyond the student's task tools. |
| D7 | Quantized models | Edits are never written straight into 4-bit integers. Analysis may run on quantized weights; edits are stored in fp16/bf16 (as a low-rank patch or the touched tensor requantized), and survival is measured in the format that will be used (`RESEARCH.md` §8.1). |
| D9 | First test models | Qwen3.5-0.8B, then Qwen3.5-2B (Apache-2.0, pinned revisions in `weightwright/models/registry.json`). |
| D10 | Quantization ladder | Start at full precision, then test quantization levels one by one, recording everything (a planned experiment, E1; not part of the current plan). |
| D11 | Evidence standard | Everything must be provable from saved data: model hashes, every prompt, every raw output, every number in a report. A professional result is preferred over a fast one. |

## Plan v1–v2 (2026-11-05)

| # | Topic | Decision |
|---|---|---|
| D14 | Name | Weightwright; Python package `weightwright`, CLI command `ww`. |
| D15 | Licence | Apache-2.0. |
| D16 | Two phases | **Phase A** (build time): planted-defect tests, reproductions and full protocol runs, with full evidence, to prove the skeleton works. **Phase B** (normal use): only the edit protocol runs, with lighter evidence (D19). |
| D17 | GPU use | The model is on the GPU for the pre-test, short diagnosis passes (teacher-forcing, no generation), budgeted validation of candidate edits on a separate validation set, and the post-test. The test set is opened once, at the end. |
| D18 | Before/after answers | The questions and the student's answers before and after the protocol are saved in the run folder, so a user can compare them directly. On by default, with the user's consent; nothing is uploaded. |
| D19 | Evidence in normal runs | Light evidence: before/after answers (if D18 applies), manifest, the weight patch, the editor's rationale and the report. Intermediate files can be deleted; their hashes are kept. |
| D21 | Default teacher | **The default teacher is an open-weight model whose licence allows using its outputs** (for example a larger Qwen3.5, Apache-2.0), run locally or through an OpenAI-compatible API, or dataset reference solutions. Reason: the terms of some commercial model providers restrict using model outputs to develop other models without prior authorization (`RESEARCH.md` §10.9). Teachers from such providers are therefore available only after the user records that they hold the required authorization; every teacher carries a licence flag, and the tool refuses unknown or negative ones. |
| D22 | Editor freedom | The editor (an LLM coding agent) makes the weight edits and may use its own reasoning, not only the teacher's output, if it gives a sound rationale. Integrity rules (sealed test set, budgets, patch records) stay fixed. Scope defaults (for example frozen embeddings) can be lifted with a written rationale, which is logged and shown in the report. |
| D23 | Goal and method (partly replaced by D40) | Goal: quality improvement, not only loop fixing. Method at the time: reasoning-driven weight edits with no gradient training. The project is knowingly experimental; the tool must make gains possible and measure them honestly. |
| D24 | Iterative campaigns | The tool works in rounds; an improved model can be improved again until a plateau or the budget is reached. Versions are kept as a patch stack; any version can be restored. |
| D25 | Edit size | No fixed cap on the number of edited weights. The limits are the budget and the drift and guard limits. At scale, the editor writes edit programs that the tool runs, records and validates. |
| D26 | Testing across rounds | Rounds use fresh validation items. The sealed test set is opened once, at campaign end. |

## Experiment order and sizes (2026-11-07)

| # | Topic | Decision |
|---|---|---|
| D29 | Local teachers | Teachers run locally at zero cost: `Qwen/Qwen3.5-4B` (same family) and `google/gemma-4-E4B-it` (another family), both Apache-2.0. |
| D31 | GSM8K experiment design (E2-mini; shelved, see D41) | No teacher; thinking off; the whole GSM8K test split (1,319 items, 4 samples each) as the sealed test; arms with the same forward-pass budget: editor, blind search and a closed-form pipeline; an A/A noise run first. |
| D32 | Editor isolation and replication | The editor is not deterministic and could learn from earlier campaigns. Every editor campaign runs in a **fresh session** with the same fixed written brief and no access to other campaigns. At least 2 independent campaigns per editor arm (blind search: at least 2 seeds). Otherwise the comparison is labelled exploratory. |
| D33 | Teacher phase (E3; shelved with E2-mini) | Planned after a positive GSM8K result: the same setup with local teachers (Qwen3.5-4B, then Gemma 4 E4B), a prefill-only check of how much a teacher's solution text adds beyond the dataset's reference solution, and a two-stage evaluation on the sealed test. The terminology is "edit campaign", never "training". |
| D34 | Later directions | Only after evidence from the local experiments: stronger API teachers whose terms allow using outputs for model development, larger students, other domains. |
| D35 | Publishing results | Every result is published in the proof pack and report, including failures and null results. |
| D36 | Proof pack location | In the repository (`proof/`): per run the pre-registration, manifest, results, report, event log and checksums. Large raw files stay in the data directory and are linked by SHA-256. |
| D38 | Blind-search and KL settings | (a) Blind edits are sized by KL, not by a fixed fraction of the top singular value: the matrix is chosen with probability proportional to its weight count, and the edit size is set by bisection so that the KL on 16 drift texts hits a target drawn log-uniform from [0.003, 0.5]. Reason: the original size range changed nothing measurable, and the same relative size changes KL by orders of magnitude between tensors (`RESEARCH.md` §14.2). (b) KL limits 0.5 per step and 1.0 in total: drift-text NLL is unchanged up to KL ≈ 0.6 and rises clearly from KL ≈ 1. |
| D39 | GSM8K student | After a 0.8B development pilot, Qwen3.5-2B was chosen as the GSM8K student: 82.9 % vs 57.5 % on the calibration slice and about half the per-item noise (`RESEARCH.md` §14.5). |

## Plan v3: a coding toolkit (2026-11-07)

| # | Topic | Decision |
|---|---|---|
| D40 | Training allowed; coding first (replaces the no-training part of D23) | (a) Gradient methods (LoRA, distillation after pruning, fine-tuning) are allowed as **labelled modules**. Reports attribute every gain to its method ("edit +X, training +Y"), so the editor's own contribution stays measurable. Experiments that ask whether reasoning-driven edits help keep a no-training condition. Outputs of models whose terms restrict that use are not used as training data without authorization (D21). (b) Main goal: improve open models in coding, with a toolkit others can reuse for other domains; each module is added only after its own pre-registered experiment. (c) Next experiment: fine-tune repair on Qwen3.5-4B, using public coding fine-tunes of the same base as material. |
| D41 | Plan v3 and module order | The GSM8K experiment (E2-mini) is shelved after two development pilots with no gain. Module order: M6 fine-tune repair (E4) → M7 task-aware pruning with recovery (E5) → M8 speed from drafts and tables (E6, speed only) → M9 n-gram memory research (E7, feasibility test first). |
| D42 | Fine-tune material | Aztec-Coder-4B and smirki terminal-v1 as candidate fine-tunes, tmax-4b as a low-drift control. Qwopus3.5-4B-Coder is left out: its card says Apache-2.0, but it was trained on outputs of a model whose provider's terms restrict that use, so its `output_use` stays `unknown` and it is not downloaded. |

## M6 pilot design review (2026-11-08)

| # | Topic | Decision |
|---|---|---|
| D43 | M6 pilot pre-registration v2 | Before the first run, an independent review simulated the pilot's decision rules (`RESEARCH.md` §19.1). Accepted fixes: two stop outcomes (small but clear trade-off / no clear trade-off) instead of "no damage"; stage 2 declared a one-sided screen with a pre-committed next step for every outcome; NaN-safe bounds; diagnostics in the report. Items, sizes, thresholds, merges and seeds unchanged; a larger, roughly twice as long design was not taken. |

## M6 on ready-made material, and the claim (2026-11-09 to 2026-11-11)

| # | Topic | Decision |
|---|---|---|
| D44 | M6 fallback material | After the pilot's `stop_no_clear_tradeoff` (`RESEARCH.md` §19.3), ready-made material whose **published** numbers already show a trade-off was preferred to training a fine-tune of our own (any domain is enough to see whether the method works; it must run on the local GPU). From the search (`RESEARCH.md` §20.1): **Llama-3.2-3B-Instruct and its MergeBench math expert** (published GSM8K +8.0, IFEval −14.3). The pilot is pre-registered as `prereg/M6-llama.yaml`; v2 raised the samples per item from four to eight to sharpen the stage 2 screen, before any run. It uses half of the GSM8K test split, because the train-split items are in the fine-tune's training data. |
| D45 | Looped models (idea) | Noted for later: try the editing and repair methods on looped (recurrent-depth) transformers once they work on ordinary models; effects may compound over loop steps, for better or worse (`PLAN.md` §8.1). Not scheduled. |
| D46 | Gate 2, block 1 | Fixed before any run in `prereg/M6-gate2-llama-coding.yaml` and `prereg/M6-gate2-gemma.yaml`: second material first the MergeBench coding expert of Llama-3.2-3B-Instruct, and if it does not qualify, the MergeBench experts of gemma-2-2b-it (base from a mirror only if its weight hashes equal Google's); gate = gain and damage with 95 % paired intervals above zero and a damage of at least 3 IFEval points; sixteen samples per item; if only the Gemma math expert qualifies, go on with it and report the answer-format share; at most three attempts per run; prompts and graders not adapted to a model. Results: `RESEARCH.md` §21 (Llama coding `not_measurable`; Gemma `measurable`, math expert). |
| D47 | The claim | After block 1 the project was closed at what the record shows: (1) editing weights after fine-tuning, without training, keeps most of the gain and takes back most of the damage (the plain merge, three pre-registered measurements); (2) an edit placed by the editor's reasoning did better than the plain merge (shown once, on held-out items). Not claimed: that an LLM is needed, or that it is the best method. Stated with it: the candidate is not the best single score on either task, and the result is not replicated. The statement lives in `docs/RESULTS.md`; `README.md` and the plan follow it. No editor round on the Gemma math expert, no search arm and no further material were run. |
| D52 | Quantization repair deferred | Editing to win back the loss between a 4-bit and a 2-bit build (`PLAN.md`, E4-Q) is written down as a possible later test, not run; advanced methods already exist for quantization. |
| D53 | The edited model on Hugging Face | The editor's candidate `mlp12-23-full` is published as `GokhanCalkap/Llama-3.2-3B-Instruct-math-fable-repaired`; its card (`release/huggingface/`) states only what `docs/RESULTS.md` states. |

## Release (2026-12-04)

| # | Topic | Decision |
|---|---|---|
| D56 | Release on its own | The repository is released on its own, as a toolkit with one documented case study, at the claim of D47. An earlier plan to release it together with other projects and after a re-test elsewhere was dropped. Nothing new was measured for the release. |

## Open questions

- Where the large raw files (all answers, activations) are published so that every hash in the proof pack can be
  checked.
- Whether the editor's edit beats an automatic search with the same budget, or other training-free methods applied
  by depth (for example LiNeS, which the merge tools implement but which was not run on the final items).
- A second material with a real, test-graded skill gain to keep (gate 2's coding experts showed none).
