# Research notes

Literature notes and measured findings behind Weightwright, kept in the order they were written (2026-11-05 to
2026-11-11). §1–§10 are the literature and design research; §11, §13, §19, §20 and §21 hold Phase A (evidence)
results next to development measurements, each marked; §14, §16 and §18 hold development measurements, which are
**not evidence**; §15 and §17 are the research for the plan (coding, fine-tune repair, pruning, speed, n-gram memory)
and the evaluation suite. A summary of
finished experiments is in `RESULTS.md`. Some sections were left out of this public version (an internal
provider integration test, a provider price table and an internal to-do list), so section numbers have gaps.

Verification level is marked per source:
- **[read]** the page was read (fully or mostly).
- **[partial]** only part of the text was read; the rest came from a summary.
- **[abstract]** only the abstract or search snippets were seen.

---

## 1. The starting point: weight-space programming

### 1.1 Paper blog: "Sparks of Weight-Space Programming" [read]

Takehi, Teoh, Zhang, Khattab (MIT CSAIL), blog post, 2026-11-02.
https://rikiyat.github.io/blog/weight-space-programming/

- **Editor:** GPT-6 Astra.
- **Experiment 8 setup:** Qwen3.5-0.8B with thinking on. The editor had a Python kernel over the weights (no GPU) and a budget of 10, 25 or 50 "forward passes". One forward pass is up to 512 generated answers or 1,024 teacher-forced texts. Gradients and training were not allowed.
- **What happened:** "85 of its first 96 practice answers ran to the 32,768-token limit." Astra traced the looping to "one direction written by the MLPs of layers 15 and 19" and "subtracted that direction from 64 output columns in each" (131,072 weights, 0.016 %). The page does not describe the tracing method.
- **Results (50 forward passes):**

  | Benchmark | Base | Edited |
  |---|---|---|
  | MATH-500 | 7.9 | 48.1 |
  | GSM8K | 13.8 | 67.1 |
  | IFEval | 21.0 | 62.3 |
  | Share of answers hitting the length cap | 93 % | 33 % |

  With 10 or 25 forward passes "the loops barely went away".
- **Baselines:** only the unedited model. No prompt, sampling or LoRA baseline was run.
- **Key limitation (Gemma 3 270M follow-up):** MATH-500 moved 6.8 → 7.7 at best. In the authors' words: "Editing weights could remove an obstacle that hid an ability, but it could not add an ability the model lacked."
- **Closest thing to a two-model setup (Experiment 7):** Astra had to tell an honest model from a sycophantic one. It failed from the weights alone. It succeeded only when given attention patterns on texts it wrote itself. Moving behaviour from one model to another is listed only as future work.
- **Released:** logs (https://github.com/RikiyaT/lm_understand-logs) and the edited model (https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming). The harness and benchmark are "currently being built".

### 1.2 `weightspace` package (leofmarciano/weightspace, v0.3.0, Apache-2.0) [partial: README and docs read, Python source not read]

https://github.com/leofmarciano/weightspace

- **Harness:** the editor LLM gets tools: `list_tensors`, `describe_tensor` (norms, quantiles, SVD), `read_tensor`, `write_tensor`, a persistent Python sandbox, user-defined budgeted `probe`s, and `submit`.
- **Edit handling:** edits are tracked against a snapshot. The package supports checkpoint/restore and sparse `.npz` patch export.
- **Dependencies and providers:** the only core dependency is numpy. It supports OpenAI-compatible and Anthropic API providers.
- **Missing:** there is no teacher or two-model feature.
- **Safety:** the sandbox is "not a security boundary". The no-training rule is enforced by the prompt only.
- **Maturity:** 8 stars, last commit 2026-11-03, many commits by a coding bot. Young and small.
- **exp8 replication (first 250 problems, thinking on):**

  | Edit | MATH-500 | GSM8K |
  |---|---|---|
  | Base | 8.4 | 12.4 |
  | Paper's checkpoint | 52.4 | 61.6 |
  | Claude Opus 5.5 (4 MLP neurons, 4,096 weights) | 40.0 | 53.2 |

- **Important negative result:** with thinking off, the base model scores 46.4 on MATH-500, and every edit scores at or below it (paper's edit 42.0). The author concludes that the edits "mostly cut thinking loops rather than add math skill".
- **Overfitting signal:** practice-set gains overstated test gains. On held-out practice problems the score went 8.6 → 50.8, but on a fresh practice set it was only 30.5.

#### 1.2.1 Source code review (shallow clone of `main`, 2026-11-05) [read]

About 2,500 lines in `src/weightspace`. Code was read, not run.

**Agent loop (`agent.py`)**
- A plain tool-calling loop. The editor calls tools until it calls `submit`.
- Limits: `max_steps`, forward, token, cost and time budgets.
- The whole message history is resent every turn. There is no context compaction or summarisation, so long runs grow without bound and only `max_tool_chars` caps each tool output.

**Weights (`space.py`)**
- Weights are held as numpy arrays (float32 mirrors for bf16 and GPU tensors).
- Edits are tracked by a snapshot-on-first-write. Supports checkpoint, restore, revert, sparse patch and diff.
- Note: Qwen3.5-0.8B as float32 is about 3 GB of RAM; a 4B model would be about 16 GB.

**Rules (`prompts.py`)**
- The system prompt forbids "least squares on activations, optimizers, search over random perturbations" and running the network inside the sandbox.
- Edits must be "derived from understanding". This excludes closed-form methods such as Steer2Edit by design.
- The rules are enforced only by the prompt. The one code guard is `torch.no_grad()`.

**Interpretability helpers**
- None are built in. There is no logit lens, no steering test, no direction finding and no activation statistics.
- The editor writes all analysis code itself in the sandbox, from scratch in every run.

**`experiments/exp8/run_edit.py`**
- Exposes two probes:
  - `generate` (vLLM, paired original/edited runs with standard error).
  - `teacher_forced` (log-probs, top-k, hidden states and MLP `down_proj` inputs saved to `.npy`).
- The long task prompt asks the editor to diagnose first, localise causally with a dose-response, and keep only edits whose paired gain beats the standard error.
- Scope guards refuse edits to the final norm and the embeddings, and whole-tensor rescales.
- Each probe call costs 1 regardless of size.
- Built for Linux plus an H100 (vLLM).

**`teacher_forced` and the teacher idea**
- The probe could already read a teacher's solution through the student, but nothing in the harness provides a teacher.
- The reference solutions in MATH train are the only "teacher text".

**Outputs and tests**
- Output is `transcript.jsonl`, `result.json` and `patch.npz`. There is no human-readable report, no held-out evaluation inside the run, and no regression ("guard") suite.
- Tests: about 50 test functions using a scripted mock LLM.

### 1.3 Takeaway for this project

Reasoning-driven weight editing has so far been shown to **remove a failure mode** (looping, an obstacle). It has not been shown to **add capability**. Any teacher mode has to be designed around this fact.

## 2. Does the student already have the ability? Elicit vs add

- **Yue et al., "Does RL Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?"** (NeurIPS 2025 oral) [abstract] https://arxiv.org/abs/2504.13837
  - RL-trained models beat their base at pass@1, but "the base models achieve a higher pass@k score when k is large".
  - RL abilities "originate from and are bounded by the base model".
  - "Distillation can introduce new reasoning patterns from the teacher and genuinely expand the model's reasoning capabilities."
- **Mukherjee et al., "Reinforcement Learning Finetunes Small Subnetworks in LLMs"** (NeurIPS 2025) [abstract] https://arxiv.org/abs/2505.11711
  - RL changes roughly 5–30 % of parameters.
  - The updates are sparse but nearly full-rank.
- **Implication:** the student's pass@k and teacher-forced likelihood can tell **elicitable** failures (the ability is there but suppressed, which a sparse edit may fix) apart from **missing** abilities (only training or distillation can add them).

## 3. Using the teacher without mapping weights

### 3.1 Distillation baselines

- **Small Model Learnability Gap** (Li et al., Findings of ACL 2025) [abstract] https://arxiv.org/abs/2502.12143
  - Models of 3B parameters or fewer do not reliably benefit from long-CoT distillation or from much larger teachers.
  - "Mix Distillation" (mixing long and short chains, or large and small teachers) helps.
- **On-policy distillation** (Thinking Machines blog; Qwen3 report). Secondary sources only; the primary post was not retrieved.
  - The student samples its own outputs, and the teacher scores each token (reverse KL).
  - Reported to reach RL-level results at about 9–30× less compute. This needs checking against the primary source.
- **Implication:** the honest baseline for "teach" is a small LoRA run (SFT on teacher answers, and ideally on-policy distillation). On 12 GB this is feasible for a student of about 1B.

### 3.2 Teacher as a token-level judge

- **"Critical Tokens Matter"** (Lin et al., arXiv 2411.19943) [abstract] https://arxiv.org/abs/2411.19943
  - Contrasts token likelihoods of two models to find the few tokens that lead to wrong answers.
- **CEPO** (arXiv 2605.19436) [abstract] https://arxiv.org/abs/2605.19436
  - Conditions a model on the correct answer and uses it as a per-token teacher.
  - Notes a "fluency confound" and fixes it with a contrast against a wrong-answer teacher.
- **Implication:** teacher-forcing the student on the teacher's correct solution shows **where** the student's probabilities break down. It needs only the teacher's **text**, so it works across any families and tokenizers, including closed API teachers.

### 3.3 Decoding-time transfer (alternatives and baselines)

- **Proxy-tuning** (Liu et al., COLM 2024) [abstract] https://arxiv.org/abs/2401.08565
  - Adds `expert − anti-expert` logits from small tuned and untuned models to a large model.
- **Contrastive decoding** (Li et al.) [abstract] https://arxiv.org/abs/2210.15097
  - Expert logits minus amateur logits.
- **Implication:** these do not change weights, but they are cheap baselines and could inspire the edit targets.

## 4. Moving directions between models (when teacher internals are used)

- **Oozeer et al., "Activation Space Interventions Can Be Transferred Between LLMs"** (arXiv 2503.04429, v4 2025-09) [partial] https://arxiv.org/abs/2503.04429
  - Method: an autoencoder or affine map between residual streams.
  - Transferred steering (backdoor removal, refusal) is "comparable to native" in most cases.
  - Llama 3B → 8B: 54 % mapped vs 56 % native.
  - Works within a family and with similar vocabularies. It "struggles when the vocabulary spaces are distinct".
  - Every reported pair maps smaller → larger.
- **Agarwal, "Cross-Architecture Steering Transfer: A Systematic Empirical Study"** (arXiv 2608.05164, 2026-05) [partial] https://arxiv.org/abs/2608.05164
  - Uses SAE feature matching plus MLP bridges across 5 models (0.7B–7B).
  - Transferred steering matches native win rates but has a smaller effect size.
  - Possible quality drop around ≤1.7B, but only one model was tested per size tier.
  - The paper has internal number inconsistencies. CC BY-NC-SA.
- **Atlas-Alignment** (arXiv 2510.27413) [abstract] https://arxiv.org/abs/2510.27413
  - Procrustes translation keeps much of the steering effect.
- **Model stitching** (arXiv 2506.06609) [abstract] https://arxiv.org/abs/2506.06609
  - Transfers SAEs, probes and steering vectors between sizes of the same family.
- **Crosscoders for model diffing** (Anthropic 2025; Dedicated Feature Crosscoders, arXiv 2602.11729; MoE vs dense, arXiv 2603.05805) [abstract]
  - https://transformer-circuits.pub/2025/crosscoder-diffing
  - Standard crosscoders over-assign features to the "shared" set.
  - Cross-architecture variants exist.
- **Implication:** using the teacher's internals is possible for same-family pairs but is noisy for small students and different tokenizers. It is useful as an **optional second signal**, not as the core path.

## 5. Turning a direction into a weight edit (no gradients)

- **Directional ablation / weight orthogonalization ("abliteration")**
  - `W' = W − r rᵀ W` on matrices that write to the residual stream. It is equivalent to ablating the direction at runtime.
  - Arditi et al. 2024, "Refusal in LLMs is mediated by a single direction"; Affine Concept Editing, arXiv 2411.09003 [abstract].
  - This is essentially what the paper's Qwen edit did.
- **Steer2Edit** (Sun, Yan, Wang, Weng, UCSD; arXiv 2602.09870 v3 2026-11-04) [partial] https://arxiv.org/abs/2602.09870
  - Converts a diff-in-means steering vector into rank-1 edits `ΔW_i = λ_i v̂_i k̂_iᵀ` on individual attention-head `o_proj`s and MLP-neuron `down_proj` columns.
  - Closed form with Elastic-Net sparsity. Components are scored by `cos(v_i, W_i μ_i)`.
  - Reported "+12.2 % reasoning length reduction" over the best steering baseline at matched performance.
  - Example: Qwen3-4B-Thinking 5,319 → 3,387 tokens, with accuracy 87.8 → 77.3 (so length came down at an accuracy cost).
  - Code: https://github.com/Trustworthy-ML-Lab/Steer2Edit (license not checked).
- **MEMIT / ROME / AlphaEdit:** closed-form least-squares key→value edits. Designed for facts; behaviour use needs new targets. STEERedit (ACL 2026, arXiv 2604.12359) [abstract] compiles steering into weights with null-space constraints, but it is framed as a backdoor attack.
- **Param∆** (Cao et al., ICLR 2025) [abstract] https://arxiv.org/abs/2504.21023
  - Adds the `post − base` weight delta onto a new base of the same architecture.
  - Reports about 95 % of the official instruct model's performance at 70B.
  - The delta norm is concentrated in FFN layers.
  - Same-architecture only. Relevant to pairing case "a" (base vs fine-tuned).
- **Weight selection** (Xu et al., ICLR 2024) [abstract] https://arxiv.org/abs/2311.18823
  - Initialises a small model from a subset of a larger same-family model's weights.
  - An initialisation for training, not an edit to a trained model.

## 6. What is missing (gap this project can fill)

No source found combines these steps:

1. Comparing a teacher and a student on the same prompts.
2. **Triaging** each failure as elicitable or missing.
3. Locating the student's failure at token and layer level using the teacher's text.
4. Deriving a direction in the **student's own** activation space.
5. Turning it into a small, auditable weight edit, chosen and explained by an editor LLM.
6. Reporting the result honestly against prompt, steering and LoRA-distillation baselines.

The parts exist separately (sections 2–5). The combination and the honest reporting are the contribution.

## 8. Quantization and edits

### 8.1 Why edits should not be written into 4-bit integers directly

This is reasoning, not a cited result. 4-bit block formats store each weight as one of 16 levels with a shared
block scale.
- Example: a block spanning ±0.08 has a step of about 0.01. An intended +0.002 change either rounds away or jumps to +0.01, five times too large.
- Large edits (for example scaling a neuron ×6) raise the block scale on requantization and lower the precision of the other weights in that block.
- Directional ablation (`W − d dᵀ W`) and Steer2Edit (`λ v kᵀ`) are both **rank-1**. They can be stored exactly as an fp16 LoRA-shaped patch next to an untouched quantized model. Runtime LoRA on GGUF in llama.cpp must still be verified for Qwen3.5.

### 8.2 Quantization fidelity figures found [abstract / secondary, older formats, 7–8B models]

- **LLaMA 3 8B, KL against FP16** (llama.cpp PR #6936; the table predates a tokenizer fix): Q8_0 0.0027, Q6_K 0.0217, Q5_K_M 0.0570, Q4_K_M 0.1755. https://github.com/ggerganov/llama.cpp/pull/6936
- **Mistral-7B, median KL** (Artefact2 gist, imatrix quants): Q6_K 0.0032, Q5_K_M 0.0043, Q4_K_M 0.0075. https://gist.github.com/Artefact2/b5f810600771265fc1e39442288e8ec9
- **Small models:** the Phi-2 KL and top-1 measurements are in llama.cpp PR #4739: https://github.com/ggerganov/llama.cpp/pull/4739
- **Summary:** the sources agree that the loss rises sharply below Q6_K and that smaller models lose more. No table for models under 3B was found. A planned quantization experiment (E1) would measure it directly; it is not part of the current plan.

### 8.3 Test models (decision D9)

**Qwen3.5-0.8B** [partial; official card at https://huggingface.co/Qwen/Qwen3.5-0.8B]
- 24 layers in the layout 6 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN)).
- The `weightspace` exp8 task text gives these details: width 1,024; MLP 3,584; 248,320-token vocabulary; tied embeddings.

**Qwen3.5-2B** [secondary]
- Community GGUF cards describe the same 3:1 DeltaNet/attention pattern.
- The official card has not been checked yet. Example community card: https://huggingface.co/leok7v/Qwen3.5-2B

**GGUF support** [secondary]
- A community card says the hybrid Gated DeltaNet needs a very recent llama.cpp: https://huggingface.co/AaryanK/Qwen3.5-0.8B-GGUF
- A secondary blog claims 0.8B is more prone to thinking loops than the larger sizes. This is unverified. https://tinyweights.dev/posts/qwen3-5-tiny-multimodal-thinking-model/

## 10. Model, engine and terms research (2026-11-05)

### 10.1 Qwen3.5 official repos [read: HF API, config.json; 0.8B card read in the relevant sections]

- `Qwen/Qwen3.5-0.8B` revision `2fc06364715b967f1860aea9cf38778875588b17`, and `Qwen/Qwen3.5-2B` revision
  `15852e8c16360a2fea060d615a32b45270f8a8fc`. Both were last modified 2026-03-02 and are Apache-2.0.
  Architecture: `Qwen3_5ForConditionalGeneration` (image-text-to-text), one safetensors file each.
- **Text config, shared by both:**
  - 24 layers, in the pattern 3 × `linear_attention` then 1 × `full_attention`, so 18 DeltaNet and 6 attention.
  - Full attention: 8 query heads, 2 KV heads, head dim 256, output gate.
  - DeltaNet: 16 key and 16 value heads of dim 128, conv kernel 4, SSM state in fp32.
  - Vocabulary 248,320; tied embeddings; one MTP layer.
- **Sizes:** 0.8B has hidden 1,024 and MLP 3,584. 2B has hidden 2,048 and MLP 6,144. The vision tower differs
  (depth 12 vs 24).
- **From the 0.8B card:**
  - "Qwen3.5-0.8B operates in non-thinking mode by default."
  - "In thinking mode, we have observed that when using the recommended sampling parameters, Qwen3.5-0.8B is more
    prone to entering thinking loops compared to other Qwen3.5 models." The card suggests tuning sampling and
    using streaming to detect and interrupt such generations.
  - Recommended sampling, thinking mode for text tasks: temperature 1.0, top-p 0.95, top-k 20, presence penalty
    1.5. Benchmarks used temperature 0.6 in thinking mode.
  - Recommended sampling, non-thinking mode for text tasks: temperature 1.0, top-p 1.0, top-k 20, presence penalty
    2.0.
  - `presence_penalty` 0–2 reduces endless repetition, "however, using a higher value may occasionally result in
    language mixing and a slight decrease in model performance."
  - Recommended output length: 32,768 tokens, or 81,920 for competition math and code.
  - At release, vLLM and SGLang had to be installed from the main branch. `vllm serve ... --language-model-only`
    skips the vision encoder.

### 10.2 `weightspace` exp8 protocol details [read: source at commit `a0391973`, 2026-11-03]

- **Thinking-on evaluation:** temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, 32,768 new tokens.
  The last `\boxed{}` after `</think>` is graded with `math-verify`, and the seed is derived per (item, sample).
- **Thinking-off baseline:** temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5, 8,192 tokens.
  - These are the card's VL non-thinking values, not the newer text values in §10.1.
  - With this baseline the base model scores **46.4 % MATH-500 and 56.6 % GSM8K**. The paper's edit scores 42.0
    and 57.2; Opus's edit scores 41.8 and 54.4.
  - The author: "This is the baseline any edit has to beat."
- **Generation:** vLLM in a fresh process per call, `max_num_seqs=256`, prefix caching, images and video disabled.
  Tested on an H100 80GB.
- **Loop detector `loop_end`:** the text ends with a word block repeated verbatim at least 3 times and over at
  least 40 words. It is applied only to answers cut at the limit.

### 10.3 Measured local environment [measured 2026-11-05]

- GPU: NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12,227 MiB, max memory clock 14,001 MHz.
- WSL2 (updated to 3.0.3 on 2026-11-06); `nvidia-smi` works inside WSL and `ww doctor` reports WSL OK.

### 10.4 GPU bandwidth [secondary: spec databases]

- RTX 5070 Ti Laptop: 12 GB GDDR7, 192-bit, 28 Gbps, **672 GB/s**. One review lists 608.6 GB/s at a lower memory
  clock. https://hmc-tech.com/gpus/nvidia-geforce-rtx-5070-ti-laptop-80w ,
  https://chipversus.com/hardware/gpu/geforce-rtx-5070-ti-laptop-gpu

### 10.5 vLLM on Qwen3.5, Blackwell and WSL2

- **vLLM blog "vLLM Reaches 25K Total TPS/GPU on Qwen3.5" (2026-08-06)** [partial]
  https://vllm.ai/blog/2026-08-06-qwen35-25k-tps
  - `--language-model-only` "not only disables multimodal inputs but also unlocks the fused QK-norm + RoPE + gate
    path in the attention layers".
  - A Blackwell FlashInfer kernel speeds up GDN prefill.
  - `--mamba-ssm-cache-dtype bfloat16` increases cache capacity.
  - All measurements are on GB200. Nothing is said about consumer GPUs.
- **vLLM issue #37242** (RTX 5090, sm_120, WSL2) [read] https://github.com/vllm-project/vllm/issues/37242
  - CUDA graphs work under WSL2 **2.7.0**. Without them (`--enforce-eager`), the reported model was about 8× slower.
  - WSL2 reached about 70 % of bare-metal Linux in that setup.
  - FP8 is emulated under WSL2.
  - This was a single community report on another model and GPU.
- **In-place weight reload** [abstract: docs search snippets]
  https://docs.vllm.ai/en/latest/examples/rl/skip_loading_weights_in_engine_init/
  - The example uses `collective_rpc("reload_weights")` after `update_config`, so weights can be swapped without
    rebuilding the engine.
  - Behaviour differs between versions. Verify it on the pinned version.

### 10.6 transformers fast path for Qwen3.5 [secondary: search summary of a SkyRL PR]

- The Gated DeltaNet fast path needs `flash-linear-attention` (Triton kernels) and `causal-conv1d` (a CUDA build).
  Without them the code falls back to a pure-PyTorch path, reported as about 10× slower.
- `is_fast_path_available` in `transformers.models.qwen3_5.modeling_qwen3_5` reports whether the fast path is on.
- No Windows-native build was confirmed, so WSL2 is the practical route.

### 10.7 llama.cpp LoRA for `qwen35` [search only: not confirmed]

- Third-party runtimes add LoRA and control vectors for Qwen3.5 (for example on `attn_output`, `ssm_out` and
  `ffn_down`). No official llama.cpp documentation confirming `qwen35` LoRA adapters was found.
- Not tested yet. The fallback is a requantized tensor (D7).

### 10.9 Terms of use for model outputs (why the default teacher is an open-weight model) [read 2026-11-05]

This is not legal advice. It records why the tool's default teacher is an open-weight model (D21).

- The teacher's answers are used as the signal for editing another model, and in some designs they could become
  training data. That is "using outputs to develop or train an AI model".
- Some commercial model providers prohibit exactly that without prior authorization. For example, Anthropic's
  Usage Policy (https://www.anthropic.com/legal/aup) lists as prohibited: "Use outputs to train an AI model
  (e.g., 'model scraping' or 'model distillation') without prior authorization from Anthropic", and its Help
  Center article "Can I use my Outputs to train an AI model?" (2026-03-16) gives "Using Outputs as training
  targets for models" as a prohibited example.
- Open-weight models under Apache-2.0 do not restrict the use of their outputs. `Qwen/Qwen3.5-4B`, `-9B`, `-27B`,
  `-35B-A3B` and `-397B-A17B` are all Apache-2.0 [read: HF API]. Third-party API hosts have their own terms, which
  must be checked per host.
- **Design response (D21):** the default teacher is an open-weight model whose licence allows using its outputs,
  or dataset reference solutions. A teacher from a provider with such restrictions is available only after the
  user records that they hold the required authorization; every teacher carries a licence flag, and the tool
  refuses unknown or negative ones. Using an LLM coding agent as the *editor* (reasoning about weights and
  writing code, like an engineer) is ordinary use of a coding tool and is a separate role.

## 11. Milestones M2–M3 (2026-11-05/06) [measured: Phase A runs, all pass `ww verify`]

Every number here comes from a finalized run in the data directory (`results.json`), pre-registered in
`prereg/M2.yaml`. Run ids and fingerprints (SHA-256 of `checksums.sha256`) are given so the record can be checked.

### 11.1 Engines and environment
- WSL 3.0.3 (updated 2026-11-06), Ubuntu 24.04, driver 621.01. vLLM 0.33.0 captures CUDA graphs (piecewise and
  full) on the RTX 5070 Ti Laptop (sm_120) under WSL2. First start about 3 min (torch.compile, FlashInfer JIT,
  graph capture); later starts about 43 s.
- vLLM 0.33.0 pins torch 2.14.0 (CUDA 13.0 wheels) and needs transformers < 5.21, so the lock has transformers
  5.20.2.
- transformers 5.16+ no longer has `is_fast_path_available` for Qwen3.5. Each Gated DeltaNet / conv kernel is bound
  separately: Hub kernels (only with the `kernels` package), else the local `fla` / `causal_conv1d`, else PyTorch.
  Our setup: delta rule from `fla` 0.6.0, conv1d from the PyTorch fallback, no Hub kernels.
- vLLM uses a FlashInfer GDN prefill kernel and FlashAttention 2 for the 6 attention layers. The checkpoint
  stores the DeltaNet `norm.weight` tensors in fp32; both engines run them in bf16.
- WSL2 has no pinned host memory for vLLM (it falls back to device memory).

### 11.2 Parity (run `20261105T220818Z-m2-parity-074dcc`, fingerprint `0c54f399…`)
16 MATH-train reference solutions, 4,180 scored tokens, teacher-forced in vLLM and in torch: mean |Δ logprob|
0.0167 nats, p99 0.141, max 0.381, mean signed Δ −0.0008, top-1 agreement 0.9888, approximate top-20 KL 0.0005.
**PASS** against the pre-registered thresholds. An earlier attempt (`…220653Z-m2-parity-1e2e5e`) failed on a code
bug before measuring anything; it is kept in the record, marked failed.

### 11.3 Loop-symptom pilot (run `20261105T221000Z-m2-pilot-loops-eae40d`, fingerprint `99777bdf…`)
30 MATH-train items, thinking on, exp8 sampling, 32,768-token cap, BF16:
- cut at the cap: 0.867 (SE 0.063); every cut answer ended in a verbatim loop (`loop_end` 0.867);
- accuracy 0.133 (SE 0.063): the 4 answers that finished were all correct, the 26 cut ones had no answer;
- mean 28,865 tokens per answer. **Symptom reproduced** (pre-registered rule: cut share ≥ 0.5). This matches the
  published picture (paper: 93 % cut; weightspace: 85 of 96), on different items.

### 11.4 Early-stop calibration, interim (same run, detector in shadow mode)
The detector fired on 26 answers: 26 true stops, 0 false stops (of only 4 finished answers), 0 missed loops. It
fired at a median of 6,081 tokens (min 2,849, max 16,785). Abort mode would have saved 666,646 tokens, 77 % of
what was generated. The pre-registered decision needs at least 100 finished answers before abort mode may be
the default, so it stays off; the E1 BF16 shadow runs add data.

### 11.5 Throughput (run `20261105T222428Z-m2-bench-ce832c`, fingerprint `f253e810…`), Qwen3.5-0.8B BF16
| Concurrency × new tokens | Generated tokens/s |
|---|---|
| 1 × 1,024 | 108 |
| 16 × 1,024 | 1,279 |
| 64 × 1,024 | 3,829 |
| 32 × 8,192 | 2,887 |
| pilot: 20 concurrent, up to 32,768 (real answers) | 1,111 |

Torch prefill (teacher-forced, one sequence): 14,091 tokens/s at 512 tokens, 17,981 tokens/s at 4,096.
The earlier plan's estimate was 800–1,700 tokens/s for long-output batches; measured short and mid-length batches are
faster (2,900–3,800), and 32k-token thinking answers run at about 1,100 tokens/s because the KV cache limits
concurrency to about 20 sequences (12 KB per token, 7.9 GiB free).

### 11.6 A2 planted-defect test, version 1: FAILED (run `20261105T225840Z-m3-a2-planted-10a4e6`, fingerprint `4d2fdc41…`)
Pre-registered in `prereg/M3-A2.yaml` (v1). Rank-1 defects `W += α d kᵀ` in the MLP down projection of layers 4,
12 and 20; diagnosis by direct logit attribution (DLA) at critical positions; repair by directional ablation.
7 of 12 conditions were measurable (harm > 5 SE); **2 passed** (rule: all measurable must pass), so A2 v1 failed.

| Planted layer | Result |
|---|---|
| 20 (late), r = 1.0 token and random | planted MLP ranked 1st, direction cosine 0.996, recovery 1.00 and 0.99: pass |
| 4 and 12 (early/mid), r = 1.0, and 12 random r = 0.25 | planted MLP ranked 4th to 20th; the top component was L23.mixer or L21.mlp; recovery ≤ 0.04: fail |

- Cause: DLA measures only a component's *direct* path to the logits. A defect in an early or middle layer does its
  harm through later layers, which DLA does not see. The negative control (clean model) has the late components
  L23.mixer (0.65) and L20.mixer (0.51) at the top, the same ones that won the failing conditions.
- Secondary generation check (L12 token r = 1.0, GSM8K train, n = 128, thinking off): clean 0.617, defect 0.000,
  "repaired" 0.008; the repair targeted the wrong component, so it failed too.
- Side observation: the weak token defect at layer 4 lowered the evaluation NLL slightly (−0.023, SE 0.005).
- Next: add a causal (total-effect) attribution, develop it only on the v1 conditions, and test it under a new
  pre-registration (A2 v2) on layers and seeds that were never used.

### 11.7 A2 planted-defect test, version 2: PASSED (run `20261105T231326Z-m3-a2v2-planted-316fa4`, fingerprint `dd3d4810…`)
Pre-registered in `prereg/M3-A2v2.yaml` (changes from v1 and their reasons are in the file). Diagnosis by total-effect
attribution (attribution patching: `o · ∂ℓ/∂o` at critical positions, gradients through all later layers),
developed only on the v1 conditions and tested here on **unseen** layers 2, 9 and 16, new seeds and a new token.

| Strength | Result |
|---|---|
| r = 1.0 (the rule, 6 conditions) | all measurable (harm 0.40–3.91 nats/token); planted MLP ranked 1st in all 6; direction cosine 0.915 (layer 2), 0.995–0.997 (layers 9, 16); recovery 0.987–1.034: **pass** |
| r = 0.5 (detection curve, reported) | 3 of 6 measurable (harm 0.05–0.09); found once (L16 random: rank 1, cosine 0.979, recovery 0.881); the other two ranked 2nd and 4th behind L22.mixer |

- Secondary generation check (L9 token r = 1.0, GSM8K train, n = 128, thinking off, vLLM on exported
  checkpoints): clean 0.594, defect 0.000, repaired 0.531; repaired − clean −0.062 (SE 0.041): **pass**.
- Detection limit: defects whose harm is below about 0.1 nats/token compete with the attribution background of the
  model's own errors (clean top scores 0.18–0.34) and are not reliably singled out.
- Weak early-layer defects lowered the evaluation NLL again (L2 r = 0.5: −0.017 and −0.034).
- vLLM non-determinism: the same 128 items, seeds and clean checkpoint scored 0.617 in the v1 run and 0.594 here
  (3 answers). Batching differs between runs; headline numbers need repeated seeds.
- Every condition restored the model to the clean version bit-exactly, and every patch stack verified.
- **M3 is done** (A2 passed). The A2 v1 failure stays in the record.

## 12. Teacher candidates and sample size (2026-11-07) [read: web pages and HF API, as marked]

No runs. Prices change; re-check them before relying on them.

### 12.1 Local teacher candidates (D29)
| Model | Licence | Math numbers on the card | Notes |
|---|---|---|---|
| `Qwen/Qwen3.5-4B` | Apache-2.0 [read: HF card] | HMMT Feb 25 74.0, HMMT Nov 25 76.8, PolyMATH 51.1 | Same family as the student. Thinking on by default. Card: 32,768 output tokens for most queries, 81,920 for competition math. |
| `google/gemma-4-E4B-it` | Apache-2.0 [read: HF API `license:apache-2.0`, card "License: Apache 2.0"; the linked page https://ai.google.dev/gemma/docs/gemma_4_license is the plain Apache 2.0 text with no Gemma-specific terms] | AIME 2026 no tools 42.5 % (thinking setting not stated) | 4.5B effective, 8B with embeddings (BF16 about 16 GB). Not gated. Thinking off by default in the chat template (`enable_thinking`). |
| `Qwen/Qwen3.5-9B` (for reference) | Apache-2.0 [read: HF card tag] | HMMT Feb 25 83.2, HMMT Nov 25 82.9, PolyMATH 57.3 | BF16 about 18 GB: needs quantization on the 12 GB GPU. |

The Qwen and Gemma cards share no math benchmark, so these numbers cannot rank the two teachers. E3 measures it.
Unknown: whether the pinned vLLM 0.33.0 serves Gemma 4 (check in M5b).

### 12.2 API teacher candidates for later (D34) [read 2026-11-07]
| Model | Licence and terms | Price per 1M tokens (input / output) |
|---|---|---|
| DeepSeek V4.1 Flash (API name `deepseek-flash`, served by `DeepSeek-V4.1-Flash-1017`) | Weights MIT ([HF](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), LICENSE is plain MIT, no output clause). API terms §4.2: users may use outputs for "training other models (such as model distillation)" ([terms](https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html), effective 2026-04-29). Governing law: PRC. | Official ([pricing](https://api-docs.deepseek.com/quick_start/pricing/)): off-peak $0.15 / $0.60, peak $0.30 / $1.20 (peak: 01–04 and 06–10 UTC, Mon–Fri). Cache hit $0.003 off-peak. Concurrency limit 2,500 per account. Whether thinking tokens bill as output is not stated. |
| Qwen3.5-35B-A3B (35B total, 3B active) | Apache-2.0 ([HF](https://huggingface.co/Qwen/Qwen3.5-35B-A3B), no output clause). Host terms must be checked per host. | [OpenRouter](https://openrouter.ai/qwen/qwen3.5-35b-a3b): cheapest host Darkbloom $0.065 / $0.75 (terms not read); Alibaba Cloud $0.1625 / $1.30; DeepInfra $0.14 / $1. Card: HMMT Feb 25 89.0, Nov 25 89.2. |
| Qwen3.5-9B | Apache-2.0 | [OpenRouter](https://openrouter.ai/compare/qwen/qwen3.5-35b-a3b/qwen/qwen3.5-9b): $0.08 / $0.13 |

- DeepSeek card math numbers: MathArena Apex 65.6 (instruct, max effort); base model GSM8K 93.0 (8-shot), MATH
  61.1 (4-shot). Not comparable with the Qwen rows.
- A third-party site ([ConductAtlas](https://conductatlas.com/platform/deepseek/deepseek-model-license/anti-distillation-clause/))
  reports an anti-distillation clause in a "DeepSeek model license". The V4.1 Flash repository is plain MIT, so
  this does not apply to it as published on 2026-11-07.
- Kimi: licence not checked yet.
- **Cost estimate (not measured):** about 130 teacher calls per standard round, about 8k output tokens each
  (assumption; 4k–15k plausible), plus 30 % retries. Phase A teacher work (A6 and the teacher pilot) is about
  10M output tokens: roughly $6–14 with either API model. A standard user campaign (6 rounds) is about $4–5.

### 12.3 Sample size for a paired before/after test (estimate)
The difference that a paired test can detect with 80 % power at two-sided α = 0.05 is about
`2.8 × sqrt(p_d / n)`, where `p_d` is the share of items whose result differs between the two runs. With
`p_d ≈ 0.25` (an assumption; the E2-mini A/A run measures it):

| Sealed-test items, 1 sample each | Detectable gain (about) |
|---|---|
| 50 | 20 points |
| 100 | 14 points |
| 300 | 8 points |
| 500 | 6 points |
| 1,319 | 4 points |

Averaging 4 samples per item lowers the sampling part of `p_d`, so with 4 samples the 1,319-item test should
detect roughly 3–4 points. Loop removal (paper: 7.9 → 48.1 %) is large enough for 50 items. Quality gains beyond
loops are expected to be a few points, which is why D31 used the full 1,319-item split.

## 13. Milestone M4 (2026-11-07) [measured: Phase A run, passes `ww verify`]

### 13.1 A/A noise run (run `20261106T230017Z-m4-aa-noise-6d9b8d`, fingerprint `ac883898…`)
Pre-registered in `prereg/M4-AA.yaml`. Qwen3.5-0.8B BF16, thinking off, exp8 thinking-off sampling, 8,192-token cap,
vLLM 0.33.0. The base model answered a 500-item GSM8K-train calibration slice (held out of the E2-mini dev pool)
with seed indices 0–3 (A), 4–7 (B) and 0–3 again in a fresh engine process (replay), and the 200-item MATH-train
guard set with indices 0–1 (A) and 4–5 (B): 6,800 answers in 47.6 minutes. (The prereg comment and the time
estimate said 7,600 answers; that was arithmetic from an earlier plan with 4 guard samples. The
manifest budget, computed by the code, says 6,800.)

**Calibration slice (GSM8K train):**

| | A | B |
|---|---|---|
| accuracy (SE over items) | 57.5 % (1.7) | 60.1 % (1.7) |
| accuracy of finished answers | 59.6 % | 62.7 % |
| cut at 8,192 tokens | 3.5 % | 4.3 % |
| mean / median tokens | 1,086 / 424 | 1,129 / 440 |

- **Flip rate `p_d` = 0.274** (2,000 answer pairs matched by item and slot; 299 wrong→right, 248 right→wrong).
  The §12.3 assumption was 0.25.
- **Per-item sd of the 4-sample difference: 0.254**; mean within-item variance E[p(1−p)] = 0.133 (SE 0.005). The
  A/A model predicts sqrt(2 · 0.133 / 4) = 0.258, so the measured noise matches the model.
- **Minimum detectable gain** (80 % power, α = 0.05, 4 samples, measured sd): **2.0 points on the 1,319-item
  sealed test**, 4.1 on 300 items (E3 stage 1), 3.2 on 500. These come from train items; the test split is assumed
  similar. This replaces the 3–4 point estimate of §12.3.
- **A/A difference B − A = +2.55 points, SE 1.14, 95 % CI [0.3, 4.8]: the CI excludes zero** (z = 2.24). The
  pre-registered harness check therefore flags it for investigation (expected by chance 5 % of the time). The
  gain breakdown puts it all on finished answers (+2.7, SE 1.1), none on cut answers (−0.15).
  Exploratory check (not pre-registered): accuracy per seed index is 55.8, 59.2, 57.6, 57.4 (A) and 61.2, 59.6,
  60.4, 59.0 (B). Each index against the mean of the other seven: |z| ≤ 1.9, sum of z² ≈ 9 on 7 degrees of freedom,
  so the indices do not differ more than chance. Of the 35 ways to split 8 indices into two groups of 4, A/B is
  the most extreme (the lowest index 0 and the highest index 4 fall on opposite sides). Since the measured sd
  matches the model, the SE is right. **Reading: a 1-in-40 chance event, not a seed or harness defect.**
  Lesson for E2-mini: a single pair of 500 × 4 runs can differ by 2.5 points with no change at all.
- **Replay with the same seeds in a fresh engine process: 100 % identical texts** (2,000 of 2,000). On this
  machine and engine, one seed reproduces one answer exactly. A comparison with common seeds therefore gives
  exactly zero for an unchanged model; for a real edit, answers diverge only after the first changed token.
- **Base accuracy vs weightspace:** 58.8 % (A and B pooled, 8 samples, SE 1.6) vs 56.6 % (SE 3.1, assumption
  n = 250 × 1); z = 0.62: consistent (pre-registered rule |z| ≤ 2). Items differ (train here, test there).
- Answer format (A, report rounded to 0.1 %): empty answers, finished answers without `\boxed{}` and answers under
  50 characters each 0.0 %; several boxes 4.4 %, disagreeing boxes 0.8 %, something other than one number 0.3 %.

**Guard set (200 MATH train items, 2 samples per run):** accuracy 41.3 % (A), 42.5 % (B); pooled 41.9 % (SE 2.7);
cut 32 % and 33 %; mean about 4,000 tokens per answer. A/A difference +1.25 points (SE 2.5), CI includes zero.
`p_d` 0.258, E[p(1−p)] 0.129. Minimum detectable change on the guard set with 2 samples: 7.0 points.

**Cut answers with thinking off are not verbatim loops.** The streaming detector fired on 43 of the 6,800 answers
(40 true stops, 1 false stop on a finished MATH answer, 2 other), so it caught only about 40 of the 490 cut answers. A development smoke run (not
evidence) showed that cut answers are long chains of re-checking ("wait, let me re-check…") with changing text.
So for this task, the **cut share** measures the obstacle; `loop_end` does not. Abort mode would have saved only
1.2 % of the generated tokens here.

**Early-stop rule (`prereg/M2.yaml`), pooled M2 pilot + M4:** 6,830 answers, 6,314 finished, 1 false stop
(0.015 % of answers, 0.016 % of finished): the pre-registered limit (≤ 1 % and ≤ 5 %, with ≥ 100 finished answers)
is met. Abort mode is not switched on by this; that choice is made where it matters (thinking on, M5c).

## 14. Milestone M5 (2026-11-07) [measured: development runs, NOT evidence]

All runs below are `phase="dev"` (smoke or measurement); each passes `ww verify`. They tested the pipeline and set
the numbers of the E2-mini pre-registration; none is part of a Phase A result. Dev runs started under the draft
prereg, with uncommitted code (manifests record `dirty=true`).

### 14.1 Smoke of the whole M5 pipeline (run book step 1)
| run | what | result |
|---|---|---|
| `20261107T003744Z-e2-mini-blind-smoke-e191fc` (`151f6117…`) | blind smoke, killed by an interruption, resumed | resumed at the interrupted validation job; no gain, plateau, closed |
| `20261107T010415Z-e2-mini-closedform-smoke-57acce` (`bda78a7f…`) | closed-form smoke | 3 screened: `L00.mixer` ablation rejected (KL 4.27), `L22.mlp` KL 0.016, `L03.mlp` KL 0.006; no gain |
| `20261107T011620Z-e2-mini-editor-smoke-8f1d10` (`241914d5…`) | every editor command, `--force-commit` | commit and guard ran on the GPU; closed with a stand-in transcript |
| `20261107T013523Z-e2-mini-blind-smoke-de9fcf` (`c1c690cf…`) | blind smoke under the current draft | no gain |
| `20261107T014458Z-e2mini-final-smoke-d4125d` (`8058fcaa…`) | `ww exp e2mini-final-smoke` (16 calibration items × 2) | all three arms evaluated, decision rule applied (`NO_SIGNIFICANT_GAIN`, as expected at this size) |

Defects found and fixed: (1) WSL stopped the distro ~8–15 s after the last `wsl.exe` client exited, killing
"detached" jobs (`.wslconfig`: `instanceIdleTimeout=-1`, `vmIdleTimeout=-1`); (2) `wsl.exe` kills the caller's
process group on exit and `setsid … &` lost that race in 1 of 5 test starts (`ww-detached.sh` now uses `setsid -f`
and waits for the job's own pid; 10 of 10 survived); (3) `validate` could not resume after a kill during the guard
(the stack was already one patch higher); it now uses the round's starting version and skips a commit that is
already on the stack (test `test_validate_resumes_after_a_kill_in_the_guard`); (4) the final-smoke report and
manifest named the sealed test split although smoke uses calibration items. A smoke detail, not a defect: `diagnose
contrast` refuses with fewer than 2 mixed items (8 items × 2 samples in smoke). RAM available stayed ≥ 13 GB, no swap.

### 14.2 KL of blind-style edits (runs `20261107T014941Z-…-0a38bb` `6fffd91c…`, `20261107T034713Z-…-8d5c4e` `9e8a853c…`)
Random rank-1 edits built like the blind arm's (unit random u, v; size `s × σ1` of the matrix), screened on the
prereg's 128 drift texts (36,565 tokens), KL from the base model in nats/token. 12 tensor kinds, 3 (small sizes) or
2 (large sizes) random layers each; median over layers:

| kind | 0.01 σ1 | 0.3 σ1 | 1 σ1 | 3 σ1 | 10 σ1 | 30 σ1 |
|---|---|---|---|---|---|---|
| `linear_attn.in_proj_a` | 0.0005 | 0.0005 | 0.0005 | 0.0016 | 0.0069 | 0.021 |
| `linear_attn.in_proj_b` | 0.0004 | 0.0005 | 0.0007 | 0.0033 | 0.013 | 0.019 |
| `linear_attn.in_proj_qkv` | 0.0004 | 0.0007 | 0.023 | 0.28 | 5.3 | 8.2 |
| `linear_attn.in_proj_z` | 0.0004 | 0.0007 | 0.0020 | 0.058 | 1.4 | 11.3 |
| `linear_attn.out_proj` | 0.0004 | 0.0006 | 0.0012 | 0.0054 | 0.25 | 3.0 |
| `mlp.down_proj` | 0.0003 | 0.0005 | 0.0009 | 0.0048 | 0.097 | 3.6 |
| `mlp.gate_proj` | 0.0004 | 0.0005 | 0.0022 | 0.029 | 0.28 | 3.3 |
| `mlp.up_proj` | 0.0003 | 0.0004 | 0.0007 | 0.0039 | 0.033 | 1.1 |
| `self_attn.k_proj` | 0.0003 | 0.0004 | 0.0016 | 0.011 | 0.10 | 0.22 |
| `self_attn.o_proj` | 0.0002 | 0.0003 | 0.0020 | 0.057 | 0.36 | 7.0 |
| `self_attn.q_proj` | 0.0004 | 0.0007 | 0.012 | 0.10 | 0.61 | 3.1 |
| `self_attn.v_proj` | 0.0002 | 0.0004 | 0.0025 | 0.018 | 2.4 | 7.0 |

- The same measurement with no edit gives KL exactly 0 (3 repeats): the screen is deterministic. The ~0.0003–0.0005
  floor of small edits is real: re-rounding to BF16 changes 24–82 % of the matrix's stored values by one step.
- **The prereg's blind range (0.01–0.3 σ1) gives edits that change nothing measurable**: every cell is at the BF16
  floor, 200–300 times under the 0.1 limit. A blind arm with that range would be a null arm, not a fair rival.
- Effect per σ1 differs by orders of magnitude between tensors (at 10 σ1: KL 0.007 for `in_proj_a`, 5.3 for
  `in_proj_qkv`, and up to 10 for layer 0's `in_proj_qkv`). No single σ1 range spans the useful KL range for all.
- NLL of the drift texts (reference solutions) stays within ±0.15 nats/token up to KL ≈ 0.6 (often slightly lower:
  −0.03 to −0.06 at KL 0.1–0.3, so a lower reference NLL is not evidence of better quality); at KL ≥ 1.1 it rises by
  +0.28 to +11. Broken models start around KL 1; the prereg limits (0.1 step, 0.2 total) also reject edits with KL
  0.1–1 whose drift NLL is unchanged.

### 14.3 Blind tensor choice (editable matrices of Qwen3.5-0.8B, scope defaults applied)
186 matrices. Uniform choice per tensor (the draft) picks the tiny `in_proj_a`/`in_proj_b` ([16, 1024]) 19.4 % of the
time although they hold 0.2 % of the editable weights. Weight shares: `in_proj_qkv` 22.8 %, each MLP matrix kind
17.7 %, `in_proj_z` and `linear_attn.out_proj` 7.6 % each, `q_proj` 5.1 %, `o_proj` 2.5 %, `k_proj`/`v_proj` 0.6 % each.

### 14.4 Real round time (run `20261107T024233Z-e2-mini-editor-smoke-70f42a`, `418fa9d0…`; prereg sizes, 1 round)
Full prereg settings, 4 synthetic candidates (random rank-1, KL ≈ 0.001), forced commit. vLLM ~3,200–3,750
generated tokens/s; engine start 36 s (base) or 52 s (exported candidate).

| step | answers | wall time |
|---|---|---|
| discovery | 256 | 2.3 min |
| `diagnose components` / `--source self` / `contrast` | — | 15 / 20 / 14 s |
| screening one candidate (128 drift texts + NLL proxy) | — | 32–35 s |
| validation stage 1 (base + 4 candidates × 128 items × 4) | 2,560 | 16 min |
| validation stage 2 (base + 2 candidates × 384 items × 4) | 4,608 | 24 min |
| guard, base model (once per campaign) / committed version | 400 / 400 | 8.8 / 9.4 min |

`validate` with a commit took 59 min. A round with 4 candidates is therefore about 45 min of GPU without a commit,
about 55 min with one (64 min for the first commit of a campaign), plus screening (up to 12 × 33 s) and the editor's
thinking time. A campaign of 3 rounds: about 2.3–3.2 GPU hours; one that stops after 2 rounds without a commit:
about 1.6 h. The final test (1,319 × 4 = 5,276 answers per evaluation) is about 28 min per evaluation, (2 + number of
campaigns with commits) evaluations. Estimate for 2 editor + 2 blind + 1 closed-form campaigns + final: **about
9–19 GPU hours** (estimate from these timings: 5 × 1.6–3.2 h + 0.9–3.3 h), $0, plus the editor sessions' thinking
time with the GPU idle. The guard is the slowest part per answer: MATH answers with
thinking off are cut at 8,192 tokens 35 % of the time.
Validation stage 2 paired SE on 512 × 4 was 0.9–0.94 points, so a commit needs a measured gain of about 1.8 points.

### 14.5 Pilot editor round and Qwen3.5-2B base measurement
**Pilot editor campaign** (`20261107T044107Z-e2-mini-editor-smoke-08bf5f`, `9ceddee8…`; dev, prereg sizes, one
round, a fresh editor-agent session with the brief; transcript stored). The editor read the answers, found that
long "Wait, …" re-checking marks most cut answers, and screened three strengths of one "pure" edit damping it (2,048
weights in one matrix, KL 0.00001–0.0001). Validation: stage 1 −0.59 to +0.39 points (SE ≈ 1.6), stage 2 +0.44
and −0.24 (SE 0.83–0.86): no gain. The editor's own reading (`editor_notes` in the workspace): the model's main
failure is misreading or dropping a clause of the question, which no single direction or token carries. Tool
issues found: Windows paths with backslashes failed in `analyze`/`candidate` (fixed); the editor's `NOTES.md` was
not stored in the run (fixed for later campaigns).

**Qwen3.5-2B base** (`20261107T054940Z-dev-2b-baseline-ac103d`; dev): the M4 items and seed indices (500 GSM8K-train
calibration items × seeds 0–3; 200 MATH guard items × seeds 0–1), compared with Qwen3.5-0.8B's M4 answers.

| | 0.8B (M4) | 2B |
|---|---|---|
| GSM8K calibration accuracy (SE) | 57.5 % (1.7) | 82.9 % (1.3) |
| accuracy of finished answers | 59.6 % | 84.6 % |
| cut at 8,192 tokens | 3.5 % | 2.3 % |
| items right 0 / 1–3 / 4 of 4 | 99 / 245 / 156 | 30 / 127 / 343 |
| E[p(1−p)] (within-item variance) | 0.136 | 0.070 |
| MDE on 1,319 × 4, independent seeds (from E[p(1−p)]; estimate) | 2.0 points | 1.4 points |
| mean / median tokens per answer | 1,086 / 424 | 811 / 408 |
| MATH guard accuracy, cut | 41.3 %, 32 % | 77.5 %, 16 % |
| vLLM generated tokens/s (calibration job) | ~3,500 | 2,800 |

Paired 2B − 0.8B on the calibration items: +25.4 points (SE 1.4), of which +23.7 on answers both finished. 2B's
remaining error is 17.1 points; items it sometimes gets right carry about 65 % of it (0.8B: about 53 %). The 2B ran
2,400 answers in 18.8 min: slower per token but with shorter answers, so a campaign should take about as long as
with 0.8B (estimate; not yet measured per round).

**Pilot editor campaign on 2B** (`20261107T061825Z-e2-mini-editor-smoke-35fbdd`, `163d72b6…`; dev, prereg sizes, one
round, a fresh session; transcript and `editor_notes.md` stored). Discovery 79.7 % (43 items all right, 15 mixed, 6
all wrong). The editor again read the errors as comprehension slips (a dropped clause, a missed unit conversion),
found by a leave-one-out test that correct-minus-wrong directions did not generalize across items, and screened two
strengths of one "assisted" edit removing the error-weighted direction written by `L22.mlp` (ranked second by
`diagnose components`; KL 0.006 and 0.022). Validation: stage 1 −2.34 and −0.78 points (SE ≈ 1.4), stage 2 +0.05
and −0.05 (SE 0.76): no gain. The stage-2 SE on 2B (0.76) is lower than on 0.8B (0.83–0.86), as §14.5's noise
estimate predicts. Both pilots (two models, two fresh sessions, two edit styles) found no gain in one round; one
round per pilot is not evidence.

### 14.6 What changed in the pre-registration (decision D38)
Blind edits are now sized to a target KL (log-uniform 0.003–0.5) on 16 drift texts, the matrix chosen in proportion
to its weight count; KL limits 0.5 (step) and 1.0 (total).

## 15. Research for plan v3 (2026-11-07): coding, fine-tune repair, pruning, speed, n-gram memory

Nine research passes (web pages, papers, Hugging Face API and file headers, and the installed
transformers 5.20.2 / vLLM 0.33.0 / fla 0.6.0 sources). Tags as the passes gave them: **[read]** primary source read,
**[abstract]** abstract or summary only, **[search]** search snippet only, **[hdr]** our own check of safetensors
headers or file hashes, **[est]** an estimate (arithmetic, not measured). Nothing here is measured on our machine
yet. The goals behind it are D40 and D41.

### 15.1 Qwen3.5 sizes and Qwen3.5-4B
- Sizes: Qwen3.5 0.8B, 2B, 4B, 9B (2026-03-02), 27B, 35B-A3B, 122B-A10B, 397B-A17B [search]. Qwen3.6-27B (dense, 64
  layers, hidden 5120, FFN 17,408) and Qwen3.8-27B (same listed architecture, 2026-08) exist [read, model cards].
- **Qwen/Qwen3.5-4B** [read]: Apache-2.0, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, 9.32 GB in two BF16
  shards, 4.66 B parameters including the vision tower and the MTP head. 32 layers = 8 × (3 Gated DeltaNet + 1 gated
  full attention); hidden 2560, MLP 9216; 16 query / 4 KV heads, head dim 256; GDN 16 key / 32 value heads of dim
  128; tied embeddings; vocabulary 248,320 (padded; 248,044 real tokens).
  - Thinking is on by default; off with `chat_template_kwargs={"enable_thinking": False}`; no `/think` switches.
  - Sampling (temperature / top_p / top_k / presence penalty): thinking 1.0 / 0.95 / 20 / 1.5; thinking for precise
    coding 0.6 / 0.95 / 20 / 0.0; non-thinking 0.7 / 0.8 / 20 / 1.5. Output length 32,768 (81,920 for competitions).
  - Official 4B rows (thinking): LiveCodeBench v6 55.8, OJBench 24.1, BFCL-V4 50.3, TAU2-Bench 79.9, MMLU-Pro 79.1,
    IFEval 89.8, GPQA-D 76.2. **No Terminal-Bench, SWE-bench or HumanEval row.**
  - **Qwen/Qwen3.5-4B-Base** exists (revision `1001bb4d826a52d1f399e183466143f4da7b741b`); the instruct model is its
    fine-tune. Every coding fine-tune below descends from the **instruct** model, so diffs are taken against it.
- **Qwen3.5-9B** [read, config]: 32 layers, the same layer pattern and head counts as 4B; hidden 4096, MLP 12288,
  untied embeddings. Only widths differ from 4B, so there is no shared coordinate system for weight-only transfer.

### 15.2 Coding fine-tunes of Qwen3.5-4B (candidates for fine-tune repair)
Checked through the HF API, model cards, tokenizers and safetensors headers (1 base, 20 fine-tunes). All share the
base vocabulary (248,044 tokens, same merges) and tensor shapes [hdr]. Many drop the 15 `mtp.*` tensors or the vision
tower, store `A_log` in BF16, or use the prefix `model.*`; the diff code must handle all of these. Gains below are
**the authors' own claims**, not ours.

| Repo @ revision | Method | Claimed effect | Note |
|---|---|---|---|
| `jsbaicenter/Aztec-Coder-4B` @ `782366132c15` | full SFT (~1,875 trajectories) + GRPO; embeddings changed [hdr] | own 121-bug set 10.1 → 68.1 % (94 held out); IFEval 84.66 → 87.21; MMLU-Pro 64.0 → 70.0; **Terminal-Bench 2.1 14.6 → 11.2 (regression)** | Apache-2.0; "preview"; text-only, no MTP |
| `smirki/qwen3.5-4b-terminal-v1` @ `03e5ee9db3d4` | LoRA r=64 merged; **the adapter is published** | Terminal-Bench 2.1 (76 tasks, k=2) reward 0.145 → 0.211, sign test p = 0.012 | cleanest diff; 10 downloads |
| `Jackrong/Qwopus3.5-4B-Coder` @ `e726694f407b` | LoRA SFT, 3-stage curriculum to 32K | benchlocal BugFind 52 → 71, ToolCall 90 → 100 | chat template changed; trained on Claude-Opus traces |
| `allenai/tmax-4b` @ `c733e09b808d` | RL (DPPO), 200 steps, checkpoints 100–380 | TB-Lite 31.8 → 42.6, TB 2.0 16.6 → 18.9 (Ai2, arXiv 2606.23321) | low-drift control |
| `FACET-Terminal/FACET-Terminal-Qwen3.5-4B` @ `fce92463208c` | full SFT, **adds an untied lm_head** | TB 2.1 17.60 → 24.72 | shape change |
| `PreciseCoder/PreciseCoder-4B` @ `4138281e4d86` | GDPO RL | no base column | — |
| `Minbyul/AgentMercury-Qwen3.5-4B` @ `a392d4a6fec5` | GRPO on MCP tools | LCB v5+v6 0.366 → 0.435 | lists only improved benchmarks |
| others (khazarai, mahiatlinux, br1-pist, Qwopus3.5-4B-v3) | LoRA-style SFT/DPO | none, or HumanEval+ only | — |

Ranking for repair: **(1) Aztec-Coder-4B** (full fine-tune, clear parent, a coding gain and a regression its own
authors measured), **(2) smirki terminal-v1** (exact LoRA delta), **(3) Qwopus3.5-4B-Coder** (likely general damage,
weak evidence of gain); **tmax-4b** as a low-damage control. None reports a cheap local coding metric, so measuring
each fine-tune's gain and damage ourselves is step zero. No coding fine-tune of 4B from NVIDIA, Nous, OpenThoughts,
all-hands, Salesforce or SWE-smith was found. Licences other than Aztec's (Apache-2.0) must be read before download.

### 15.3 Evaluation suite (local, vLLM 0.33, 12 GB)
- **LiveCodeBench** (MIT) [read]: releases v1–v6 end Mar 2024 … Apr 2025 (400 → 1,055 problems; v6 alone 175). No new
  problems since Apr 2025, so **no contamination-safe window for Qwen3.5** (fine for before/after comparisons; never
  report absolute scores as "unseen"). Grade our own generations with `lcb_runner.runner.custom_evaluator`; pass@k
  over test cases; fix `--num_process_evaluate` (timeouts move scores up to 0.5 points); run inside Docker.
- **EvalPlus** (Apache-2.0) [read]: HumanEval+ 164, MBPP+ 378; `--backend openai --base-url` works with local vLLM;
  Docker image `ganler/evalplus`. Small, old, likely near the ceiling.
- **BigCodeBench** (Apache-2.0) [read]: Full 1,140, Hard 148; Complete and Instruct; default remote grading (code
  leaves the machine, not acceptable); local Docker image.
- **Terminal-Bench** [read]: 2.0 has 89 tasks (2.1 fixes 28), ≥ 5 trials, CI ±2–4.6 points; GPT-OSS-20B scored 3.1 %.
  Harness Harbor (Apache-2.0, `harbor run -d … -a terminus-2`), Docker images 39–71 GB. **For a 4B model it is near the
  floor and too noisy to detect our changes**; at most one illustrative run at the end.
- **Guards** [read]: IFEval 541 (rule-based, Apache-2.0); MMLU-Pro 12,032 (MIT; answers corrected 2025-04-06 and
  2026-01-18, so pin the revision); GSM8K (our pipeline). lm-evaluation-harness v0.4.13 via `local-chat-completions`;
  its thinking support needs the delimiter in the content; simple-evals is deprecated.
- **Power** [est, scaled from our measured GSM8K MDE]: MDE ≈ 5.5 points on 175 items, 3.7 on 378, 2.2 on ~1,100.
- Qwen3.5 in harnesses: serve with `--reasoning-parser qwen3`; harness default lengths (2,048) truncate thinking; LCB
  defaults to temperature 0.2, EvalPlus to greedy: set sampling in the pre-registration.

### 15.4 Fine-tune repair methods (implementation specs)
- **WiSE-FT** [read]: θ = (1−α)θ_base + αθ_ft; α = 0.5 without other knowledge; α chosen by evaluation.
- **LiNeS** (2410.17146) [read]: per block ℓ of L, λ(ℓ) = α + β(ℓ−1)/(L−1), θ = θ₀ + λ(ℓ)τ; single-task form α = γ,
  β = 1−γ with γ picked to maximise 2·acc_target + acc_control. Tensors outside blocks (embeddings, final norm, head,
  MTP) get α. Image models: 99.8 % of the target gain kept, 97.9 % of base control kept; no single-task LLM numbers.
- **TIES** (k = 20 %, sign election, λ = 1), **DARE** (drop p, rescale 1/(1−p); works when |δ| ≲ 0.002), **Breadcrumbs**
  (drop bottom 85–90 % and top ~1 %), **DELLA** (rank-dependent drop, best p = 0.5), **Model Stock** (needs ≥ 2
  fine-tunes) [read].
- **RegMean** (2212.09849) [read]: per linear layer W = (ΣG̃_i)⁻¹ ΣG̃_i W_i, G = XᵀX of the layer input, G̃ = αG +
  (1−α)diag(G), α = 0.9; saturates near 100 batches. For base + one fine-tune: G_base on general text, G_ft on domain
  text [inference].
- **AIM** (2502.02421) [read]: θ = θ_b + (1 − A(1−ω))Δ with A from mean input-channel magnitude of the base on 256 Pile
  sequences, ω = 0.4; applied after another merge.
- **HMA** (2309.06256) [read]: three layer groups with their own α_k (mean α = 0.2); averaging low layers helps most.
- **Localize-and-Stitch** (2408.13656) [read]: keep top 5 % of |τ| (data-free) or a learned ~1 % mask; 0.95–0.99 of the
  fine-tune's performance recovered.
- **Spectral Unforgetting, DG-Hard** (2605.20296) [read]: **tested on Qwen3.5-4B (thinking) after full SFT.** Per
  matrix Δ = U diag(s) Vᵀ, keep singular values above the Marchenko–Pastur threshold τ* = (ω(β)/μ_β)·median(s)
  (≈ 2.858 median(s) for square matrices). Data-free, no hyper-parameters. Scope: tensors with ndim ≥ 2 and ≥ 1,024
  elements (embeddings and GDN conv1d included); 1-D tensors keep fine-tuned values; `A_log` and `dt_bias` skipped.
  Combined score 83.3 vs WiSE-FT (α 0.5) 76.4; repairing attention only collapsed the model. **The strongest ready
  baseline for our experiment.**
- **Negative evidence** (2510.17776) [read]: interpolating Qwen2.5-Coder-7B and OpenThinker3-7B with their bases left
  moderate-to-large forgetting, and one merge degenerated into repetition without answers. Loops are our obstacle
  measure, so every repaired candidate passes the cut-share screen.
- mergekit (LGPL-3.0) does not officially support Qwen3.5 (issue #669); re-implement from the papers, do not copy its
  code into this Apache-2.0 repo.
- Special tensors [inference]: interpolate `A_log` in log space; `dt_bias` and norms 1-D (switchable); rows of added
  tokens from the fine-tune; carry the MTP head unchanged; 4B ties embeddings (one tensor).
- Big models [est]: streaming diffs work tensor by tensor; disk is the limit (200B BF16 ≈ 400 GB per copy, base + FT
  + output ≈ 1.2 TB > our 900 GB); data-free repair possible, validation not.

### 15.5 Structured pruning of Qwen3.5 (from the installed sources)
- **Layout** [read, `transformers/models/qwen3_5/modeling_qwen3_5.py`, `vllm/.../qwen_gdn_linear_attn.py`]:
  - GDN: `in_proj_qkv` [8192, 2560] rows q [0:2048), k [2048:4096), v [4096:8192) (flat, not interleaved);
    `in_proj_z` [4096, 2560]; `in_proj_a`, `in_proj_b` [32, 2560] (one row per value head); `A_log`, `dt_bias` [32];
    `conv1d` [8192, 1, 4] over q, k, v channels in the same order; gated RMSNorm weight [128] shared; `out_proj`
    [2560, 4096]. Value head j uses key head j // 2.
  - Full attention: `q_proj` [8192, 2560] with query and gate interleaved per head (head h rows [512h, 512h+256) query,
    [512h+256, 512h+512) gate); `k_proj`, `v_proj` [1024, 2560]; `o_proj` [2560, 4096]; query head h uses KV head h//4.
  - MLP gate/up [9216, 2560], down [2560, 9216]. Decoder RMSNorms are zero-centred (x̂·(1+w)).
- **Removable units:** MLP neurons (clean); GDN value heads in equal numbers per key-head group (FLA requires HV % H =
  0), with their v/z rows, conv channels, a/b rows, `A_log`, `dt_bias`, out_proj columns; GDN key heads with their
  whole group; full-attention query heads (512 q rows, 256 o columns) or KV heads with their 4 query heads; hidden
  channels (embedding = 635.7 M parameters, 16 % of 4B, every norm, every projection); whole layers (`layer_types`
  accepts any list). **Keep head dims at 128/256** (FlashInfer GDN prefill needs head_k_dim 128; FLA asserts K ≤ 256).
- **Pruning must be uniform per axis**: `Qwen3_5TextConfig` is strict with one `intermediate_size` and integer head
  counts; vLLM's qwen3_5 has no per-layer config. A consistent smaller `config.json` should load in vLLM (all shapes come
  from the config); **untested, so the first check is a pruned 0.8B**. Save as `Qwen3_5ForCausalLM` / `qwen3_5_text` to
  leave the vision tower out; drop the MTP head (`mtp_num_hidden_layers: 0`) or prune it too.
- **Minitron** [read]: importance from forward passes on 1,024 samples (head: Σ‖attention output‖₂; neuron: Σ
  X·W₁ᵢᵀ; channel: Σ LN(X)ᵢ; batch L2, sequence mean); depth by perplexity or block importance 1 − E[cos(Xᵢ, Xᵢ₊₁)];
  one-shot ranking; width before depth; logit-only forward-KL distillation; 94B tokens per model (1.8B for candidate
  ranking). **Minitron-SSM** (2504.11409): hybrid Nemotron-H 8B → 4B; heads ranked and permuted only within their
  group; sensitivity depth > Mamba heads > FFN ≈ embedding; attention not pruned; 380B KD tokens; > 96 % kept.
- **Depth pruning is a bad fit for our goal**: Gromov et al. saw Qwen's MMLU collapse at 20 % of layers removed, and
  GSM8K "harmed by any amount" of layer pruning [read]. Code is fragile under pruning: HumanEval 3.4 % after
  LLM-Pruner without recovery (PASER) [search]; ShortGPT keeps multiple-choice scores while XSum falls 19.4 → 0.67
  [read]. Domain calibration data does not reliably beat general data (Bandari et al.) [abstract].
- **No published pruning of Gated DeltaNet / Qwen3-Next / Qwen3.5** [search]: our work would be the first.
- **Gradient-free compensation** [read]: FLAP score S_j = Var(X_j)·‖W_{:,j}‖² with bias compensation (Qwen3.5 has
  bias=False, so it needs a code change); SlimGPT structured OBS with H = 2XXᵀ; least-squares refit W'_S = W_S +
  W_R C_RS (C_SS + λI)⁻¹ for down_proj, out_proj, o_proj inputs [standard derivation].
- **Recovery on 12 GB** [read/est]: PEFT LoRA with explicit targets (`in_proj_qkv, in_proj_z, out_proj, q_proj, k_proj,
  v_proj, o_proj, gate_proj, up_proj, down_proj`); bf16 LoRA on 4B ≈ 10 GB (Unsloth); gradient checkpointing
  supported; chunked KL over the 248K vocabulary (Liger has `apply_liger_kernel_to_qwen3_5`); teacher logits cached
  offline (top-32 ≈ 192 B/token ≈ 19 GB per 100M tokens; random-sampling KD 2503.16870 avoids top-k bias). A laptop
  budget of ~10⁸ tokens is ~1,000× below Minitron: expect a task-focused model, not Minitron quality.

### 15.6 Speed: tables and drafts used by a model (vLLM 0.33)
- Speculative methods in v0.33: `ngram`, `ngram_gpu`, `draft_model`, `suffix` (needs `arctic-inference==0.1.1`),
  `eagle`, `eagle3`, MTP [read, `vllm/config/speculative.py`]. For Qwen3.5-4B the vLLM recipe uses
  `{"method": "mtp", "num_speculative_tokens": 1}` [read].
- **Known bugs on hybrid GDN models** [read]: #39273 (open) `ngram` silently corrupts output; #62304 (open) 8/192
  wrong greedy outputs on 0.31 (0.32+ reported clean); #53912 (open) MTP with prefix caching corrupts some outputs.
  So: MTP-1 with prefix caching off, and **check identical outputs against a run without speculation** before use.
- **REST** (retrieval drafts from a code datastore) [read]: HumanEval speed-up 1.83× (0.9 GB store) … 2.36× (27 GB),
  CodeLlama-7B; `main` stores u16 token ids (our vocabulary needs i32, on its `llama3` branch); not in vLLM/SGLang.
- **infini-gram** 2.6.0 [read]: `--token_dtype u32` needed (and `vocab_size=248320` at query time); ~7–9 bytes/token;
  no Qwen tokenizer option (tokenize beforehand).
- Corpora [read]: The Stack v2 (gated, Software Heritage agreement for bulk), StarCoderData (gated), OpenCoder
  annealing corpus 26.8 GB (ODC-BY, open), github-code-clean (mixed licences, filter).
- Speculative decoding changes speed only, never quality.

### 15.7 N-gram memory and cross-model transfer
- **Engram** (DeepSeek, 2601.07372) [read]: hashed 2-/3-gram embedding tables (8 heads, dim 1280), context gate, causal
  depthwise conv, added to the residual at layers 2 and 15; Engram-27B vs MoE-27B: MMLU 57.4 → 60.4, BBH 50.9 → 55.9,
  HumanEval 37.8 → 40.8; a 100B-parameter table in host DRAM costs ≤ 2.8 % throughput. **Always pretrained jointly**;
  turning it off keeps only 29–44 % of factual scores, so it mainly stores facts. Repo has a demo only.
- Retrofits (2026) [read/abstract]: Engram Adapter (frozen Qwen3-4B/8B + trained adapter); Lngram (frozen Qwen3-1.7B +
  ~200M trained module; general average fell 0.726 → 0.670); Memory Grafting (tables of Qwen3.5-35B-A3B hidden states
  for frequent n-grams, 33 A100-hours to build; the receiving model pretrained with them; 2.8B average 51.95 → 53.86);
  sparse-memory retrofit (FFNs of three layers replaced, healing training). **NGM** (2605.16893) is the only training-free
  module (mean of frozen token embeddings of the last 2–3 tokens, cosine gate, scale 0.1 at layers 2 and 15; Qwen3-4B
  10-task average 61.40 → 62.91), but its scale and layers appear chosen on its own test benchmarks and there is no code.
- infini-gram interpolation cuts perplexity (Llama-2-70B 4.65 → 3.95) but "might … be harmful" to open-ended
  generation; kNN-LMs "do not improve reasoning and seem to hurt it" [read/abstract].
- **Proxy-tuning** (2401.08565) [read]: adding (tuned small − untuned small) logits to a large model closes 88–91 % of
  the gap; code pass@10 Llama2-13B HumanEval 33.7 → 65.7; runs several models at inference.
- Hidden-space converters between sizes (Gemma-2 2B ↔ 9B) need activations and a fit; 2B → 9B next-token
  cross-entropy +39 % [read]. None for Qwen3.5 or GDN; none data-free.
- No paper measures how much of an MLP block's output the last n tokens explain; early-layer FFN neurons often act
  as n-gram detectors (Voita et al.) [abstract]. A cheap test design is in `docs/PLAN.md` (M9).

### 15.8 Prior practice: Groot and Whittle (2026)
Model cards read through a summarising fetch tool [read]; all numbers are self-reported by their authors; nobody
else has checked them.
- **Groot** (`GrootTeam/*`, 2026-10-23; not NVIDIA's GR00T robotics models): Groot-19B-A3B from Qwen3.6-35B-A3B
  (128 routed + 1 shared experts vs the parent's 256 [search]; "fewer than 0.1B tokens" of post-training; 16-benchmark
  average 41.44 vs parent 38.08; Terminal-Bench 2.1 52.10 vs 43.82; 23.1 % fewer output tokens), Groot-65B-A6B from
  Qwen3.8-Flash-Next (−3.88 points), Groot-238B-A18B from GLM-5.3-Flash (−0.89), Groot-280B-A16B from DeepSeek-V4.1-Flash
  (has a 197B Engram memory). **Method not stated** (no prune/merge/distil wording; a cited paper "Scaling Down LLMs for
  Broader Deployment" (2026) has no URL). Inference only: experts were halved, then lightly post-trained.
- **Whittle** (HF `logic65` / `whittleOrg`, Apache-2.0; tooling repo
  `logic65/mini-next-a100-kit` not accessible):
  - `Qwen3.8-Whittle-MoE-27B-A17.8B`: the **dense** Qwen3.8-27B converted to MoE without new weights (each FFN of
    width 17,408 split into 64 routed slivers of 192 + one shared expert of 5,120; 16 slivers active). Gibberish right
    after the split (4/39 on its battery); **training only the routers** brought it to 27/39; later distillation on 245
    parent answers with top-32 logprobs cut the single-turn loop rate 69 % → 8 %.
  - `Qwen3.6-Whittle-25B-A3B`: 76 of 256 experts per layer removed by a gate-free mean-squared-activation-norm score
    (REAP-like, arXiv 2606.15716); kept experts carried 82 % of routed traffic (71 % in the worst layer); 1M-token mixed
    calibration (encyclopaedia, textbooks, maths, code, chat); heal 1.8M tokens with 2·KL(teacher‖student) + CE,
    training routers, shared experts and rank-8 LoRA. Held-out CE 1.770 → 1.863 (raw prune 1.926).
  - `Whittle-Qwen-3.8-45B-A3B`: pruned experts restored from the original model, then a LoRA distillation heal from
    Qwen3.8-27B (411 steps, about 48 min on one RTX PRO 6000; ~10k teacher answers + 3k raw rows): HumanEval 133 vs 123
    of 164, GSM8K 373 vs 367 of 400, PopQA 108 vs 98 (against the pre-heal splice).
  - Its 35B base carries a **10B hashed bigram/trigram memory** copied structurally from Qwen3.8-Flash-Next's table and
    injected before layer 2; its cards **contradict** each other on the memory's value (+4.93 nats code CE when zeroed
    vs "~0" after distillation). PopQA long-tail names 94 vs 132 for the parent: pruning lost knowledge.
  - `Qwen3.8-Whittle-16B` (**dense**): 20 of 64 layers cut in blocks chosen by measured boundary cost, 25 % MLP width
    cut ranked by ‖down column‖ × activation std, QLoRA heal on 11M tokens; battery 25/39 → 36/39.
- **REAP** (Cerebras, arXiv 2510.13999; code Apache-2.0) [abstract/read]: expert score = router gate × activation norm;
  pruning beats merging for generation; `cerebras/Qwen3-Coder-REAP-25B-A3B` (128 → 103 experts, no fine-tuning, code +
  tool-calling + SWE calibration): HumanEval 92.1 → 94.5, BFCL 63.2 → 62.2.
- **What we take** (our student is dense, so expert pruning does not apply): the dense Whittle-16B recipe is the
  Minitron pattern at hobby scale and fits M7; mixed calibration sets; the 2·KL + CE heal loss with offline top-k
  teacher logprobs (fits M7 and our 12 GB GPU); reporting the share of activation "traffic" kept per layer; a loop
  battery and a long-tail knowledge probe (PopQA) as standard guards, since pruning lost long-tail knowledge; restoring
  removed parts from the original as a repair move (M6); n-gram memory transfer between models exists in practice but
  its value is unproven (M9 measures it). **What we do not copy:** decisions on 39-item batteries, 50- or 200-question
  sets and single samples (M4: two identical-model runs on 500 items differed by 2.5 points).

## 16. M6.0–M6.1 (2026-11-07) [measured: development runs, NOT evidence]

### 16.1 Material on disk and the first pair plan
- Fetched with every pinned weight hash verified: `qwen3.5-4b`, `qwen3.5-4b-base`, `aztec-coder-4b`,
  `smirki-terminal-v1` (with its LoRA adapter, without the 1 GB `trainer_state.pt`), `tmax-4b` (about 43 GB). Each
  took 4–5 minutes. `qwopus3.5-4b-coder` is registered but not fetched (D42).
- `ww merge plan qwen3.5-4b aztec-coder-4b` (header only): 426 text tensors shared, 312 base-only (297 vision,
  15 MTP), no fine-tune-only tensor, no shape mismatch, 48 dtype differences (`A_log` and `linear_attn.norm.weight`
  are F32 in the base, BF16 in Aztec), 32 layers each, both tied.

### 16.2 Qwen3.5-4B on this GPU (run `20261107T201239Z-m6-feasibility-08ebed`; failed earlier attempts `…-f6ed97`, `…-2aafb3` kept)
- **Memory:** vLLM loads the text weights in 7.94 GiB. The Windows desktop held 1.25–1.54 GB of the 12 GB during the
  runs. 32k context (32,768 output + 2,048 prompt) needs 1.11 GiB of KV with prefix caching off (1.23 GiB on).
- **vLLM's profiled KV budget is unstable here:** at the same `gpu_memory_utilization` (0.82–0.84) it gave 0.09,
  0.29, 0.6–0.7, 1.28 and 1.54 GiB on different engine starts (the desktop's GPU use moves during profiling). So a
  run cannot rely on it. **Fixed `kv_cache_memory_bytes` works:** 1.0 GiB is too small for 32k, 1.5 GiB and
  2.0 GiB start reliably (2.0 GiB = 62,567 tokens, 1.8 concurrent 32k requests).
- **Prefix caching costs concurrency:** with it on ("align" Mamba mode) vLLM keeps Gated DeltaNet state per cache
  block; decode sequences were capped at 35 and throughput at 16 requests was 251 tokens/s. With it off and a fixed
  2 GiB KV: **41.8 tokens/s at 1 request, 567 at 16, 627 at 32** (1,024 new tokens, `ignore_eos`). Engine start
  24–50 s (torch.compile cached).
- **Answer lengths** (24 GSM8K-train + 24 MATH-train items, model-card sampling, 1 sample; accuracies are dev and
  noisy at n = 24):

  | mode | dataset | mean | median | p90 | max | cut at cap | accuracy |
  |---|---|---|---|---|---|---|---|
  | thinking (cap 32,768) | GSM8K-train | 5,114 | 3,813 | 8,289 | 25,253 | 0 | 0.875 |
  | thinking | MATH-train | 7,920 | 4,548 | 20,873 | 29,491 | 0 | 0.958 |
  | no thinking (cap 8,192) | GSM8K-train | 607 | 365 | 870 | 4,695 | 0 | 0.875 |
  | no thinking | MATH-train | 994 | 729 | 1,537 | 5,123 | 0 | 1.0 |

  Thinking produced 312,815 tokens in 1,135 s (276 tokens/s: the long tail runs at low concurrency); no thinking
  38,416 tokens in 118 s. **Thinking costs about 8× the tokens and 10× the time** on these items, with no visible
  accuracy gain at this n. Coding lengths are still unmeasured (M6.2 smoke).
- **Torch session:** text model load 11.6 s, 7.93 GiB. Peak memory for one teacher-forced pass: 8.99 GiB at 8,192
  tokens without the output head; with the head (logits over 248k tokens) 9.87 GiB at 4,096 and 11.79 GiB at 8,192
  (at the limit). NLL proxies should use ≤ 4,096-token windows or compute the head in chunks.

### 16.3 Consequences for M6 [est]
- Serve with `enable_prefix_caching=False` and a fixed `kv_cache_memory_bytes` (2 GiB with the desktop on the GPU);
  `max_num_seqs` ≤ 32.
- Rough cost per model on the proposed suite with one sample (§15.3 sizes; coding answers assumed 10k tokens with
  thinking, about 1k without): **about 15–20 GPU hours with thinking, about 2 without** [est, to be replaced by the
  M6.2 smoke]. E4 needs about ten model evaluations (base, fine-tune, arms, A/A), so thinking mode would take one to
  two weeks of GPU time; no thinking about a day.
- Freeing the 1.3–1.5 GB the desktop holds (display on the integrated GPU) would allow a 3+ GiB KV cache and more
  long requests at once [inference].

## 17. M6.2 (2026-11-08): the evaluation suite [read: sources as marked; measured where marked]

### 17.1 What was built and why (code: `weightwright/bench/`)
- **Tasks:** `lcb` (LiveCodeBench lite v1–v6), `humanevalplus`, `mbppplus` (coding); `ifeval`, `mmlu-pro`, `gsm8k`
  (general guards). Each task = pinned items + upstream prompt + grader; a **mode** fixes thinking on/off, sampling
  (Qwen3.5-4B card) and `max_tokens` (32,768 thinking, 8,192 off). Engine: M6.1 settings (prefix caching off, fixed
  2 GiB KV, ≤ 32 sequences). With thinking on, graders see only the text after `</think>`; an answer whose thinking
  never closed is graded as empty and counted (`think_open`).
- **Sandbox:** model-written code runs only in Docker (`--network none`, read-only root, user `nobody`, caps dropped,
  memory/pid limits, read-only inputs, digest-pinned images). Native Docker Engine in WSL Ubuntu (not Docker Desktop
  integration), installed once with sudo.
- **LiveCodeBench** (`livecodebench/code_generation_lite` @ `0fe84c39`, 6 files, 4.5 GB) [read: HF API, GitHub
  `LiveCodeBench/LiveCodeBench` @ `28fef95`]: rows read as plain jsonl (the HF loader script is not run). Private
  tests are base64 → zlib → pickle → JSON; the pickle holds one string (checked with `pickletools` on sample rows: no
  GLOBAL/REDUCE opcodes), so it is opened with an unpickler that refuses every global. **lcb_runner itself is not
  used:** it loads an unpinned HF revision through remote code, needs torch and vLLM even to grade, runs
  `pickle.loads` on downloaded data, and expects the full benchmark in its own order (our dev/sealed split differs).
  Instead `bench/lcb_grader.py` ports its test harness (MIT): same prelude, 6 s SIGALRM per test, stop at first
  failure, error codes, `class Solution` rule, stdin mocks, `__main__` unwrapping, line/Decimal comparison,
  `reliability_guard`, global timeout `(timeout + 1) × n_tests + 5`. **Deviations:** a fresh `python` process per
  (problem, sample) from a thread pool instead of `multiprocessing.Process` in a process pool (result over a pipe, so
  the solution's prints cannot corrupt it); results appended and resumable. Upstream sets no per-process memory
  limit; the port keeps that (the container has an 8 GB limit; the kernel's OOM killer ends the largest process,
  which then counts as failed). Prompt: upstream generic chat style (system message + `### Question/Format/Answer`);
  extraction: lines between the last two lines containing a fence. Upstream defaults: 12 workers, 6 s.
- **Parity with upstream: passed (§17.3).** 93 answers graded by lcb_runner @ `28fef95` and by the port: identical
  per-test results for all 93.
- **EvalPlus** [read: GitHub `evalplus/evalplus`, Docker Hub]: upstream `ganler/evalplus:v0.3.1` (= latest,
  2024-10-20) pinned by digest, run unmodified (`evalplus.sanitize`, then `evalplus.evaluate`) on our pinned release
  files (HumanEvalPlus v0.1.10, MbppPlus v0.2.0) passed through `HUMANEVAL_OVERRIDE_PATH` / `MBPP_OVERRIDE_PATH`.
  `--min_time_limit 1.0` (the v0.3.1 default; master changed it to 4.0) and `--gt_time_limit_factor 4.0` are passed
  explicitly; evalplus measures reference runtimes on this machine (cache kept with the run). **Deviation:** the
  chat prompt is upstream's instruction as a plain user turn; upstream also pre-fills the assistant turn with a code
  fence, which conflicts with a thinking block. evalplus expects every task in a samples file, so subset runs fill
  the other tasks with empty solutions and drop them from the scores.
- **IFEval** (`google/IFEval` @ `966cd895`, Apache-2.0) [read]: Google's reference grader vendored at `e6890f8`
  (Apache-2.0; NOTICE) with three patches: `absl.logging` → `logging`, langdetect seeded (it is random otherwise),
  sentence tokenizer via nltk's `PunktTokenizer` on the pinned punkt_tab data (the old pickle path is refused by newer
  nltk, CVE-2024-39705). `lm-eval`'s copy was not used (it downloads NLTK data at import time). Four metrics
  (prompt/instruction × strict/loose) as in `evaluation_lib`; `correct` = prompt-level strict. The HF copy differs
  from Google's in key 2785 (placeholder count wording); the HF copy is the common choice (lm-eval).
- **MMLU-Pro** (`TIGER-Lab/MMLU-Pro` @ `b189ec76`, data identical to `24ac2da`, 2026-01-19) [read]: zero-shot
  version of upstream `evaluate_from_api.py` (`f418b11`): same header and option format, target question ending in
  "Answer: Let's think step by step." without the five worked examples; upstream's three extraction patterns in order
  after removing `**`. **Deviation:** no answer scores 0 (upstream draws a random letter) and is counted; which
  pattern matched is recorded (the third, "last standalone letter", is lenient). No "N/A" option at this revision.
- **GSM8K:** existing math grader (math-verify on the last `\boxed{}` after `</think>`); the test split stays sealed.
- **Splits (proposal; the E4 prereg fixes them), seed `m6-suite-v1`:** LCB v1–v5 halves by hash (sealed 440, dev 440)
  and v6 sealed (175); MMLU-Pro two disjoint stratified 1,000-item subsets; IFEval sealed 271 / dev 270; GSM8K
  sealed = test (1,319), dev = 500 train items; HumanEval+ and MBPP+ dev only (cheap check).

### 17.2 Licence notes
- LiveCodeBench: the HF card says `license: cc` without a variant; the loader script and the GitHub repository say
  MIT. Recorded as MIT from the repository, mismatch noted (`data/sources.json`, `DEPENDENCIES.md`).
- New Python dependencies: nltk 3.10.4 (Apache-2.0), langdetect 1.0.9 (Apache-2.0 per GitHub), immutabledict (MIT);
  transitive BSD/MIT/PSF/MPL. MBPP problems are CC-BY-4.0 (HF card), HumanEval MIT.

### 17.3 Data, grader self-test and LCB parity (2026-11-08) [measured]
- **Data** (`ww suite fetch all`, 2026-11-07 21:23–21:43 UTC, exit 0; counted by `ww data list`): livecodebench
  1,055 problems (6 files, 4.49 GB; 1,055 test files in `datasets/livecodebench/tests/`, none empty), ifeval 541,
  mmlu-pro-test 12,032, mmlu-pro-validation 70. Item and id hashes are in the dataset records.
- **Two sandbox bugs found by the first selftest, fixed (commit `6c010b0`):** (1) `evalplus.sanitize` loads HumanEval+
  *and* MBPP+ whatever the dataset, so with only one override file it tried to download the other and failed (no
  network); both release files and both override variables are now always given. (2) Folders the container creates
  under `/out` belong to `nobody` and could not be deleted by the host user; the container command now runs under
  `umask 0000`.
- **`ww suite selftest`: passes** (twice in a row): IFEval 2/2 verdicts; LCB port 13/13 verdicts, including the three
  hostile cases (network, write to `/in`, read the host home: all blocked); EvalPlus empty answers 0/164 and 0/378
  pass; canonical solutions 163/164 (HumanEval+) and 376/378 (MBPP+).
- **Canonical failures are upstream's:** the same three fail when the same image runs as root without our limits
  (no memory/CPU caps): HumanEval/32 (base and plus fail, no failing test listed), Mbpp/255 (plus input with 5 colours
  and n = 77 exceeds the time limit derived from its own reference run), Mbpp/630 (`evalplus.sanitize` drops the
  recursive helper generator `adjac()`, so the call fails). The selftest lists these three with reasons; any other
  canonical failure fails it. Model answers to these tasks are graded as upstream grades them (no correction).
- **LCB parity with upstream: passed.** lcb_runner @ `28fef95` (tarball sha256 `56c7c42a…`, numpy and tqdm installed
  in a throwaway folder; network only for these downloads) graded the same jobs through
  `evaluate_generations_by_problem` (timeout 6 s), in the same sandbox settings, with `lcb_runner/evaluation/__init__`
  bypassed (it imports unrelated modules). Compared per answer: per-test result list, pass, error code.
  Selftest jobs 13/13 identical; smoke answers thinking off 40/40 identical (21 pass; −2 ×10, −4 ×8, −3 ×1), thinking
  on 40/40 identical (24 pass; −4 ×16, mostly answers with no code because thinking never closed). Total 93/93,
  12 workers for the smoke answers as in the port's default. Scripts were throwaway (not in the repo).
- **Splits written** (`ww suite splits --write`, commit `50c258b`): sizes as proposed in §17.1; written twice with
  identical files.

## 18. Suite smoke on Qwen3.5-4B (2026-11-08) [measured: development run, NOT evidence]

Run `20261107T220539Z-m6-suite-smoke-75bcea` (fingerprint `6046425d…`, passes `ww verify`): 40 dev items per task,
one sample, thinking off then on, M6.1 engine (prefix caching off, 2 GiB KV, ≤ 32 sequences). An earlier attempt
(`20261107T215802Z-m6-suite-smoke-893563`) failed when another desktop application took GPU memory while the engine
was starting (KV allocation of 2 GiB with 0.2 GiB free); it is kept.

### 18.1 Results (accuracy at n = 40 is noisy; only lengths and times are used for decisions)

| task | mode | accuracy | cut at max | thinking open | mean tok | p90 | max | gen s | grade s |
|---|---|---|---|---|---|---|---|---|---|
| gsm8k | off | 0.925 | 0.000 | – | 525 | 564 | 5,516 | 122 | 10.5 |
| ifeval | off | 0.800 | 0.000 | – | 305 | 610 | 1,465 | 37 | 10.9 |
| mmlu-pro | off | 0.700 | 0.075 | – | 2,177 | 7,503 | 8,192 | 231 | 9.1 |
| humanevalplus | off | 0.675 | 0.000 | – | 296 | 563 | 876 | 24 | 43.2 |
| mbppplus | off | 0.600 | 0.000 | – | 290 | 446 | 507 | 21 | 61.0 |
| lcb | off | 0.525 | 0.175 | – | 2,918 | 8,192 | 8,192 | 378 | 21.8 |
| gsm8k | on | 0.950 | 0.000 | 0.000 | 5,364 | 16,146 | 26,746 | 791 | 11.1 |
| ifeval | on | 0.950 | 0.000 | 0.000 | 4,365 | 8,800 | 9,680 | 432 | 10.6 |
| mmlu-pro | on | 0.750 | 0.000 | 0.000 | 6,372 | 11,911 | 22,592 | 947 | 9.1 |
| humanevalplus | on | 0.875 | 0.000 | 0.000 | 1,631 | 4,019 | 8,679 | 200 | 41.2 |
| mbppplus | on | 0.650 | 0.050 | 0.050 | 2,729 | 2,692 | 32,768 | 789 | 57.9 |
| lcb | on | 0.600 | 0.400 | 0.400 | 21,247 | 32,768 | 32,768 | 5,876 | 21.7 |

- **Coding with thinking on (first measurement):** LCB answers average 21,247 tokens; 40 % never close the thinking
  block within 32,768 tokens (graded as empty). HumanEval+ stays short (mean 1,631). Thinking off, 17.5 % of LCB
  answers reach the 8,192 cap.
- **The KV cache limits thinking runs.** With `max_model_len` 34,816 the 2 GiB cache holds 62,567 tokens, i.e. 1.8
  full-length sequences at once (vLLM log); thinking off (10,240) it is 5.39. Measured generation speed: LCB thinking
  145 tok/s, MBPP+ thinking 138 tok/s, against 309–561 tok/s for the thinking-off tasks (M6.1: 627 tok/s at 32
  sequences).
- **Grading is cheap:** 9–61 s per task of 40 answers (EvalPlus includes measuring reference runtimes); engine start
  26–36 s per task.

### 18.2 Time per model for the proposed full suite [est]
Per-item generation time of the smoke × full item counts (LCB 1,055, HumanEval+ 164, MBPP+ 378, IFEval 541, MMLU-Pro
2,000, GSM8K 1,819), one sample: **thinking off 7.7 h** (LCB 2.8, MMLU-Pro 3.2, GSM8K 1.5); **thinking on 70 h**
(LCB 43, MMLU-Pro 13, GSM8K 10, MBPP+ 2.1, IFEval 1.6). Rough: long tails dominate and the full runs keep the GPU
fuller than a 40-item batch.

### 18.3 Consequences for M6.3 (options; nothing decided)
- A thinking-on suite at these settings costs about 70 GPU hours per model; M6.3 alone (base + two fine-tunes + an A/A
  run) would be about 280 h [est]. Thinking off: about 31 h [est].
- Ways to raise the KV budget (none measured yet): FP8 KV cache (`kv_cache_dtype="fp8"`, about twice the tokens; its
  effect on answers must be measured first); moving the desktop display to the integrated GPU (frees 1.3–1.5 GB, so
  about 3.3 GiB of KV instead of 2); both together roughly 3× the concurrent long sequences.
- 40 % of LCB thinking answers are still cut at 32,768 tokens, so a thinking-on LCB score at this budget partly
  measures how often the model stops in time.

## 19. M6 pilot (pre-registered, `prereg/M6-pilot.yaml` v2): is there damage to repair? [Phase A result in §19.3]

Goal: the cheapest test that answers "is there hope in fine-tune repair?" clearly, run locally overnight. Code `weightwright/experiments/m6_pilot.py` (`ww exp m6-pilot`), tests `tests/test_m6_pilot.py`.

- **Stage 1:** Qwen3.5-4B, Aztec-Coder-4B and smirki terminal-v1 on the same dev items, thinking off, one sample:
  HumanEval+ 164, MBPP+ 378, LCB 200 (coding); IFEval 270, MMLU-Pro 300, GSM8K 500 (general); 1,812 answers per
  model. Gate: a coding gain and a general loss of ≥ 8 points on the domain mean (95 % paired bootstrap interval
  above 0), or ≥ 15 points on one task (99 % interval above 0). Otherwise the run stops ("no damage to repair in
  this material").
- **Stage 2** (only if a fine-tune qualifies): WiSE-FT α 0.5 and 0.7, LiNeS γ 0.5. Verdict "hope" if a merge keeps
  ≥ 50 % of the gain, recovers ≥ 50 % of the loss and the sum is clearly above 1 (the straight line gives 1).
- **Checks before the run (not evidence):** both fine-tunes load in vLLM 0.33 with the suite engine
  settings and answer sensibly (engine start 52 s Aztec, 80 s smirki); all three models ship the same
  `chat_template.jinja`; the fine-tunes' `generation_config.json` hold only the EOS id (no hidden sampling
  defaults). A LiNeS merge of Aztec into the base layout took 25 s, 9.34 GB, peak RAM 14.5 GB, and loaded and
  answered in vLLM. Aztec's card reports IFEval and MMLU-Pro gains (third-party claim), so a stop after stage 1 is a
  plausible outcome.
- **GPU telemetry** (new): temperature, power, clocks and thermal/power throttling flags every 15 s in
  the run (`telemetry/gpu.jsonl`), summarized per evaluation. Under WSL `nvidia-smi` gives no fan speed and no memory
  temperature. At idle: 56 °C, 9 W, enforced power limit 140 W.

### 19.1 Design review before the run (2026-11-08) [simulated: synthetic data, NOT measured]
An independent review of the plan and the pilot preceded the run. The decision rules were simulated with the pilot's
own `boot_means`, `gate` and `repair` (`scripts/m6_pilot_oc.py`, seed 20261108, 200 simulated pilots per row,
2,000 bootstrap draws; latent item difficulty N(0, 2) on the logit scale shared by all models, one sample per item,
base accuracies from §18.1). Output of `uv run python scripts/m6_pilot_oc.py 200` with the v2 code:

| true gain = loss per task | qualifies | small_tradeoff | no_clear_tradeoff |
|---|---|---|---|
| 0 points | 0.00 | 0.01 | 0.99 |
| 3 | 0.00 | 0.20 | 0.80 |
| 5 | 0.01 | 0.70 | 0.29 |
| 8 | 0.26 | 0.71 | 0.03 |
| 10 | 0.73 | 0.27 | 0.00 |
| 12 | 0.98 | 0.01 | 0.00 |

| stage 2: gap, true sum of shares (line = 1.0) | gate not passed | hope | no_repair | undetermined |
|---|---|---|---|---|
| 10 points, 1.0 | 0.28 | 0.04 | 0.01 | 0.67 |
| 10, 1.3 | 0.26 | 0.32 | 0.00 | 0.43 |
| 10, 1.6 | 0.23 | 0.72 | 0.00 | 0.05 |
| 15, 1.0 | 0.00 | 0.04 | 0.10 | 0.86 |
| 15, 1.3 | 0.00 | 0.83 | 0.00 | 0.17 |
| 15, 1.6 | 0.00 | 1.00 | 0.00 | 0.00 |

- A throwaway scratch simulation (same data model, σ 1.5 and 2.5; not kept) gave a bootstrap SD of the
  coding-domain gain of about 2 points, i.e. a 95 % interval of about ±4 points, in line with v1's binomial
  estimate (±3.5–4). The table above was run twice with identical output.
- **Findings:** (1) v1 called every stop "no damage", but a true 5-point trade-off never passes the gate; (2) the
  "no repair" verdict is almost never reached (1 % with merges exactly on the line at a 10-point gap), so a null
  result reads "undetermined"; (3) in a bootstrap draw with a zero gap the shares were 0/0 = NaN, which forced
  "undetermined" and wrote NaN into `results.json` (seen once in an early simulation).
- **Changes (prereg v2, approved before the run; items, sizes, thresholds, merges and seeds unchanged):** two stop outcomes
  (`stop_small_tradeoff`, `stop_no_clear_tradeoff`); stage 2 declared a one-sided screen; every outcome names its
  pre-committed next step, quoted in the report; draws without a gap count against both decisions (stand-in ±1e9,
  reported as `draws_without_gap`; the bound is written as null); diagnostics (cut share, loop share, mean tokens)
  reported but not used in decisions. Not changed: the whole dev parts of LCB (440) and MMLU-Pro (1,000) would raise
  the chance of "hope" for strong repair (a throwaway scratch simulation, not kept, so no figure is given here) but
  roughly double the run time (about 21 h [est]); the short overnight run was kept.

### 19.2 Run attempts
- **Attempt 1 failed (kept): `20261108T020748Z-m6-pilot-18b301`** (commit `5229ebc`). The first engine start
  (`qwen3.5-4b__gsm8k`) was refused by vLLM: "Free memory on device cuda:0 (10.69/11.91 GiB) on startup is less
  than desired GPU memory utilization (0.92, 10.96 GiB)". Cause: a code bug. The vLLM share was computed from
  `nvidia-smi`, which under WSL showed 170 MiB used, while CUDA saw about 1.2 GiB held by the Windows desktop
  (earlier nvidia-smi readings had shown the desktop's share; this time it did not). Fix: `experiments/m6._gpu_memory`
  now asks CUDA (`torch.cuda.mem_get_info` in a short child process, nvidia-smi as fallback); checked in WSL right
  after: CUDA 1,173 MiB used vs nvidia-smi 169 MiB, share 0.863 (10.28 GiB requested of 10.77 GiB free). The job
  watcher also raised a false "GPU HOT/THROTTLING" line (its grep for " Active" matched "Not Active"), fixed.
- **Attempt 2 completed: `20261108T021026Z-m6-pilot-29710b`** (commit `870b1a0`, clean tree), 02:10–05:07 UTC
  (2 h 56 min; about 1 h per model against the prereg's 1.7 h estimate). Passes `ww verify` (784 files, fingerprint
  `0cf2d386…`); in the proof pack (`proof/20261108T021026Z-m6-pilot-29710b/`, `ww proof verify` OK).

### 19.3 Result [measured: Phase A, dev items, thinking off, one sample per item]
Accuracy (from the run's `results.json`):

| model | HumanEval+ | MBPP+ | LCB | coding mean | IFEval | MMLU-Pro | GSM8K | general mean |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B (base) | 0.774 | 0.651 | 0.560 | 0.662 | 0.822 | 0.730 | 0.942 | 0.831 |
| Aztec-Coder-4B | 0.762 | 0.638 | 0.385 | 0.595 | 0.741 | 0.707 | 0.942 | 0.796 |
| smirki terminal-v1 | 0.780 | 0.659 | 0.565 | 0.668 | 0.807 | 0.720 | 0.954 | 0.827 |

Gate (paired bootstrap, 10,000 draws; gain = FT − base on coding, loss = base − FT on general):

| fine-tune | coding gain (95 % CI) | general loss (95 % CI) | class |
|---|---|---|---|
| Aztec-Coder-4B | −0.067 (−0.100 … −0.033) | +0.035 (+0.013 … +0.058) | no_clear_tradeoff |
| smirki terminal-v1 | +0.006 (−0.021 … +0.034) | +0.004 (−0.015 … +0.023) | no_clear_tradeoff |

Per task (99 % CI), the only clear differences: **Aztec LCB −0.175 (−0.270 … −0.080)** and **Aztec IFEval −0.081**
(loss +0.081, +0.022 … +0.144). All other task differences of both fine-tunes have 99 % intervals that include 0
(largest: Aztec MMLU-Pro −0.023, HumanEval+ −0.012, MBPP+ −0.013; smirki within ±0.015 everywhere).

- **Pre-registered outcome: `stop_no_clear_tradeoff`** (stage 2 not run). Neither fine-tune trades coding for general
  skills on this suite with thinking off. Aztec is **worse on both sides** (coding loss driven by LCB, general loss
  driven by IFEval); smirki is indistinguishable from the base.
- Interpretation [inference, not tested]: Aztec was trained with SFT trajectories and GRPO, probably with thinking;
  with thinking off its LCB answers are shorter (mean 2,580 tokens vs the base's 3,543; cut at 8,192: 20.0 % vs
  23.5 %), so the thinking-off mode may be outside its training. Its authors' IFEval and MMLU-Pro gains (third-party
  claims, probably thinking on) are not reproduced here in thinking-off mode. smirki's LoRA (terminal tasks) leaves
  single-turn skills unchanged at this resolution.
- What this does **not** say: nothing about repair methods; nothing about these models with thinking on or on
  agentic terminal tasks (the fine-tunes' targets).
- Diagnostics (not in decisions): cut share and loop-detector share equal across models (LCB cut 20–24 %, loops
  ≤ 1 %), so no fine-tune degenerates into repetition here.
- **GPU telemetry** (724 samples, 15 s): max 88.7 °C, mean 84.6 °C; power max 141.8 W, mean 98.2 W; software
  thermal slowdown in 84 % of samples (the driver holds about 86–87 °C by lowering clocks), hardware thermal
  slowdown 0 %, power cap 5 %.
- Pre-committed next step (prereg `outcomes`): decide between measuring with thinking on (rented GPU), other
  material, or our own controlled fine-tune (`PLAN.md` §11).

## 20. New M6 material, prior art, and the M6 Llama pilot (2026-11-09)

After the M6 pilot (§19.3: no trade-off in the Qwen3.5-4B coding fine-tunes with thinking off) the project looked for
ready-made material with a **published** trade-off, first in coding, then in any domain, and checked prior work on
repairing fine-tunes by editing weights. Five research passes (web, primary sources; key tables re-read where marked
[read]). Every number below is a third-party or vendor claim, not ours.

### 20.1 Candidate material [search; third-party numbers]
| pair (base → fine-tune) | size | published gain | published loss | why not chosen / status |
|---|---|---|---|---|
| **Llama-3.2-3B-Instruct → MergeBench `_math`** (SFT, DART-Math, 2 epochs) | 3.2B | GSM8K 72.6 → 80.6 | IFEval 67.3 → 53.0; MATH-500 −1.4; HE+ −1.2 | **chosen** (FeatCal arXiv 2605.13030 App. M Table 14 [read]) |
| same base → MergeBench `_coding` (Magicoder) | 3.2B | HE+ +5.5, MBPP+ +0.5 | IFEval −17.8, GSM8K −17.1, MATH −20.4 | gain small; second candidate (math chosen first) |
| Jan-v3-4B → Jan-code-4b (Qwen3 arch, Apache-2.0) | 4B | LCB v6 45.8 → 51.0 | not published | teacher undisclosed; damage unknown |
| Qwen2.5-{1.5,3,7}B-Instruct vs Coder-Instruct | 1.5–7.6B | HumanEval +4 … +10 | IFEval −12 … −14, MMLU-Pro −8 … −11 | siblings (Coder = 5.5T-token continued pretraining), not parent → child; 3B licence non-commercial |
| Qwen3.5-9B → XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B (MIT) | 9B | SWE Pro 32.0 → 44.6, TB 2.1 27.0 → 37.1 | not published | 18 GB bf16: needs a rented GPU; damage unknown |
| MiMo-7B Base → SFT → RL | 7–8B | LCB, MATH | none published | always thinks; not an instruct fine-tune |
| Qwen3.5-4B → PreciseCoder-4B (GDPO RL) | 4B | LCB 42.4 → 53.3 (thinking) | none | RL, likely little damage; trained on bugs made from LCB problems (contamination) |
| gemma-2-2b → Swallow-2b-pt (Japanese CPT) | 2.6B | JMMLU +7.3 | TriviaQA −11.7 | base models, few-shot; needs new graders |
| gemma-3-4b-it vs MedGemma-4b-it | 4B | MedQA +13.7 | MMLU-Pro −4.5 | siblings; gated, multimodal |
| OLMo 2/3 stages, Tülu 3, tmax | various | — | — | stages improve together; no code-vs-general trade-off published |

Excluded because trained on Claude outputs (stated on their cards): OmniCoder-9B, OxCoder-9B, armand0e/Qwen3.5-9B-Coder,
jica98 super-coder, ManniX MicroCoder, Qwopus (D42).

### 20.2 Prior work on weight-space repair of fine-tunes [search]
- **Not new** (do not claim): post-hoc weight-space repair of a fine-tune, data-free included (WiSE-FT, LiNeS,
  DG-Hard, Chat Vector arXiv 2310.04799, alignment-tax averaging 2309.06256, calibration merging 2510.17426);
  selective layer/component reversion or projection toward a reference (safety: RESTA 2402.11746, Safe LoRA
  2405.16833, SafeMERGE 2503.17239, NLSR 2412.12497, Antidote ICML 2025; capability: Model Tailor 2402.12048, which
  keeps ≤ 10 % of the fine-tuned weights chosen by salience/sensitivity); automated per-layer merge search (Sakana
  evolutionary merge 2403.13187, reinforced merging 2503.21272, EvoGM 2605.29295); an LLM agent editing weights
  directly (MIT "Sparks of Weight-Space Programming", §1; follow-up "Exploring Weight-Space Programming",
  wsp-scope.github.io, which itself reports dev gains that did not hold on unseen questions); an LLM agent choosing
  post-training pipeline actions (LaMDAgent 2505.21963).
- **Not found:** an LLM agent that repairs a fine-tune's forgetting relative to its base from a measured gain/damage
  map. Plausibly new: that combination, the head-to-head comparison with published data-free baselines, and the
  pre-registered evidence trail. The search cannot be complete.
- **Reviewer risk:** an agent result must beat a matched automatic search over the same per-component space (random
  search or CMA-ES with the same dev data and number of evaluations), or it can be explained as plain search.
  Added to the E4 design (`PLAN.md` §5.5).

### 20.3 Material checks (2026-11-09) [read / measured on CPU, not evidence]
- `meta-llama/Llama-3.2-3B-Instruct` is gated and the run environment (WSL) has no Hugging Face token. Its two weight
  shards have the same LFS SHA-256 as `unsloth/Llama-3.2-3B-Instruct` @ `006f5dcd` (HF API, `?blobs=true`), so the
  mirror is used; its config/tokenizer files carry unsloth's edits (eos in config.json, pad token), generation_config
  eos `[128001, 128008, 128009]` and sampling 0.6 / 0.9 as Meta's.
- MergeBench `_math` @ `5983110e`: config `_name_or_path` "llama3.2-3b-instruct_dartmath_2epoch"; embedding padded to
  128,320 rows (base 128,256); `tokenizer.json` identical to the mirror's; chat template identical.
  **DART-Math was generated from the GSM8K and MATH train questions**, so GSM8K dev items (train split) would
  measure partly memorized questions; the pilot uses half of the GSM8K test split instead (prereg `gsm8k_test_use`).
- Code changes: `weightwright/merge` accepts padded vocabulary rows on request (`allow_extra_vocab_rows`; merged over
  the base's rows, extra rows dropped, recorded); suite mode `llama32-instruct` (Meta sampling, max 4,096 tokens,
  fixed template date "26 Jul 2024"); `chat_prompt` drops the BOS token the Llama template writes when the
  tokenizer adds one (vLLM encodes prompts with special tokens; otherwise every prompt had two BOS tokens).
- CPU checks in WSL: both models fetched and pinned hashes verified; both build byte-identical prompts for all 1,394
  pilot items and the 160 smoke items (sha256 `f42a9d3b…`, `c4f7b8c6…`); one BOS; `ww merge plan` 28/28 layers,
  only difference the padded rows; a real WiSE-FT 0.5 merge took 18 s (peak RSS 14.9 GB, memory-mapped reads),
  output embedding 128,256 rows. 8 tensors came out equal to the base (unchanged by the fine-tune or by rounding).

### 20.4 M6 Llama pilot design (`prereg/M6-llama.yaml` v2, `ww exp m6-llama`)
Stage 1: base and math expert, eight samples per item (Meta sampling), GSM8K test half A (660), IFEval dev (270);
MMLU-Pro dev 300 and HumanEval+ 164 reported only. Gate: GSM8K gain ≥ 4 points and IFEval loss ≥ 5, each with the
95 % paired bootstrap interval above 0. Stage 2: WiSE-FT α 0.3/0.5/0.7, LiNeS γ 0.3/0.5; "hope" as in §19 (shares
≥ 0.5 each, 1 % quantile of their sum > 1). Operating characteristics (`scripts/m6_llama_oc.py 100`; SYNTHETIC,
NOT measured): at the published gap the gate passes in 100 % of simulated pilots; merges exactly on the line give
"hope" in 8 % (no_repair 20 %, undetermined 72 %), merges with share sum 1.3 in 97 %, 1.6 in 100 %. v1 had four
samples per item (on the line 6 / 3 / 91 %, sum 1.3 hope 77 %); to make the run give a clearer answer, v2 (eight
samples, never-run v1 replaced before any run) was chosen to sharpen the screen. A negative result
still reads mostly "undetermined": proving that simple merges do not help needs much more data. Dev smoke first (`ww exp m6-llama-smoke`: base,
fine-tune and one merge on 40 dev items per task; GSM8K from the train dev part, so the test stays closed).

### 20.5 Dev smoke [measured, dev, not evidence]
Run `20261109T094124Z-m6-llama-smoke-3036cb` (09:41–10:55Z, 74 min): base, math expert and WiSE-FT 0.5 each loaded
and answered all 4 × 40 dev items × 8 samples (320 rows per evaluation). The merge loaded with the base's files. The
run is marked `run_failed`: after the last evaluation, `report_lines` indexed the smoke's empty `stage1` (code bug,
the pilot path always has a gate). Fixed afterwards, with a report test for the smoke, stop and stage 2 paths. The
figures below were recomputed from the run's saved `outputs/*_graded.jsonl` and `events.log` with the fixed code
(scratch script, run directory untouched). The use of GSM8K test half A was approved before the pilot.

| model | GSM8K (train dev) | IFEval | MMLU-Pro | HumanEval+ | GSM8K no `\boxed{}` |
|---|---|---|---|---|---|
| base | 0.866 | 0.644 | 0.294 | 0.519 | 0.087 |
| math expert | 0.956 | 0.575 | 0.253 | 0.534 | 0.022 |
| WiSE-FT 0.5 | 0.966 | 0.572 | 0.287 | 0.522 | 0.003 |

- 40 items per task, so these are noisy (no intervals computed). The direction matches the published trade-off
  (GSM8K +9.0, IFEval −6.9 points). The GSM8K dev items are train questions that DART-Math was built from, so the
  gain there may be memorization. The pilot uses the test half.
- The answer format is not a problem: the fine-tune misses `\boxed{}` less often than the base. No prereg v3 needed.
- Cut at 4,096 tokens / loop detector: ≤ 1.3 % except MMLU-Pro (base 10.6 % / 7.2 %, expert 13.8 % / 18.1 %,
  merge 17.8 % / 13.8 %). MMLU-Pro is secondary, so this is reported, not acted on.
- Seconds per evaluation (engine start included): base 235 / 165 / 674 / 338, expert 150 / 133 / 973 / 420,
  merge 102 / 176 / 946 / 368 (GSM8K / IFEval / MMLU-Pro / HumanEval+). Scaled linearly to the pilot sizes
  (660 / 270 / 300 / 164 items) [est, slightly high because the engine start does not scale]: base 3.2 h, expert
  3.4 h, a merge about 3.2 h. Stage 1 about 6.6 h; with stage 2 (five merges) about 23 h in all.
- GPU: up to 87 °C under load, software thermal slowdown about a third of the time, no hardware slowdown.

### 20.6 M6 Llama pilot result [measured, Phase A]
Run `20261109T143739Z-m6-llama-ffca5d` (prereg `M6-llama` v2 @ `2e8d33f`, clean tree; 2026-11-09 14:37Z – 11-10
04:28Z, 13 h 50 min, exit 0). `ww verify`: ok, 439 files. In the proof pack. GSM8K test half A (660) opened as
pre-registered; half B and the IFEval sealed half stay closed. Numbers from the run's `report.md` / `results.json`.

| model | GSM8K (test A, strict) | IFEval dev | MMLU-Pro dev | HumanEval+ |
|---|---|---|---|---|
| base Llama-3.2-3B-Instruct | 0.713 | 0.686 | 0.384 | 0.528 |
| MergeBench math expert | 0.789 | 0.574 | 0.339 | 0.514 |
| WiSE-FT 0.3 | 0.808 | 0.664 | 0.379 | 0.535 |
| WiSE-FT 0.5 | 0.832 | 0.632 | 0.379 | 0.530 |
| WiSE-FT 0.7 | 0.824 | 0.618 | 0.349 | 0.526 |
| LiNeS 0.3 | 0.824 | 0.634 | 0.370 | 0.538 |
| LiNeS 0.5 | 0.821 | 0.620 | 0.357 | 0.529 |

- **Gate:** GSM8K gain +0.076 (95 % CI +0.056 … +0.096), IFEval loss +0.112 (+0.076 … +0.149): both pass;
  `qualifies`. Our measured gap is close to the published +8.0 / −14.3.
- **Stage 2** (kept = share of the GSM8K gain kept, recovered = share of the IFEval loss recovered; the straight line
  gives sum 1): WiSE-FT 0.3 kept 1.25 / recovered 0.81 (sum 2.06, bounds 1.77 … 2.50), WiSE-FT 0.5 1.57 / 0.52
  (2.09), WiSE-FT 0.7 1.47 / 0.40 (1.86), LiNeS 0.3 1.46 / 0.54 (2.00), LiNeS 0.5 1.42 / 0.42 (1.84). Every sum's
  lower bound is far above 1. "Hope" (both shares ≥ 0.5) for WiSE-FT 0.3, WiSE-FT 0.5 and LiNeS 0.3.
- **Outcome: `hope`.** Pre-committed next step (prereg): prereg the full repair comparison on this material
  (DG-Hard and other stronger baselines, a matched automatic search, the editor arm), final test on GSM8K half B
  and the IFEval sealed half.
- Every merge scores above the fine-tune on GSM8K (kept > 1) and above it on MMLU-Pro; HumanEval+ is flat (±1.2).
- Diagnostics: cut and loop shares are small except MMLU-Pro (merges 9–14 % cut, 8–12 % loops; base 6.8 / 4.8 %,
  fine-tune 8.7 / 13.0 %).
- GPU: 3,469 samples, max 89.9 °C, mean 85.4 °C, power max 140.3 W, mean 98.4 W; software thermal slowdown 93 % of
  samples, hardware slowdown 0 %.

**Exploratory check after the run (not pre-registered, not used in the decision; scratch scripts on the saved
outputs, run directory untouched):** the strict GSM8K grader counts an answer without `\boxed{}` as wrong. The base
misses `\boxed{}` in 13.3 % of samples, the fine-tune in 6.0 %, the merges in 1.1–3.4 %. 686 of the base's 704
"no answer" samples end normally (`stop`) with a complete worked solution and the result in plain text (read 4 at
random). Spread: 294 of 660 items have at least one such sample, none has all eight.
- Accuracy among answered samples (selection-biased, indicative only): base 0.823, fine-tune 0.840, merges
  0.833–0.843.
- A lenient grader (the `\boxed{}` content if present, else the last number in the text): base 0.800, fine-tune
  0.815, WiSE-FT 0.3 / 0.5 / 0.7 0.823 / 0.835 / 0.827, LiNeS 0.3 / 0.5 0.826 / 0.827.
- Reading: on our strict grader most of the fine-tune's GSM8K "gain" (+7.6) is answer-format compliance; under the
  lenient grader its gain is about +1.5 points, below the gate's 4-point minimum. The IFEval loss (−11.2) does not
  depend on this. The merges keep the format habit and recover most of the IFEval loss; under the lenient grader they
  are also 0.8–2.0 points above the fine-tune. The pre-registered outcome stays `hope`, but this material tests
  "keep a format habit, undo instruction-following damage" more than "keep a reasoning gain".
- Consequence for E4 on this material: WiSE-FT 0.3 already reaches IFEval 0.664 against the base's 0.686, so only
  about 2 points of damage are left for any stronger method or the editor to recover. To be decided before the E4
  prereg (headroom, a lenient secondary grader, or other material).

### 20.7 Editor exploration round 1: tools and setup [measured on CPU, dev]
Decision: before the full E4, an **editor exploration round** on this material. A new editor (an LLM, model
`claude-fable-5-2`, started fresh in its own workspace) reads where the fine-tune changed the weights and the pilot's
per-item results, first reviews the method and may propose a better one, then builds and evaluates candidates on the
dev items. Budget: **2 candidates**, then a stop to decide the next step. The best candidate later goes to a
pre-registered final on the held-out items (GSM8K test half B, IFEval sealed half) next to WiSE-FT 0.3 and 0.5. No
matched automatic search in this round, so a good result would read "the editor's edit beats the simple merges", not
"reasoning beats search".
- Tools (commit `daa9eb4`): `ww merge stats`, `ww merge run --method scales`, `ww repair eval|workspace|budget`
  (`DEVELOPMENT.md` M6 table). Checks: `{"default": 0.3}` gives byte-identical weights to the pilot's WiSE-FT 0.3; a
  dry run of the comparison on the pilot's own outputs (candidate = WiSE-FT 0.3) reproduces the pilot's shares (kept
  1.25, recovered 0.81). Paired 95 % intervals between two merges: about ±1–1.5 points on GSM8K, ±2–2.5 on IFEval.
- Task vector of the math expert (`ww merge stats`, 254 shared tensors, 4.3 min on CPU): the tied embedding holds
  56 % of ‖τ‖² (relative change 4.4 %); attention changed by 1.3 % and MLP by 1.6 % of their norms, norms by 0.03 %.
  Not given to the editor as a hint beyond the data files.
- Workspace `m6-llama-repair-1` (built at `00b640a`, clean tree; `.ww-workspace.json` holds file hashes and the
  budget).

### 20.8 Editor round 1, step 0: method review and two tools built on request [dev]
The editor (`claude-fable-5-2`, started fresh in the workspace) wrote `PROPOSAL.md` before building anything. Its
review, from the workspace data and CPU reads of the weights (its numbers, in its `NOTES.md`; not re-measured
independently except where marked):
- The per-tensor statistics do not localize anything: every block changed by 1.3–1.6 % of its norm. [re-measured,
  from `delta_stats.csv`: MLP relative change 1.3–1.8 % in all 28 blocks.]
- The paired noise between two merges is almost all sampling noise of the 8 samples per item, not item spread
  (IFEval 77–100 % of the variance of an item difference; GSM8K 52–100 %). [re-measured, same estimate from
  `per_item.csv`: binomial sampling variance p(1−p)/7 per item and model against the observed variance of item
  differences; WiSE-FT 0.5 − 0.3 on IFEval ±1.7 points.] More samples per item would narrow the intervals; not done
  in this round (time limit).
- 56 % of ‖τ‖² is in the tied embedding matrix and 84 % of that lies along one direction (effective rank 3.5),
  carried by tokens neither benchmark uses; the chat special tokens are among the most changed rows
  (`<|end_of_text|>` 17.6 % of its length; median row 3.2 %). The editor's inference (not verified): the expert was
  trained with another prompt format and end token.
- Its proposal: a forward-only probe to map gain and damage before spending candidates, and scales finer than a
  tensor. The proposal was approved with a time limit (3–4 h for the route); reading the project files was allowed,
  and "no training" was ruled to mean no fine-tuning (forward passes are allowed). Request file: `TOOL_REQUEST.md`
  in the workspace.

Built in response (tests: `tests/test_probe.py`):
- `ww repair probe` (`weightwright/repair/probe.py`, workspace script `probe.sh`): one model stays on the GPU; each
  variant (a scales spec) is set in memory, rewriting only tensors whose plan changed; fixed dev texts are scored
  (mean NLL per token of a target after the evaluation's own chat prompt, NLL of `<|eot_id|>`, probability of watched
  token ids). Variant weights are computed on CPU like `ww merge run` and equal the built candidate bit for bit
  (tested on the tiny model across a sequence of specs). Items outside the pilot's dev items are refused. A probe
  does not count against the candidate budget: it produces no answers and no accuracy. It is still selection on dev
  items, so nothing it shows is a claim.
- Scales rules may carry `top` (spectral split of a tensor's τ) and `rows` (row-wise scale), `weightwright/merge/
  fine.py`; recorded in `.ww-merge.json` (`fine_by_key`).
- GPU smoke (dirty tree, throwaway, 60 of the editor's texts, 8 variants; not evidence): 4,413
  tokens/s forward in bf16 (19,423 tokens per variant in 4.1–5.6 s), 7–9 s to rewrite all 254 tensors, 1–10 s for a
  single-tensor change (the 128,256 × 3,072 embedding with a rank-1 split: 9.7 s), model load 6 s; peak RSS 15.1 GB
  (memory-mapped checkpoints included), GPU max 86.5 °C. Returning to `{"default": 0}` reproduced the base's set
  means to four decimals. Direction check on that slice: the base scores its own passing IFEval answers better than
  the fine-tune does (NLL 0.338 vs 0.480 per token) and the fine-tune scores its own boxed endings better (0.162 vs
  1.184); WiSE-FT 0.5 lies between on both.

### 20.9 Editor round 1: result [measured, dev items, NOT evidence]
Workspace `m6-llama-repair-1`, editor `claude-fable-5-2`, tools at `e5a380e` (clean tree in every job). The
editor's route took 2 h 37 min from the tool request to the second candidate's result (06:41Z – 09:18Z; limit
3–4 h). Four probes (`probe/map1` … `map4` in the workspace: 153 variants, 74 min of GPU, 4,538–4,810
tokens/s, GPU max 89.0 °C) and two candidates (budget 2 of 2, 64 min of GPU; runs
`20261110T073602Z-m6-llama-candidate-99c4a0` and `20261110T084728Z-m6-llama-candidate-5ad8c7`, both `ww verify`
OK, phase dev). The held-out items stayed closed. Numbers from the runs' `report.md`; the editor's account is its
`REPORT.md` and `NOTES.md`.

| model | GSM8K strict | IFEval | GSM8K lenient | no `\boxed{}` |
|---|---|---|---|---|
| base | 71.3 | 68.6 | 79.9 | 13.3 % |
| fine-tune | 78.9 | 57.4 | 81.5 | 6.0 % |
| WiSE-FT 0.3 | 80.8 | 66.4 | 82.3 | 3.4 % |
| WiSE-FT 0.5 | 83.2 | 63.2 | 83.5 | 1.3 % |
| candidate 1 `mlp12-23-full` (base + τ in MLP 12–23, 36 tensors) | 81.4 | 68.0 | 81.8 | 1.6 % |
| candidate 2 `mlp08-attn04-upper` (MLP 12–23 at 0.8, attention 12–27 at 0.4) | 81.2 | 67.9 | 81.5 | 1.4 % |

Paired differences (points, 95 % bootstrap interval), candidate 1 / candidate 2:
- minus base: GSM8K +10.1 (+8.4 … +11.9) / +9.9 (+8.1 … +11.6); IFEval −0.6 (−2.3 … +1.0) / −0.6 (−2.4 … +1.1).
- minus WiSE-FT 0.5: GSM8K −1.8 (−3.0 … −0.6) / −2.0 (−3.2 … −0.9); IFEval +4.8 (+2.6 … +7.1) / +4.7 (+2.5 … +7.0).
- minus WiSE-FT 0.3: GSM8K +0.6 (−0.7 … +1.8) / +0.3 (−0.9 … +1.5); IFEval +1.6 (−0.1 … +3.3) / +1.5 (−0.2 … +3.3).
- shares: gain kept 1.33 / 1.30, loss recovered 0.95 / 0.94, sum 2.28 (2.02 … 2.64) / 2.24 (1.99 … 2.59); WiSE-FT
  0.3 had 2.06, WiSE-FT 0.5 2.09.

Reading (for and against):
- **The stated aim (GSM8K ≥ 83.2 and IFEval ≥ 68.6) was not reached.** IFEval is at the base's level within noise;
  GSM8K is below WiSE-FT 0.5 with an interval that excludes zero.
- **Against WiSE-FT 0.3, the best simple merge, neither difference excludes zero.** Both point estimates favour
  the candidates. WiSE-FT at α 0.1–0.2 was never measured, and the GSM8K gain saturates early along that line, so
  "the edit beats the simple line" is not shown. DG-Hard and a matched automatic search are also still missing.
- **The predictions written before each build held where the probe's read-outs had been checked:** IFEval
  (predicted 66–68 and 67–69, measured 68.0 and 67.9; the interval against WiSE-FT 0.5 excludes zero as predicted)
  and the boxed share (98–99 % predicted, 98.4 and 98.6 measured). The one prediction resting on an unchecked
  read-out failed: candidate 2 was to raise accuracy when boxed (editor's odds "about even"); it did not (82.3, the editor's
  figure from the run's outputs).
- What the editor reports about location (probe measurements, dev; its interpretation): the boxing habit sits in
  the MLPs of blocks 12–23 and there in the top singular directions of τ; the instruction-following damage sits
  mostly below block 12 (blocks 8–11 most); the embedding matrix (56 % of ‖τ‖²) is inert for both benchmarks. The
  1.6–2 points of accuracy when boxed that WiSE-FT 0.5 has over the candidates were not located; three forward-pass
  read-outs for arithmetic failed their checks. The editor's caution: WiSE-FT 0.5 was the best of five merges on
  these items, so part of that gap may be selection.
- Selection: the probe texts and the candidate evaluations use the same dev items, and two candidates were tried, so
  nothing here is a claim. The editor's choice for a final is candidate 1 (one rule).
- The project's own method review before the round (headroom about the size of the noise, no functional map
  in the first design) and the editor's independent review agreed; the probe replaced the first design's guesswork.
  The candidate the editor would have spent in the first design (base embedding in WiSE-FT 0.5) is shown by the
  probe to change nothing.

Open (not decided at this point): a pre-registered final for candidate 1 next to WiSE-FT 0.3 and 0.5; the missing
baselines first (WiSE-FT 0.1/0.2, WiSE-FT with blocks 0–11 at the base as the editor suggests, DG-Hard, matched
search); MMLU-Pro and HumanEval+ for candidate 1; more samples per item on IFEval (the noise is mostly sampling);
a generation-based probe for accuracy; or other material with a real capability gain (the strict GSM8K gain here is
mostly the `\boxed{}` habit, §20.6).

### 20.10 After round 1: generation probe on outside problems [dev]
Before deciding on further edits, two more measurements were asked of the editor (its tool request
`TOOL_REQUEST_2.md` in the workspace). One needs generated answers: the candidates' accuracy when boxed is about 1
point under the merges', and no forward-pass read-out for accuracy passed its check. Built: `ww repair genprobe`
(`weightwright/repair/genprobe.py`, workspace script `genprobe.sh`; tests `tests/test_genprobe.py`).
- Problem set: **SVAMP** (Patel et al., NAACL 2021), pinned as dataset `svamp` (`ChilleD/SVAMP` @ `5e0bf1e5`, 700 +
  300 = 1,000 problems, MIT on the card and upstream). Chosen because GSM8K train and MATH train are sources of the
  fine-tune's training data (§20.3), the dev items are what the candidate budget controls, and the held-out items
  are closed. SVAMP varies ASDiv-A and MAWPS seed problems. `ww data overlap`: 0 identical questions with GSM8K
  train (7,473) and with GSM8K test (1,319). Question = Body + " " + Question; all 1,000 answers are whole numbers.
  Types: subtraction 531, addition 195, division 166, multiplication 108.
- GPU smoke (dirty tree, 80 problems × 2 samples, base and WiSE-FT 0.5; run
  `20261110T102711Z-m6-llama-genprobe-0a472f`, `ww verify` OK; not evidence, 160 answers per variant): base strict
  87.5 / lenient 92.5, boxed share 90.0 %, accuracy when boxed 97.2 %, mean 139 tokens; WiSE-FT 0.5 strict 85.6 /
  lenient 86.9, boxed 95.6 %, accuracy when boxed 89.5 %, cut 4.4 %, loop 3.8 %, mean 322 tokens. Paired difference
  WiSE-FT 0.5 − base: strict −1.9 (−7.5 … +3.8), lenient −5.6 (−10.6 … −1.2). Two things to keep in mind when the
  full run is read: the base is near the ceiling on these easier problems, and the merge runs on (cut and loop
  shares) here, unlike on GSM8K. Time: 98 s and 189 s per variant at this size, of which roughly 80–90 s is build
  plus engine start; peak RSS 14.3 GB (the merge).
- **Editor's run** `20261110T103421Z-m6-llama-genprobe-2517af` (tools at `d6123ee`, clean tree, `ww verify` OK;
  1,000 problems × 2 samples, 38 min, GPU max 89.0 °C) [measured, dev, not evidence]:

  | variant | strict | lenient | boxed share | accuracy when boxed | cut | loop | mean tokens |
  |---|---|---|---|---|---|---|---|
  | base | 80.9 | 85.3 | 90.8 | 89.0 | 0.7 | 0.7 | 172 |
  | WiSE-FT 0.3 | 86.2 | 87.0 | 97.0 | 89.0 | 1.4 | 1.1 | 204 |
  | WiSE-FT 0.5 | 86.3 | 86.5 | 97.5 | 88.6 | 2.2 | 1.5 | 241 |
  | candidate 1 `mlp12-23-full` | 86.7 | 87.0 | 97.7 | 88.7 | 1.5 | 1.2 | 205 |

  Paired differences (points, 95 % interval): candidate 1 − WiSE-FT 0.5 strict +0.4 (−1.0 … +1.8), lenient +0.5
  (−0.9 … +1.9); candidate 1 − WiSE-FT 0.3 strict +0.4 (−0.9 … +1.8), lenient +0.1 (−1.3 … +1.5); candidate 1 −
  base strict +5.8 (+4.1 … +7.5), lenient +1.7 (+0.2 … +3.2); WiSE-FT 0.5 − base strict +5.4 (+3.6 … +7.2),
  lenient +1.2 (−0.4 … +2.8).
  Reading: on these outside problems the accuracy when boxed is the same for all four models
  (88.6–89.0), so the strict gain is the boxed share; candidate 1 is not behind the merges here, unlike on GSM8K
  half A (−1.8 against WiSE-FT 0.5, where WiSE-FT 0.5 had been the best of five merges on the same items). The two
  signs of the 80-problem smoke did not hold at full size (the base is not at the ceiling; WiSE-FT 0.5 is not below
  the base). Limit: SVAMP is easier than GSM8K (one- and two-step problems), so this does not settle whether the
  fine-tune adds accuracy on GSM8K-level problems. The editor's fifth probe (`probe/map5`, forward-only) ran before
  this tool was built; its reading is in the editor's `NOTES.md`.

### 20.11 Closing of the Llama material (gate 1): side effects and the pre-registered final

**Decision behind it** [project decision, recorded in §1 of the closing plan the editor wrote before any held-out
run]: a three-gate path. Gate 1 closes this material with a pre-registered final on the held-out items; gate 2
repeats the workflow on a small model whose fine-tune gain is a real skill; gate 3 (cloud GPUs, a large model) only
if 1 and 2 are positive. The editor wrote the closing plan (scope, a control recipe, the criteria P1–P3, its
expectations) before any held-out run; the tools were built from it without changing its content.

**Tools** [built; tests on Windows and WSL]:
- `ww repair side-effects` (commit `841f24b`): candidate 1 on the pilot's secondary tasks (MMLU-Pro dev 300,
  HumanEval+ 164, eight samples, the pilot's settings), paired with the pilot's seven models; side-effect guard =
  flag when the whole 95 % interval of candidate minus base is below −2.0 points. Outside the candidate budget
  (nothing is selected with it).
- `prereg/M6-llama-final.yaml` v1 and `ww exp m6-llama-final` (`weightwright/experiments/m6_llama_final.py`): six
  models (candidate 1 `mlp12-23-full`, base, WiSE-FT 0.5, WiSE-FT 0.3, the control recipe `wise05-blocks12-27`,
  fine-tune, in this order) on GSM8K test half B (659 items, 8 samples) and the IFEval sealed half (271 prompts, 16
  samples); paired bootstrap over items as in the pilot (10,000 draws, seed 20261110).
  - P1: IFEval, candidate 1 − WiSE-FT 0.5 above zero with a 95 % interval that excludes zero. P2: IFEval, candidate
    1 − base, lower end ≥ −3.0 points. P3: GSM8K strict, candidate 1 − base above zero with an interval that
    excludes zero, and candidate 1 − WiSE-FT 0.3 with lower end ≥ −2.0 points. Outcome `positive` if all hold,
    `negative` if P1 or the first half of P3 fails, else `mixed`.
  - The control recipe is WiSE-FT 0.5 with blocks 0–11 and the MLPs of blocks 24–27 left at the base (the editor's
    probe variant `hole0.5-4to11` of map2 has the same scales); it never answered an item before the final. It is a
    pre-specified comparator, not the matched automatic search of `PLAN.md` §5.
  - Before generation the runner re-hashes every model's files against its record: the candidate must be the model
    of dev run `20261110T073602Z-m6-llama-candidate-99c4a0` (record and weight hashes pinned in the prereg), the
    two merges must be the pilot's own folders (files and record hash as recorded in the pilot run, which is
    verified first), the control is built from the pre-registered spec. All six must build identical prompts.
  - A stopped run is left open and continued by the same command (finished evaluations are read back, a
    half-finished generation continues, job files stay identical); once finished, the final refuses to run again.
- What the final cannot show (also in the prereg): that reasoning beats a search with the same budget (no such
  arm, no DG-Hard arm), or a gain in skill (the strict GSM8K gain is mostly the `\boxed{}` habit, §20.6, §20.10).

**Checks before the run** [read / computed on CPU]:
- No run in `<data_dir>/runs` has an opening event for the IFEval sealed half (the only `sealed_split_opened`
  events are the GSM8K test split, by the pilot and the two candidate runs, which used half A). Half B and half A
  are disjoint and together are the test split (test).
- The final's analysis code, run on the existing dev data (pilot outputs and the two candidate runs; candidate 2
  standing in for the control; IFEval at eight samples), reproduces the dev numbers of §20.9: candidate 1 81.4 /
  68.0, candidate 1 − WiSE-FT 0.5 on IFEval +4.8 (+2.6 … +7.0), shares 1.33 / 0.95. This is a check of the code on
  old data, not a new measurement.
- Time estimates from the pilot's own timings [est]: side effects about 1.5 h (MMLU-Pro 54–85 min per model,
  HumanEval+ about 11); final about 5 h (GSM8K 18–21 min per model, fine-tune 37; IFEval 13 min at eight samples,
  so about 22–26 at sixteen).

**Dev smoke of the final's runner** [measured, dev, not evidence]: run
`20261110T132140Z-m6-llama-final-smoke-c0c5f2` (tools `491376a`, clean tree, `ww verify` OK, 7 min). All six
models verified; the control recipe was built there (254 tensors merged; rule 1 took 108 tensors, rule 2 took 12,
134 at the default 0.5) and answered nothing; candidate 1 and the base answered 16 dev items per task with 8 / 16
samples; the reuse of finished evaluations was exercised.

**Part A, side effects of candidate 1** [measured, dev items, NOT evidence]: run
`20261110T115400Z-m6-llama-side-effects-09f833` (tools `841f24b`, clean tree, `ww verify` OK; 87 min, GPU max
89.0 °C). Accuracy in %, per-item mean of eight samples; differences in points with paired 95 % bootstrap intervals.

| model | MMLU-Pro dev (300) | HumanEval+ (164) |
|---|---|---|
| base | 38.4 | 52.8 |
| fine-tune | 33.9 | 51.4 |
| WiSE-FT 0.3 | 37.9 | 53.5 |
| WiSE-FT 0.5 | 37.9 | 53.0 |
| candidate 1 `mlp12-23-full` | 38.5 | 54.0 |

Candidate 1 − base: MMLU-Pro +0.1 (−2.0 … +2.1), HumanEval+ +1.2 (−1.3 … +3.9); side-effect guard (whole interval
below −2.0): **no flag** on either task. Candidate 1 − WiSE-FT 0.5: +0.6 (−1.4 … +2.6) and +1.1 (−1.3 … +3.5);
candidate 1 − fine-tune on MMLU-Pro: +4.6 (+2.1 … +7.0). Diagnostics of candidate 1 on MMLU-Pro: 12.2 % of
answers cut at the token limit, loop detector 8.2 %, mean 887 tokens. (The references are the pilot's own answers
on the same items and seeds.)

**The final** [measured, Phase A]: run `20261110T133041Z-m6-llama-final-e4b98e` (prereg `M6-llama-final` v1 locked
at commit `3165b40`, tools `491376a`, clean tree, one attempt, 13:30–18:38Z, `ww verify` OK, proof pack; GPU max
89.6 °C, mean 86.2 °C, the driver's software thermal slowdown active in 96 % of the samples, no hardware slowdown).
GSM8K test half B (659 items × 8 samples), IFEval sealed half (271 prompts × 16 samples).

**Outcome: `positive`** (P1, P2 and P3 hold).
- P1, IFEval, candidate 1 − WiSE-FT 0.5: **+4.7 (+2.8 … +6.6)**: holds.
- P2, IFEval, candidate 1 − base: **−0.8 (−2.2 … +0.5)**, lower end ≥ −3.0: holds.
- P3, GSM8K strict, candidate 1 − base: **+11.4 (+9.7 … +13.1)**; candidate 1 − WiSE-FT 0.3: **+1.6 (+0.4 … +2.7)**,
  lower end ≥ −2.0: holds.
- Original aim (information): GSM8K 80.7 against WiSE-FT 0.5's 81.7, IFEval 69.3 against the base's 70.1:
  **not reached** on either side as point values.

| model | GSM8K strict | GSM8K lenient | IFEval | boxed share | accuracy when boxed |
|---|---|---|---|---|---|
| candidate 1 `mlp12-23-full` | 80.7 | 81.3 | 69.3 | 97.7 | 82.6 |
| base | 69.3 | 77.9 | 70.1 | 84.8 | 81.7 |
| WiSE-FT 0.5 | 81.7 | 81.9 | 64.6 | 98.3 | 83.2 |
| WiSE-FT 0.3 | 79.1 | 80.7 | 66.9 | 95.1 | 83.2 |
| control `wise05-blocks12-27` | 80.1 | 81.2 | 68.1 | 96.6 | 82.9 |
| fine-tune | 78.9 | 82.2 | 57.0 | 93.9 | 84.0 |

Candidate 1 minus each model (points, paired 95 % interval):

| reference | GSM8K strict | GSM8K lenient | IFEval |
|---|---|---|---|
| base | +11.4 (+9.7 … +13.1) | +3.4 (+2.1 … +4.8) | −0.8 (−2.2 … +0.5) |
| WiSE-FT 0.5 | −1.0 (−2.1 … +0.0) | −0.6 (−1.7 … +0.4) | +4.7 (+2.8 … +6.6) |
| WiSE-FT 0.3 | +1.6 (+0.4 … +2.7) | +0.6 (−0.4 … +1.7) | +2.3 (+1.0 … +3.8) |
| control | +0.6 (−0.4 … +1.5) | +0.1 (−0.9 … +1.0) | +1.2 (+0.0 … +2.4) |
| fine-tune | +1.7 (+0.3 … +3.1) | −0.9 (−2.2 … +0.4) | +12.2 (+9.4 … +15.1) |

Shares (gain kept / loss recovered / sum, 95 % intervals): candidate 1 1.18 (1.03 … 1.37) / 0.94 (0.84 … 1.04) /
2.12 (1.94 … 2.33); WiSE-FT 0.3 1.02 / 0.76 / 1.78 (1.61 … 1.99); WiSE-FT 0.5 1.29 / 0.58 / 1.86 (1.68 … 2.10).
Cut and loop shares are 0.2–1.3 % for every model except the fine-tune (GSM8K 2.0 / 1.7 %, IFEval 1.5 / 2.0 %).
The instruction-type table is in the run's `report.md`. Time: 5 h 8 min; 18–26 min per GSM8K evaluation (fine-tune
36), 29–33 min per IFEval evaluation at sixteen samples (fine-tune 36).

Reading (the editor's own reading is in its `REPORT.md`):
- **What holds.** On items that no run had used, the pre-registered criteria hold with room: candidate 1 is
  clearly above WiSE-FT 0.5 on IFEval, not distinguishable from the base there, and clearly above the base on
  GSM8K strict. Against WiSE-FT 0.3 it is ahead on both tasks with intervals that exclude zero (+1.6 and +2.3),
  which the dev items had not shown (§20.9). The editor's written expectations held: all three criteria; about one
  point below WiSE-FT 0.5 on GSM8K strict (−1.0); the control a little weaker on boxing (96.6 % against 97.7 %).
  No side effect was flagged on MMLU-Pro or HumanEval+.
- **What does not.** The original aim is not reached: candidate 1 is 1.0 point below WiSE-FT 0.5 on GSM8K strict
  (interval −2.1 … +0.0) and 0.8 below the base on IFEval (inside the noise). It is a different trade-off from
  WiSE-FT 0.5 (4.7 IFEval points for about one GSM8K point), not a model that is better on both sides.
- **How much the fine choice adds.** The pre-specified control (WiSE-FT 0.5 with blocks 0–11 and the MLPs of
  blocks 24–27 at the base) is close: candidate 1 − control is +0.6 (−0.4 … +1.5) on GSM8K strict and +1.2
  (+0.0 … +2.4) on IFEval. Both recipes come from the editor's probe map, so this says that the map carries most
  of the result and the exact choice of tensors little; it says nothing about a search, because no automatic-search
  or DG-Hard arm was run.
- **What the gain is.** Still mostly the answer format: the base boxes 84.8 % of its answers, candidate 1 97.7 %;
  accuracy when boxed is 81.7–84.0 for all six models. The lenient grader gives candidate 1 − base +3.4
  (+2.1 … +4.8) here, larger than on half A (+1.9), and the fine-tune itself is 4.3 points above the base on
  lenient (82.2 against 77.9), so a part of the gain on these items is not format. Of those 4.3 lenient
  points WiSE-FT 0.5 keeps 4.0, candidate 1 3.4, the control 3.3 and WiSE-FT 0.3 2.8 (point values; no intervals
  were computed for these).
- **Limits.** One material, one pair of models, one final. Secondary comparisons are not corrected for their
  number. IFEval was run at sixteen samples here and eight on dev, so intervals are not comparable in width.

**Record of the round** [stored, dev]: run `20261110T210457Z-m6-llama-repair-record-7efa91` (`ww repair close`): the
editor's full transcript, its working and memory folders, every file of the workspace `m6-llama-repair-1` (brief,
proposal, notes, report, closing plan, gate-2 proposal, tool requests, candidates, probe and generation-probe
inputs and results, scripts), and the list of the round's runs (two candidates, two generation probes, the
side-effect run; related: the final and its smoke). `ww verify` OK.

## 21. Gate 2, block 1 on the second material (2026-11-11)

The plan for the overnight runs was fixed one question at a time before any run (the decisions are quoted in
`prereg/M6-gate2-llama-coding.yaml`): first the MergeBench coding expert of Llama-3.2-3B-Instruct; if it does not
pass the gate, the MergeBench experts of gemma-2-2b-it; the gate is the editor's proposal (gain and damage with 95 %
paired intervals above zero, damage at least 3 IFEval points); sixteen samples per item; the runs go unattended (no
new GPU job after 12:00 local time, at most three attempts per run, prompts and graders are not adapted to a model
with a format problem).

### 21.1 Material checks, Llama coding expert [read / measured on CPU, not evidence]
- `MergeBench/Llama-3.2-3B-Instruct_coding` @ `37c0e79d`: not gated; card is the empty template (Llama 3.2 terms
  as a derivative); config `_name_or_path` "MergeBench-Llama-3B/llama-3.2-3b-it_Magicoder-Evol-Instruct-110K_2epoch";
  vocabulary 128,256 rows (no padded rows, unlike the math expert); `tokenizer.json` identical to the base's;
  generation_config eos 128009 only. Pinned by the LFS SHA-256 of both weight shards (registry). Whether
  Magicoder-Evol-Instruct overlaps HumanEval or MBPP was not checked.
- `ww merge plan`: 254 shared tensors, 28/28 layers, no problem. Base and expert build byte-identical prompts for
  all 541 items (sha256 `02153bf8…`); chat templates identical.
- Third-party numbers for this expert (§20.1): HumanEval+ +5.5, MBPP+ +0.5, IFEval −17.8. Weighted by our item
  counts the published coding gain is about +2 points pooled, which the prereg expects to be hard to see
  (`gate.expectation`, an estimate written before the run).

### 21.2 Design (`prereg/M6-gate2-llama-coding.yaml` v1, `ww exp m6-gate2-llama-coding`, `experiments/m6_gate2.py`)
Stage 1: base and expert, sixteen samples per item, Meta's sampling; HumanEval+ half A (82 of 164) and MBPP+ half A
(189 of 378), cut by hash order (seed `m6-gate2-v1`; half B is not read and is kept for a final), IFEval dev
(270). Gain = pooled coding accuracy (271 items, item-weighted), expert − base; damage = IFEval, base − expert.
The expert qualifies when both 95 % paired bootstrap intervals are above zero and the damage is at least 3
points; outcomes `measurable` / `not_measurable`. Stage 2 (only after `measurable`; reported, no decision):
WiSE-FT 0.3 and 0.5. A stopped run continues with the same command (finished evaluations are reused).

### 21.3 Dev smoke [measured, dev, not evidence]
Run `20261110T215212Z-m6-gate2-llama-coding-smoke-abf284` (`ww verify` OK): base, expert and a WiSE-FT 0.5 merge
on 24 of the run's dev items per task, sixteen samples. Everything loaded, built identical prompts and was graded.
- No format problem: answers without a code fence 0.0–0.5 %, answers cut at 4,096 tokens 0–1 %, loop detector
  0–0.3 %. Mean answer length: base 337 / 389 / 273 tokens (IFEval / HumanEval+ / MBPP+), expert 231 / 232 / 210.
- Accuracy on these 24 items per task is not a result (base 0.72 / 0.54 / 0.42, expert 0.62 / 0.44 / 0.48).
- Time: engine start 22–33 s; generation 720–1,270 tokens/s; EvalPlus grading 22–24 s per sample slot whatever
  the number of answered items (every slot evaluates the whole release file), so about 6–6.5 min per coding
  evaluation at sixteen samples, on the CPU, with the GPU idle. GPU up to 88.8 °C, software thermal slowdown in
  16 % of the samples, no hardware slowdown.
- Estimate for the run [est]: base about 75 min, expert about 60 min, so stage 1 about 2.1–2.4 h; each merge
  about 65 min, so about 4.3–4.8 h if stage 2 runs.

### 21.4 Result of block 1 on the Llama coding expert [Phase A, measured]
Run `20261110T224254Z-m6-gate2-llama-coding-10f502` (prereg `M6-gate2-llama-coding` v1 @ `496fee7`, one attempt,
`ww verify` OK, in `proof/`). **Outcome `not_measurable`: the coding gain is not clearly above zero.**

| model | IFEval dev (270) | HumanEval+ half A (82) | MBPP+ half A (189) | pooled coding (271) |
|---|---|---|---|---|
| base | 68.4 | 54.4 | 53.0 | 53.5 |
| coding expert | 50.5 | 53.6 | 55.5 | 54.9 |
| expert − base (paired 95 %) | −17.9 (−21.8 … −14.1) | −0.8 (−6.2 … +4.4) | +2.5 (−1.7 … +6.6) | **+1.5 (−1.8 … +4.8)** |

Accuracy in %, per-item mean of sixteen samples; an answer counts when it passes the base and the plus tests.
- Gate: gain +1.5 points, interval includes zero (`gain_not_clear`); damage 17.9 points, clear and far above the
  3-point minimum. The expert does not qualify, stage 2 did not run.
- Against the published numbers (§20.1, third-party): the IFEval damage reproduces (−17.9 here, −17.8 published);
  the HumanEval+ gain does not (−0.8 here on half the problems, +5.5 published); MBPP+ is +2.5 here (+0.5
  published), not clear. With 271 items the gain's interval is ±3.3 points wide, as the prereg expected, so a
  true pooled gain of up to about 5 points is not excluded, and neither is zero or a small loss.
- Not a format effect: answers without a code fence 0.0–0.2 %, cut answers 0–0.4 % for both models; on the base
  tests alone the two models are equal (HumanEval+ 58.2 / 58.0, MBPP+ 65.1 / 65.1). The expert writes shorter
  answers (IFEval 259 against 367 tokens, HumanEval+ 229 against 383, MBPP+ 175 against 244).
- The base's IFEval (68.4 at sixteen samples) agrees with the first material's pilot (68.6 at eight).
- Time: 99 min for six evaluations (base 55, expert 44). GPU max 89.4 °C, software thermal slowdown in 63 % of
  the samples, no hardware slowdown.
- What it means: this fine-tune damages instruction following and gives no measurable coding benefit on these
  two benchmarks, so there is no gain to keep and it cannot test whether a repair preserves a real skill. By
  the prereg's pre-committed next step, the Gemma experts are measured next (§21.5).

### 21.5 Gemma material: checks and design [read / measured on CPU, not evidence]
Prepared in a separate git worktree while the Llama run was in progress (the repository itself stayed untouched),
merged afterwards.
- **Base.** `google/gemma-2-2b-it` @ `299a8560` is gated and the run environment (WSL) has no Hugging Face token. A
  mirror was accepted on condition that its weight hashes equal Google's. A search of 88 repositories found
  `Efficient-Large-Model/gemma-2-2b-it` @ `569d9809` (not gated): both weight shards, `tokenizer.json` and
  `tokenizer.model` have Google's LFS SHA-256 (Hugging Face API `?blobs=true`). `unsloth/gemma-2-2b-it` does NOT
  match. The mirror also holds a single-file copy of the weights (5.2 GB), which is not downloaded (registry field
  `ignore`). Licence: Gemma Terms of Use, accepted for this research (2026-11-11).
- **Experts.** `MergeBench/gemma-2-2b-it_coding` @ `945af345` (Magicoder-Evol-Instruct-110K, 2 epochs) and
  `MergeBench/gemma-2-2b-it_math` @ `04efe296` (DART-Math, 2 epochs), from their configs' `_name_or_path`; cards
  are the empty template; not gated. Their published per-task numbers were not read, so the Gemma run is not a
  re-measurement of a stated trade-off.
- **CPU checks.** `ww merge plan` for both pairs: 288 shared tensors, 26/26 layers, no problem. The experts ship a
  `tokenizer.json` serialized differently from Google's (34 MB against 17.5 MB): all three models build identical
  prompts (sha256 `1b351192…`) and encode them to identical token ids (`0973010b…`) for all 1,201 items; chat
  templates identical. generation_config eos: base `[1, 107]`, math expert `[1, 107]`, coding expert `1` only.
- **Mode `gemma2-it`** (`bench/tasks.py`): gemma-2-2b-it ships no sampling values, so the run uses the Llama
  material's (temperature 0.6, top_p 0.9; our choice, fixed in the prereg) with sixteen samples; every model stops
  at `<eos>` (1) and `<end_of_turn>` (107), because a per-model rule would let the coding expert run on after each
  answer. max_tokens 4,096.
- **Design** (`prereg/M6-gate2-gemma.yaml` v1, `ww exp m6-gate2-gemma`): the base answers IFEval dev, HumanEval+
  half A, MBPP+ half A and GSM8K test half A (the first material's 660 items); the coding expert answers IFEval
  and the two coding tasks, the math expert IFEval and GSM8K. Same gate per expert; the coding expert is selected
  if it qualifies, else the math expert; for the math expert the lenient GSM8K gain is reported next to the strict
  one. Stage 2 for the selected expert: WiSE-FT 0.3 and 0.5.

### 21.6 Gemma dev smoke [measured, dev, not evidence]
Run `20261111T002449Z-m6-gate2-gemma-smoke-a25ad3`: base, both experts and a WiSE-FT 0.5 merge of the coding
expert on 24 dev items per task (GSM8K from the train dev part, so the test split stayed closed), sixteen
samples. Everything loaded in vLLM, built identical prompts and token ids, and was graded; the merge (26 layers)
was built and answered.
- Stopping: with the mode's two stop ids every model ends its answers (finish `stop` in 98–100 % of the answers
  of the base and the coding expert; no turn marker in any answer text).
- **Format, math expert on IFEval:** 13.0 % of its answers run to the 4,096-token limit (loop detector 9.4 %,
  mean length 815 tokens against 288 for the base). By the rule fixed before the runs, nothing is adapted; the
  share is reported in the run. It makes that evaluation slow.
- **Format, GSM8K:** the base writes no boxed answer in 52.6 % of its answers (math expert 16.7 %); on these 24
  train items the base scores 0.35 strict and 0.73 lenient, the math expert 0.77 and 0.89. So a strict GSM8K
  gain of the math expert would be largely the boxing habit, as on the first material; the run reports the
  lenient gain next to the strict one (prereg `math_caveat`). 24 items: not a result.
- Time: 64 min for ten evaluations. Estimate for the run [est]: base about 2 h (GSM8K alone about 50 min), coding
  expert about 1 h, math expert 2–2.7 h (its long IFEval answers), so stage 1 about 5–5.6 h; stage 2 about 2 h
  for the coding expert or 3.5–5 h for the math expert. This is longer than the 5–6 h estimated before the night;
  the run is one job, started before 12:00.

### 21.7 Result of block 1 on the Gemma experts [Phase A, measured]
Run `20261111T012922Z-m6-gate2-gemma-72f0fc` (prereg `M6-gate2-gemma` v1 @ `acf28b5`, one attempt, `ww verify`
OK, in `proof/`). **Outcome `measurable`; selected expert: math** (the coding expert does not qualify).

Accuracy in %, per-item mean of sixteen samples; differences in points with paired 95 % bootstrap intervals.

| model | IFEval dev (270) | HumanEval+ A (82) | MBPP+ A (189) | GSM8K strict (660) | GSM8K lenient |
|---|---|---|---|---|---|
| base gemma-2-2b-it | 54.7 | 40.4 | 42.9 | 39.3 | 66.4 |
| coding expert | 45.3 | 47.1 | 39.1 | – | – |
| math expert | 47.5 | – | – | 63.2 | 72.1 |
| WiSE-FT 0.3 (math) | 53.5 | – | – | 53.9 | 69.3 |
| WiSE-FT 0.5 (math) | 53.3 | – | – | 67.0 | 70.2 |

**Stage 1 (the gate).**
- Coding expert: pooled coding gain −0.6 (−4.5 … +3.3), not clear (HumanEval+ +6.7 (−0.6 … +14.3), MBPP+ −3.8
  (−8.3 … +0.7)); IFEval damage 9.4 (6.0 … 12.9). Does not qualify (`gain_not_clear`).
- Math expert: GSM8K strict gain +23.8 (+21.2 … +26.3); IFEval damage 7.2 (4.1 … 10.4). Qualifies.
- **How much of the math gain is format:** with the lenient grader the gain is +5.7 (+3.7 … +7.7). The base
  writes no boxed answer in 44.5 % of its GSM8K answers, the expert in 15.4 %. So about three quarters of the
  strict gain is the habit of boxing the answer, as on the first material (§20.6); here the remaining lenient
  gain is larger than there (+5.7 against +1.5 on Llama's half A) and clearly above zero.
- **A part of the math expert's IFEval damage is run-on answers:** 14.7 % of its IFEval answers reach the
  4,096-token limit (loop detector 13.3 %; base 1.4 %), mean length 912 tokens against 359.

**Stage 2 (reported, no decision): plain merges of the math expert.**

| merge | GSM8K − base | GSM8K − expert | IFEval − base | IFEval − expert | gain kept | loss recovered |
|---|---|---|---|---|---|---|
| WiSE-FT 0.3 | +14.5 (+12.5 … +16.5) | −9.3 (−11.3 … −7.4) | −1.2 (−2.5 … +0.1) | +6.0 (+3.1 … +9.0) | 0.61 (0.55 … 0.67) | 0.84 (0.65 … 1.02) |
| WiSE-FT 0.5 | +27.7 (+25.2 … +30.1) | +3.9 (+2.3 … +5.4) | −1.4 (−3.2 … +0.3) | +5.8 (+3.2 … +8.5) | 1.16 (1.10 … 1.24) | 0.81 (0.61 … 1.05) |

- **WiSE-FT 0.5 is above the expert on strict GSM8K (+3.9) and within about 1.4 points of the base on IFEval**
  (interval includes zero). It boxes its answer more often than the expert itself (no box in 6.7 % of answers
  against 15.4 %), and the run-on IFEval answers are gone (cut share 2.0 %, WiSE-FT 0.3 1.7 %).
- Lenient GSM8K (point values, no intervals computed): base 66.4, WiSE-FT 0.3 69.3, WiSE-FT 0.5 70.2, expert 72.1:
  WiSE-FT 0.5 keeps 3.8 of the 5.7 lenient points.
- **Headroom for a repair above the plain merge is small on this material:** about 1.4 IFEval points to the base
  and about 1.9 lenient GSM8K points to the expert, both of the size of the noise at these item counts (±1.3 to
  ±1.8 IFEval points for a merge against the base here). On strict GSM8K there is nothing to gain: the plain merge
  already beats the expert.
- Time: 7 h 21 min by the event times (stage 1 5 h 08 min, of which the math expert's two evaluations 3 h; stage 2
  2 h 12 min). The per-evaluation seconds in the report come from the monotonic clock and add up to about 4 % more
  than the wall-clock differences in WSL. GPU max 89.8 °C (mean 84.5), software thermal slowdown in 90 % of the
  samples, no hardware slowdown.

### 21.8 What block 1 says about the second material [reading]
- **Neither coding expert shows a coding gain on our graders** (Llama +1.5 (−1.8 … +4.8), Gemma −0.6
  (−4.5 … +3.3); 271 items each, sixteen samples). Both damage IFEval clearly (17.9 and 9.4 points). So the
  question set for gate 2, whether a repair keeps a gain that is a real skill graded by tests, cannot
  be asked on the MergeBench coding experts at this size. Not excluded: a gain of up to about 3–5 points that
  271 items cannot resolve; using the held-out halves as well would narrow the interval by about 30 % and spend
  the final's items.
- **The only qualifying expert is again a math expert whose strict gain is mostly format**, and on it the plain
  WiSE-FT 0.5 merge already gives more strict GSM8K than the expert with IFEval near the base. For a repair
  round this is weaker material than the first one was (there WiSE-FT 0.5 lost 4.8 IFEval points against the
  editor's candidate on dev).
- Across this project these are the third and fourth coding fine-tunes whose coding benefit did not show on our
  graders (after the two Qwen3.5-4B fine-tunes of §19.3, which are not MergeBench models), and the second math
  expert whose strict benefit is mostly the boxed answer. All of this rests on small models (2–4B) and on our
  prompts and sampling.
- Limits: one run per material; dev items only; the two Gemma experts were tested with the same thresholds and
  no correction for two tries; Gemma's sampling values are our choice (the model ships none).

### 21.9 Where the GSM8K scores come from, and the ceiling [exploratory, from saved answers, not pre-registered]
Two questions: why does an edited model score above the fine-tune, and could weight editing take GSM8K above
90 %? Computed on 2026-11-11 from the saved answers of the two runs (`scripts/m6_gsm8k_vote.py`; nothing was
generated; no intervals were computed; the `mean` columns reproduce the reported accuracies). `vote` = the most
frequent answer among an item's samples is correct; `any` = at least one sample is correct; `all` = every sample
is correct. Percent of items.

Llama, held-out half B (659 items, 8 samples), run `20261110T133041Z-m6-llama-final-e4b98e`:

| model | strict mean | strict vote | strict any | strict all | lenient mean | lenient vote | lenient any | lenient all |
|---|---|---|---|---|---|---|---|---|
| base | 69.3 | 85.0 | 93.0 | 37.0 | 77.9 | 83.9 | 93.9 | 54.2 |
| fine-tune | 78.9 | 88.5 | 94.1 | 49.5 | 82.2 | 88.3 | 94.2 | 64.2 |
| WiSE-FT 0.3 | 79.1 | 86.0 | 93.9 | 56.6 | 80.7 | 85.7 | 94.7 | 61.0 |
| WiSE-FT 0.5 | 81.7 | 88.2 | 95.0 | 63.1 | 81.9 | 88.5 | 95.1 | 63.6 |
| control recipe | 80.1 | 86.8 | 94.8 | 58.9 | 81.2 | 87.1 | 95.0 | 61.6 |
| editor's candidate | 80.7 | 87.4 | 94.1 | 60.2 | 81.3 | 87.7 | 94.2 | 61.3 |

Gemma, half A (660 items, 16 samples), run `20261111T012922Z-m6-gate2-gemma-72f0fc`:

| model | strict mean | strict vote | strict any | strict all | lenient mean | lenient vote | lenient any | lenient all |
|---|---|---|---|---|---|---|---|---|
| base | 39.3 | 70.0 | 81.2 | 3.9 | 66.4 | 73.0 | 88.8 | 40.0 |
| math fine-tune | 63.2 | 81.2 | 93.0 | 12.0 | 72.1 | 81.5 | 93.8 | 40.5 |
| WiSE-FT 0.3 | 53.9 | 78.9 | 89.4 | 6.2 | 69.3 | 77.6 | 90.5 | 40.9 |
| WiSE-FT 0.5 | 67.0 | 77.7 | 91.8 | 27.7 | 70.2 | 77.6 | 92.0 | 42.6 |

Reading:
- **Why an edited model is above the fine-tune on the strict mean.** A strict score is the share of answers that
  write the box times the accuracy of those answers (§20.11: the boxed share is 84.8 % for the base, 93.9 % for
  the fine-tune, 97.7–98.3 % for the candidate and WiSE-FT 0.5; accuracy when boxed is 81.7–84.0 for all six). The
  edited models box more reliably than the fine-tune; they do not answer more problems correctly. With the lenient
  grader, and under a majority vote with either grader, the fine-tune is at the top or within a few tenths of it
  (Llama lenient mean 82.2, vote 88.3–88.5).
- **Llama: the edits and the fine-tune changed how reliably the model shows what it can do, not what it can do.**
  The share of problems solved at least once in eight samples is 93–95 % for all six models, the base included.
  What moves is the share solved every time (strict 37 % for the base, 57–63 % for the edited models; lenient 54 %
  against 61–64 %). Under a vote the base is at 84–85 % and the best model at 88.5 %.
- **Gemma: the math fine-tune did add problems the base never solves** (lenient `any` 88.8 → 93.8 in sixteen
  samples; lenient vote 73.0 → 81.5). So the statement "mostly format" of §21.7 holds for the strict mean (23.8
  points, of which 5.7 lenient), but under a vote the fine-tune's gain is 8.5 lenient points, and the plain merges
  keep about half of that (77.6) while keeping most of the solvable set (`any` 90.5–92.0).
- **Ceiling for weight editing on GSM8K, Llama.** Format is used up: the boxed share is already 98 %, so at most
  about 2 strict points are left there. Beyond that the mean can only rise if the model picks its own best answer
  more often: the gap between the mean (about 82) and the vote (about 88) is 6 points, and voting over eight
  samples reaches it today at eight times the generation cost, without any edit. 90 % is not reached even by the
  vote; about 5–7 % of the problems are solved by no model in eight samples. No edit, merge or probe variant of
  this project moved `any` or the accuracy of boxed answers above the fine-tune's; recombining two checkpoints
  has not produced skill that neither has.
- Limits: exploratory, on items whose results were already known; the vote uses a simple normalisation of
  numbers; ties go to the first answer; Llama and Gemma differ in items and in samples per item, so their `any`
  columns are not comparable with each other.
