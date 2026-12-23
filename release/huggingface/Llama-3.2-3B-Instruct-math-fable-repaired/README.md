---
license: llama3.2
language:
- en
library_name: transformers
pipeline_tag: text-generation
base_model:
- meta-llama/Llama-3.2-3B-Instruct
- MergeBench/Llama-3.2-3B-Instruct_math
base_model_relation: merge
tags:
- llama
- llama-3
- merge
- weight-editing
- training-free
---

# Llama-3.2-3B-Instruct-math-fable-repaired

**Built with Llama.**

A training-free weight edit of a math fine-tune of Llama-3.2-3B-Instruct. The fine-tune gained on GSM8K and lost
instruction following. This model keeps the fine-tune's change in 36 tensors (the MLPs of blocks 12–23) and takes
the base model's weights everywhere else. In one pre-registered test on held-out items it kept the fine-tune's
GSM8K gain under a strict grader and recovered 94 % of the instruction-following loss. Most of that GSM8K gain is
answer format (writing the answer in `\boxed{}`), not math skill.

This is a research artifact that documents one measured result. It is not a general-purpose improvement over
Llama-3.2-3B-Instruct; read "What is not shown" before using it.

## How it was made

| | |
|---|---|
| Base | `meta-llama/Llama-3.2-3B-Instruct` (weights taken from the mirror `unsloth/Llama-3.2-3B-Instruct` @ `006f5dcd`, whose two weight files have the same SHA-256 as Meta's) |
| Fine-tune | [`MergeBench/Llama-3.2-3B-Instruct_math`](https://huggingface.co/MergeBench/Llama-3.2-3B-Instruct_math) @ `5983110e` (fine-tuned by the MergeBench authors on DART-Math, two epochs, according to its config) |
| Edit | `θ = θ_base + λ · (θ_fine-tune − θ_base)` per tensor, with λ = 1 for `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj` of blocks 12–23 (36 tensors) and λ = 0 for the other 218 |
| Training | none; no gradient step. Development items were used only to choose where to edit |

The embedding is the base's (128,256 rows; the fine-tune's 64 padded rows are dropped), so the tokenizer and chat
template are those of Llama-3.2-3B-Instruct. `recipe.json` in this repository holds the rule, the revisions and
the SHA-256 of the input and output weight files; the model can be rebuilt from the two public models in under a
minute on a CPU.

Where to place the edit was decided by an LLM editor (Claude, model `claude-fable-5-2`) that reasoned over
forward-pass probe measurements of the fine-tune's change, component by component, on development items. Its
reading: the habit of writing the answer in `\boxed{}` sits in the MLPs of blocks 12–23, while blocks 8–11 carry
the largest share of the instruction-following damage. The editor had a budget of two candidates; this is the
first.

## Results

One pre-registered final, run once, on items that were not used to choose the edit: GSM8K test, half B (659
problems, 8 samples each) and a sealed half of IFEval (271 prompts, 16 samples each). Accuracy in %, per-item mean
over the samples. Sampling as in Meta's generation config (temperature 0.6, top-p 0.9), at most 4,096 new tokens.
GSM8K strict grades the last `\boxed{}` in the answer; lenient takes the box and otherwise the last number.

| model | GSM8K strict | GSM8K lenient | IFEval |
|---|---|---|---|
| base (Llama-3.2-3B-Instruct) | 69.3 | 77.9 | 70.1 |
| fine-tune (MergeBench math) | 78.9 | 82.2 | 57.0 |
| WiSE-FT, α = 0.3 | 79.1 | 80.7 | 66.9 |
| WiSE-FT, α = 0.5 | 81.7 | 81.9 | 64.6 |
| control recipe (WiSE-FT 0.5 with blocks 0–11 and the MLPs of blocks 24–27 at the base) | 80.1 | 81.2 | 68.1 |
| **this model** | 80.7 | 81.3 | 69.3 |

This model minus each other model, in points, with paired 95 % bootstrap intervals over items:

| against | GSM8K strict | IFEval |
|---|---|---|
| base | +11.4 (+9.7 … +13.1) | −0.8 (−2.2 … +0.5) |
| WiSE-FT 0.3 | +1.6 (+0.4 … +2.7) | +2.3 (+1.0 … +3.8) |
| WiSE-FT 0.5 | −1.0 (−2.1 … +0.0) | +4.7 (+2.8 … +6.6) |
| control recipe | +0.6 (−0.4 … +1.5) | +1.2 (+0.0 … +2.4) |

- All three pre-registered criteria held. The model keeps the fine-tune's strict GSM8K gain (share kept 1.18,
  interval 1.03 … 1.37) and recovers 94 % of its IFEval loss (0.84 … 1.04). The plain WiSE-FT merges recover 58 %
  and 76 %.
- It is ahead of WiSE-FT 0.3 on both tasks. Against WiSE-FT 0.5 it gives up about one GSM8K point (interval
  touches zero) for 4.7 IFEval points.
- It is not the best single score on either task: WiSE-FT 0.5 is higher on GSM8K, and the base is higher on IFEval
  (not distinguishable from this model).
- On development items, with fewer samples (not part of the pre-registered evidence), no side effect was flagged
  against the base: MMLU-Pro +0.1 (−2.0 … +2.1) on 300 items, HumanEval+ +1.2 (−1.3 … +3.9) on 164 problems.

## What is not shown

- **A math skill.** Most of the strict GSM8K gain is the habit of writing the answer in `\boxed{}`. With the
  lenient grader the fine-tune is 4.3 points above the base on these items (9.7 strict) and this model 3.4
  (+2.1 … +4.8; 11.4 strict).
- **That an LLM is needed to find the edit.** No automatic-search arm and no other training-free method (for
  example DG-Hard) was run. A simple rule written from the same probe map (the control recipe above) is close to
  this model, so the map carries most of the result.
- **Replication.** One final, one pair of models. On a second family (Gemma-2-2b-it and its MergeBench math
  fine-tune) only plain merges were measured, on development items; the plain merge already left too little room
  for an edit to show.
- The comparison is with plain WiSE-FT merges (Wortsman et al., 2022), not with "simple methods" in general.
- Small models, our own prompts and sampling. Secondary comparisons are not corrected for their number.

## Use

Same interface as Llama-3.2-3B-Instruct.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "GokhanCalkap/Llama-3.2-3B-Instruct-math-fable-repaired"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "A train travels 180 km in 2.5 hours. What is its average speed?"}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(inputs, max_new_tokens=512, do_sample=True, temperature=0.6, top_p=0.9)
print(tok.decode(out[0, inputs.shape[1]:], skip_special_tokens=True))
```

Limitations and risks are those of Llama-3.2-3B-Instruct and of the fine-tune; no safety evaluation was made of
this edit.

## Provenance

The edit, the probes and the evaluations were made with Weightwright, a toolkit that changes model weights with
an evidence trail (pre-registration committed before each run, saved answers, hashed run folders). The toolkit,
the pre-registrations and the run records are public: <https://github.com/GokhanCalkap/weightwright>. The final
comparison behind this card is the pre-registration `prereg/M6-llama-final.yaml` and the run
`proof/20261110T133041Z-m6-llama-final-e4b98e/`; `ww proof verify` re-checks the hashes of every run. The full
statement, with its limits, is `docs/RESULTS.md` there. `recipe.json` is enough to rebuild and check the weights.

Not public: the raw answers, the editor's transcript, and the development repository whose commit IDs the run records
name. The file hashes can be checked from the public copy; the order in time of pre-registration and run cannot.

The idea of weight-space programming comes from
["Sparks of Weight-Space Programming"](https://rikiyat.github.io/blog/weight-space-programming/) by Rikiya Takehi,
Jayden Teoh, Alex Zhang and Omar Khattab (MIT CSAIL, 2026). This model is independent work and is not affiliated with
them, with Meta, with Anthropic or with the MergeBench authors.

## Author

[Kadir Gökhan Çalkap](https://calkaplabs.com/kadir-gokhan-calkap) is an independent AI researcher and the founder of
Calkap Labs, an independent AI research lab. Contact: support@calkaplabs.com.

## Licence

This model is a derivative of Llama 3.2 and is distributed under the Llama 3.2 Community License Agreement
(`LICENSE.txt`; attribution in `NOTICE`). Use must follow Meta's Acceptable Use Policy for Llama 3.2
(`USE_POLICY.md`). The fine-tune it is built from was published by the MergeBench authors on Hugging Face without
a separate licence statement; it is itself a derivative of Llama-3.2-3B-Instruct.
