# Weightwright

**Repair a fine-tuned language model by editing its weights, without training it again.**

Fine-tuning often makes a model better at one thing and worse at others. Weightwright finds out which parts of the
network carry the improvement and which carry the damage, and builds a new model that takes only the useful parts of
the fine-tune. The result is a normal Hugging Face model folder, with a record of exactly what was changed.

![The published edit: the base model with the fine-tune's MLP weights in blocks 12 to 23](docs/images/edit.svg)

> **Main limit of the evidence:** in the one experiment behind this picture, most of the gain is **answer format, not
> math skill**: about 55 % of the fine-tune's gain and 70 % of the edited model's. It is one pair of models, and the
> result has not been repeated. [What has been shown](#what-has-been-shown-and-what-has-not)

You need the fine-tune, the model it was made from, and a small file of prompts with expected answers. No gradients,
no training data. Building a model runs on a CPU; probing and answering use a GPU or Apple GPU if there is one.

## Install

Python 3.11 or newer, on Linux, macOS or Windows:

```bash
pip install git+https://github.com/GokhanCalkap/weightwright
```

On Linux without an NVIDIA GPU, install the small CPU build of PyTorch first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Quickstart

This runs offline on a CPU in less than a minute. `demo` writes two toy models: a base that copies lists of letters,
and a fine-tune that learned to reverse them and forgot how to copy.

```bash
weightwright demo demo
weightwright evaluate demo/base demo/fine-tune --tasks demo/tasks.jsonl --split dev
weightwright search demo/base demo/fine-tune --tasks demo/tasks.jsonl --out search
weightwright apply demo/base demo/fine-tune --recipe search/best.json --out repaired
weightwright evaluate demo/base demo/fine-tune repaired --tasks demo/tasks.jsonl --split test
weightwright verify repaired demo/base demo/fine-tune
```

`search` tries recipes on the `dev` tasks and keeps the best one:

```text
probed 41 recipes; replies of the best ones on the dev tasks:
  model        gain tasks  keep tasks  gain kept  damage recovered
  -----------  ----------  ----------  ---------  ----------------
  base              0.0 %     100.0 %          -                 -
  fine-tune       100.0 %       1.7 %          -                 -
  edit-1           98.3 %      90.0 %       98 %              90 %
  edit-2           98.3 %      80.0 %       98 %              80 %
  edit-3           90.0 %      90.0 %       90 %              90 %
  wise-ft-0.3       8.3 %     100.0 %        8 %             100 %
  wise-ft-0.5      66.7 %     100.0 %       67 %             100 %
  wise-ft-0.7     100.0 %      70.0 %      100 %              69 %
  60 gain tasks, 60 keep tasks
best: edit-1 -> search/best.json
  scale 0 where name matches ^(?!text:layers\.)
  scale 0 where name matches attn\. and blocks [2]
  scale 0.7 everywhere else
next: apply it, then measure it once on test tasks (the dev tasks selected it)
```

`evaluate` then measures the repaired model once, on `test` tasks that played no part in the choice:

```text
  model      gain tasks  keep tasks  gain kept  damage recovered
  ---------  ----------  ----------  ---------  ----------------
  base            1.0 %     100.0 %          -                 -
  fine-tune     100.0 %       0.5 %          -                 -
  repaired       94.0 %      86.0 %       94 %              86 %
  200 gain tasks, 200 keep tasks
  repaired minus base, points (95 % interval): gain +93.0 (+89.5 to +96.5), keep -14.0 (-19.0 to -9.5)
  repaired minus fine-tune, points (95 % interval): gain -6.0 (-9.5 to -3.0), keep +85.5 (+80.5 to +90.5)
```

`verify` recomputes every tensor from the two parents:

```text
repaired: OK, 8 files checked against the record
38 tensors recomputed from both parents, 32 differ from the base
```

The `wise-ft` rows are plain merges for comparison. The toy pair was chosen because both effects are easy to see; it
shows how the tool works, not how well the method works on real models. [A real pair](examples/smollm2-gsm8k/) of
135-million-weight models is the next step: about ten minutes on a laptop.

## Use it on your own model

A model is a folder or a Hugging Face id. Write your tasks as [JSON lines](docs/tasks.md): `gain` tasks for what the
fine-tune should be better at, `keep` tasks for what it should not have lost, split into `dev` and `test`.

```bash
weightwright compare  BASE FINE_TUNE
weightwright evaluate BASE FINE_TUNE --tasks tasks.jsonl --split dev --out before
weightwright probe    BASE FINE_TUNE --tasks tasks.jsonl --answers before --out map.json
```

Then get a recipe in one of three ways:

- **Search**, without an LLM: `weightwright search BASE FINE_TUNE --tasks tasks.jsonl --answers before --out search`
- **An LLM editor** that reads the map: `weightwright propose BASE FINE_TUNE --map map.json --out proposals`, with any
  OpenAI-compatible endpoint, Claude, or by copy and paste ([guide](docs/commands/propose.md))
- **By hand**: a [recipe](docs/recipes.md) is a few lines of JSON

Build and check it with `apply`, `evaluate` and `verify`, as in the quickstart. `apply --dry-run` shows the plan and
writes nothing. `apply --alpha 0.3` makes the plain merge every edit should be compared with.

| Command | What it does |
|---|---|
| [`compare`](docs/commands/compare.md) | Match two checkpoints and show where the fine-tune changed the base |
| [`evaluate`](docs/commands/evaluate.md) | Answer and grade your tasks with several models, with paired intervals |
| [`probe`](docs/commands/probe.md) | Locate the gain and the damage with forward passes |
| [`search`](docs/commands/search.md) | Find a recipe on the dev tasks without an LLM |
| [`propose`](docs/commands/propose.md) | Ask an LLM editor for recipes |
| [`apply`](docs/commands/apply.md) | Write the edited model to a new folder |
| [`verify`](docs/commands/verify.md) | Check an edited model against its record |

The same functions can be used [from Python](docs/python.md).

## How it works

Every tensor of the new model is `base + λ · (fine-tune − base)`, with its own λ: 0 keeps the base, 1 takes the
fine-tune. A recipe is the list of these λ values. One λ for the whole model is the known WiSE-FT merge. An edit
goes further and treats parts of the network differently, because gain and damage do not sit in the same places.

`probe` finds those places. It switches on one part of the fine-tune's change at a time and measures how much more
likely the good answers become (gain) and how much less likely the base's own correct answers become (damage).
That needs forward passes only.

Input models are only read. Weights are streamed tensor by tensor, so `apply` needs little more memory than one output
file (2 GB by default). Existing folders are never overwritten. The same inputs and recipe give the same bytes.

## What has been shown, and what has not

The method was tested on **one pair of models**, Llama-3.2-3B-Instruct and a math fine-tune of it, in one
pre-registered experiment on held-out items. Accuracy in %:

| Model | GSM8K strict (boxed answer only) | GSM8K lenient (boxed answer, else last number) | IFEval (instruction following) |
|---|---|---|---|
| Base | 69.3 | 77.9 | 70.1 |
| Fine-tune | 78.9 | 82.2 | 57.0 |
| Plain merge, λ = 0.3 | 79.1 | 80.7 | 66.9 |
| Plain merge, λ = 0.5 | 81.7 | 81.9 | 64.6 |
| **Edit** | 80.7 | 81.3 | 69.3 |

The edit kept the fine-tune's gain under the strict grader and recovered 93.6 % of its instruction-following damage
(95 % interval 84 to 104 %). The two plain merges recovered 76 % and 58 %. The limits:

- **Most of the gain is answer format, not math skill.** The fine-tune learned to write its answer in `\boxed{}`. With
  the lenient grader its gain over the base is 4.3 points instead of 9.7, and the edit's is 3.4 instead of 11.4. So
  format makes up about 55 % of the fine-tune's strict gain and 70 % of the edited model's.
- **One experiment, one pair of models.** The result has not been repeated on a second pair.
- **Plain merging, a known method, already does much of the work.** On some pairs it leaves little for an edit to improve.
- **The LLM editor that chose the edit was not compared with an automatic search.** A simple rule based on the same
  measurements came close. The `search` command was written later and was not part of the experiment.
- The edit is not the best on either benchmark alone: the 0.5 merge is higher on GSM8K, the base on IFEval.
- **The order in time cannot be checked publicly.** The plans in [`prereg/`](prereg/README.md) match the hashes the runs
  recorded, but the recorded commit IDs point to a private development repository.

Every number, with intervals and null results, is in [docs/RESULTS.md](docs/RESULTS.md), the run records are in
[`proof/`](proof/README.md).

## Supported models

Decoder-only models in safetensors format whose blocks are named `model.layers.N`, in full precision (BF16, F16, F32).
Base and fine-tune must have the same architecture and shapes.

- **Real weights:** SmolLM2-135M (every command, on an Apple GPU) and Llama-3.2-3B (`apply` and `verify`, on a CPU). The
  3B experiment above was run with the research code this tool is built on, on an NVIDIA GPU.
- **Automated tests with tiny random models:** Llama, Mistral, Qwen2, Qwen3, Qwen3.5 (text), Gemma, Gemma 2, Gemma 3
  (text), Phi-3, OLMo 2, OLMo 3, Granite, SmolLM3 and StarCoder2.
- **Refused, with the reason:** quantized models, LoRA adapters (merge them into their base first), other weight
  formats, other block names such as GPT-NeoX. Mixture-of-experts models do not work with `probe` and `search`.

Version 0.1.0 of the `weightwright` command was used on macOS, on the CPU and the Apple GPU. Its automated tests also pass
on Linux and Windows, on the CPU. It is written for NVIDIA GPUs too, but has not been run on one yet; please
[report problems](CONTRIBUTING.md).

## Reproduce the published model

[`Llama-3.2-3B-Instruct-math-fable-repaired`](https://huggingface.co/GokhanCalkap/Llama-3.2-3B-Instruct-math-fable-repaired)
can be rebuilt from its two public parents. From a clone of this repository (about 13 GB of downloads):

```bash
weightwright apply --allow-extra-vocab-rows --out llama-repaired \
  --recipe release/huggingface/Llama-3.2-3B-Instruct-math-fable-repaired/recipe.json
```

The command checks the parents and says whether the result has the same SHA-256 as the published files. It was run with
version 0.1.0 on macOS on 2026-12-23: all four weight files came out identical. This confirms the weights; the scores were
not measured again. Details and the
evaluation: [docs/reproduce.md](docs/reproduce.md). Built with Llama; the model is under the Llama 3.2 Community License,
not under this repository's Apache-2.0 licence.

## Credit, licence, citation

The idea comes from **"Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights"** by
Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab (MIT CSAIL, 2026):
<https://rikiyat.github.io/blog/weight-space-programming/>. Weightwright is an independent project, not affiliated with
the authors. The plain merge is WiSE-FT (Wortsman et al., 2022). Code reused from other projects is listed in
[`NOTICE`](NOTICE).

Apache-2.0 ([`LICENSE`](LICENSE)). An edited model stays under the licences of both its parents. To cite this work, see
[`CITATION.cff`](CITATION.cff).

[Kadir Gökhan Çalkap](https://calkaplabs.com/kadir-gokhan-calkap) is an independent AI researcher and the founder of
Calkap Labs, an independent AI research lab. Contact: support@calkaplabs.com.

More: [changes](CHANGELOG.md), [contributing](CONTRIBUTING.md), [the research code](docs/DEVELOPMENT.md),
[literature notes](docs/RESEARCH.md), [design decisions](docs/DECISIONS.md).
