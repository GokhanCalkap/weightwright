# Weightwright

**Weightwright is a weight-space programming toolkit.** It changes the weights of a model after training, without
training: it compares a fine-tune with its base, recombines their weights, and lets an LLM agent (the editor)
choose where to edit by reasoning over measurements. Every run ends with before/after evidence that can be
re-checked.

> **Status: research code, version 0.0.1.dev0.** The project is closed at the claim below; nothing is on PyPI and
> the interfaces may change. Failures and null results are reported next to the positive result.

## Credit

The idea of weight-space programming comes from **"Sparks of Weight-Space Programming: LLMs can natively read &
write neural network weights"** by Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab (MIT CSAIL, 2026):
<https://rikiyat.github.io/blog/weight-space-programming/>. In that work an LLM editor found the weights behind the
thinking loops of Qwen3.5-0.8B and removed them with a small edit. Weightwright builds on that idea. It is an
independent project and is not affiliated with the authors.

Weightwright also reuses a small amount of code and protocol detail from
[`weightspace`](https://github.com/leofmarciano/weightspace) (Apache-2.0), a third-party harness that replicated
the paper's Qwen experiment. Every piece of third-party code is listed in [`NOTICE`](NOTICE).

## What it shows

On one material (Llama-3.2-3B-Instruct and its MergeBench math fine-tune), in a pre-registered final on held-out
items, a training-free weight edit chosen by the editor's reasoning kept the fine-tune's gain, recovered 94 % of
its instruction-following damage, and gave a better balance than plain WiSE-FT merges. The plain merge alone
already keeps most of a fine-tune's gain and takes back most of its damage (three pre-registered measurements,
two model families). Not shown: that the editor beats an automatic search, that the kept gain is a skill rather
than an answer format, or the same result on a second material. The full statement, with every number and its
limits, is in [`docs/RESULTS.md`](docs/RESULTS.md).

The edited model is on Hugging Face:
[`GokhanCalkap/Llama-3.2-3B-Instruct-math-fable-repaired`](https://huggingface.co/GokhanCalkap/Llama-3.2-3B-Instruct-math-fable-repaired)
(its card is in [`release/huggingface/`](release/huggingface/)).

## What is in the repository

- An evidence chain: run folders with manifests, append-only event logs and checksums, pre-registration locks,
  `ww verify`, and a proof pack of the finished Phase A runs ([`proof/`](proof/README.md)).
- Engines (vLLM generation, torch sessions), an edit and patch-stack layer, and evaluation with paired statistics.
- Merge tools (`ww merge`): checkpoint pairing, WiSE-FT, LiNeS, per-component scales, task-vector statistics.
- The repair workflow (`ww repair`): an editor workspace, forward-only and generation probes, candidate
  evaluation against references, a round record.
- An evaluation suite (`ww suite`): LiveCodeBench, HumanEval+, MBPP+, IFEval, MMLU-Pro, GSM8K, graded in a sandbox.
- A campaign loop in which an editor agent diagnoses and edits weights round by round (`ww campaign`).

Planned and not built: task-aware pruning with recovery, speed from speculative drafts and tables, n-gram memory
research ([`docs/PLAN.md`](docs/PLAN.md)).

## Install and run

Developed on one laptop GPU with **12 GB of VRAM** (NVIDIA RTX 5070 Ti Laptop), Windows 11 with **WSL2 Ubuntu**.
CPU-only commands and the test suite run on Windows or Linux; all GPU work (vLLM, the Gated DeltaNet kernels) runs
in Linux / WSL2. Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) are required.

CPU only (tests, `ww doctor`, `ww verify`, `ww proof verify`):

```bash
uv sync --frozen
uv run pytest -q
uv run ww doctor
uv run ww proof verify
```

GPU stack (Linux or WSL2; keep the virtual environment on the Linux file system):

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/weightwright" UV_LINK_MODE=copy
uv sync --frozen --extra gpu
uv run --frozen --extra gpu ww doctor --gpu
```

Large files (models, datasets, run folders, caches) live in a data directory outside the repository, by default
`~/weightwright-data` (`ww config --set-data-dir PATH` or `WEIGHTWRIGHT_DATA_DIR`). Every command prints a summary, a
JSON block and a `Next:` line; `--json` prints only the JSON. Full setup and the command reference:
[`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md).

## Documentation

| Document | Contents |
|---|---|
| [`docs/RESULTS.md`](docs/RESULTS.md) | What the record shows and what it does not: the claim, every number, the limits. |
| [`docs/PLAN.md`](docs/PLAN.md) | Goal, evidence standard, modules M6–M9 and their experiments, risks. |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Literature notes and measured findings, with the verification level of every source. |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Design decisions and their reasons. |
| [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) | Setup, commands, evidence chain, pinned data, sandbox. |
| [`docs/DEPENDENCIES.md`](docs/DEPENDENCIES.md) | Licence audit of every dependency. |
| [`proof/README.md`](proof/README.md) | The proof pack: small files of every Phase A run. |
| [`prereg/`](prereg/) | Pre-registrations, exactly as they were committed before each run. |

## Licence and citation

Apache-2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). To cite this work, see
[`CITATION.cff`](CITATION.cff). Author: Kadir Gökhan Çalkap.
