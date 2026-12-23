# Reproduce the published model

The published model is Llama-3.2-3B-Instruct with the MLP weights of blocks 12 to 23 taken from a math fine-tune.

## The weights

You need about 13 GB for the downloads, 7 GB for the result and 5 GB of memory; no GPU. Clone the repository, install it, and
run in the clone:

```bash
weightwright apply --allow-extra-vocab-rows --out llama-repaired \
  --recipe release/huggingface/Llama-3.2-3B-Instruct-math-fable-repaired/recipe.json
```

The recipe names both parents with their exact revisions. `apply` checks the SHA-256 of their weights, builds the model and
compares the result with the published hashes. `--allow-extra-vocab-rows` is needed because the fine-tune pads the embedding
with 64 rows; the edit does not use its embedding.

The published files were built with the same merge engine through the research command `ww merge run`.

**Rebuilt on macOS on 2026-12-23 with version 0.1.0, same SHA-256.** The command above was run in a new environment on an
Apple M1 with 16 GB:

- All four weight files have the SHA-256 of the files on Hugging Face.
- `weightwright verify` recomputed all 254 tensors from the two parents. 36 differ from the base, as published.
- With the parents already downloaded, it took 34 seconds and 4.4 GB of memory. The system may show more, because the input
  files are mapped into memory.

## The scores

The published numbers come from a pre-registered run on one NVIDIA GPU with 12 GB: 659 GSM8K problems with 8 samples and
271 IFEval prompts with 16 samples, for six models. The plan is
[`prereg/M6-llama-final.yaml`](../prereg/M6-llama-final.yaml), the record is in [`proof/`](../proof/README.md).
This checks the hashes of all published run records:

```bash
uv sync --frozen
uv run ww proof verify
```

What an outside reader can and cannot check is in [`prereg/README.md`](../prereg/README.md). Repeating the evaluation needs the research setup described in
[DEVELOPMENT.md](DEVELOPMENT.md) (`ww exp m6-llama-final`, about 5 hours).

## The edit

The edit was chosen by an LLM editor that worked as an agent with forward-pass probes on development items. Another run of an
LLM may propose another edit. The rule itself is fixed in the recipe; how it was found is described in
[RESULTS.md](RESULTS.md) and the model card.
