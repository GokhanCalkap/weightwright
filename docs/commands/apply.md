# apply

```bash
weightwright apply BASE FINE_TUNE --recipe recipe.json --out DIR
weightwright apply BASE FINE_TUNE --alpha 0.3 --out DIR        # plain merge, one scale for all tensors
weightwright apply --recipe recipe.json --out DIR              # if the recipe names its parents
```

Writes the edited model to a new folder that `transformers`, vLLM and other tools load like any Hugging Face model. Config,
tokenizer and chat template come from the base.

`--dry-run` checks everything and shows the plan without writing:

```text
base -> fine-tune, recipe edit-1:
  scale 0 where name matches ^(?!text:layers\.)
  scale 0 where name matches attn\. and blocks [2]
  scale 0.7 everywhere else
38 tensors: 6 at scale 0.0, 32 at scale 0.7
would write 1.78 MB using about 0.20 GB of memory. Nothing was written.
```

## What it guarantees

- Input models are only read, and an existing output folder is refused. The folder gets its name when it is complete; a
  run that stops early leaves only `DIR.partial`, which the next run replaces.
- The same inputs, recipe and `--max-shard-gb` give the same bytes. No randomness is involved.
- Tensors that the recipe leaves at 0 are bit for bit those of the base.
- The data type of every tensor is the base's.
- `weightwright.json` records the rule, the SHA-256 of all input and output weight files and the list of changed tensors. It
  contains no local paths.

If the recipe lists hashes of its parents, they are checked. If it lists output hashes, the command says whether the result
is identical.

## Options

| Option | |
|---|---|
| `--allow-extra-vocab-rows` | Drop rows that a fine-tune added at the end of the embeddings. |
| `--allow-drop-ft-only` | Drop fine-tune tensors that the base does not have. |
| `--max-shard-gb` | Size of the weight files, 2 GB by default. Smaller files need less memory. |

A README for the new model is written too. Add your evaluation and its limits to it before you publish, and respect the
licences of both parents.
