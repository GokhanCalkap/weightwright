# compare

```bash
weightwright compare BASE FINE_TUNE [--out DIR] [--spectrum]
```

Checks that the two checkpoints fit together, tensor by tensor, and shows where the fine-tune changed the base. It reads
the weight files only, needs no GPU and no tasks.

```text
base -> fine-tune: llama, 4 blocks, tied embeddings
38 tensors match, 0 only in the base, 0 only in the fine-tune
38 of 38 tensors differ. Relative change |fine-tune - base| / |base|:
  block  attention      mlp    norm
  -----  ---------  -------  ------
  0        38.42 %  40.68 %  1.56 %
  1        37.06 %  59.64 %  2.27 %
  2        58.41 %  54.46 %  3.04 %
  3        69.92 %  52.15 %  4.04 %
  outside the blocks (embeddings, final norm, head): 9.28 %
```

Each cell is the size of the change relative to the size of the base weights. A large change is not the same as a large
effect; `probe` measures the effect.

- `--out DIR` writes `compare.json` and `tensors.csv` with one row per tensor.
- `--spectrum` adds singular values of every matrix. This takes minutes on a model of a few billion weights.

## Messages

- **`problem:`** The pair cannot be edited as it is, for example because shapes differ. The exit code is 1.
- **Extra vocabulary rows.** Some fine-tunes pad the embedding to a round size. `apply --allow-extra-vocab-rows` drops these
  rows. If the fine-tune added real tokens there, the edited model will not know them.
- **`the tokenizers differ`, `the chat templates differ`.** The edited model uses the base's tokenizer and template. If the
  fine-tune only works with its own template, results will be poor.
