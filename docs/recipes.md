# Recipes

A recipe says how much of the fine-tune's change each tensor keeps:

```json
{
  "default": 0.0,
  "rules": [
    {"match": "mlp\\.", "layers": [12, 13, 14], "alpha": 1.0, "note": "the gain sits here"},
    {"match": "attn\\.", "alpha": 0.3}
  ]
}
```

Each tensor becomes `base + alpha * (fine-tune - base)`. 0 is the base, 1 the fine-tune; values from -1 to 2 are allowed.

- `match`: a regular expression, searched in the tensor's name.
- `layers`: block numbers, counted from 0. A rule needs `match`, `layers` or both.
- The **first** rule that fits decides. `default` applies to all other tensors.
- A rule that fits no tensor is an error, so a typing mistake cannot pass unseen.
- `note` is free text.

## Tensor names

| Name | Tensors |
|---|---|
| `text:layers.N.self_attn.…` | attention of block N |
| `text:layers.N.mlp.…` | MLP of block N |
| `text:layers.N.input_layernorm.weight` and similar | normalization in block N |
| `text:embed_tokens.weight` | input embeddings |
| `text:norm.weight` | final normalization |
| `head:weight` | output layer, if the model stores one |

`weightwright compare BASE FINE_TUNE --out DIR` writes all names to `DIR/tensors.csv`. If input embeddings and output layer
are one tied tensor, they must get the same `alpha`.

## Recipe files

A file holds either the bare rule, as above, or an object with the rule under `rule`. The second form may also name the
two parents with their revisions and hashes (`base`, `fine_tune`) and the expected `output_weight_sha256`. `search` and
`propose` write that form, and so do the `weightwright.json` of every edited model and the
[`recipe.json`](../release/huggingface/Llama-3.2-3B-Instruct-math-fable-repaired/recipe.json) of the published one. If the
parents are on the Hugging Face Hub, such a file is enough to rebuild the model:

```bash
weightwright apply --recipe recipe.json --out rebuilt
```

## Finer rules

For a matrix, a rule can also treat the strongest directions of the change differently:
`"top": {"r": 8, "alpha": 0.0}` gives the 8 largest singular directions of the change their own `alpha`.
`"rows": {"ids": [5, 6], "alpha": 1.0}` does the same for single rows, for example the embeddings of some tokens. No
published result uses these two.
