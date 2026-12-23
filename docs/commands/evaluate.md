# evaluate

```bash
weightwright evaluate BASE FINE_TUNE [EDITED ...] --tasks tasks.jsonl [--split dev|test] [--out DIR]
```

Lets every model answer the same [tasks](../tasks.md), grades the replies and compares the models. The order matters: base
first, fine-tune second, edited models after them. `NAME=FOLDER` gives a model a short name.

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

- **gain kept**: share of the fine-tune's lead over the base on the gain tasks. Above 100 % means better than the fine-tune.
- **damage recovered**: share of the fine-tune's loss on the keep tasks that is undone.
- A share is shown as `-` when the 95 % interval of the fine-tune's own gain or damage includes zero. A share of nothing
  means nothing.
- The intervals come from a paired bootstrap over tasks. They do not cover the choice of your tasks.

With `--out DIR` you also get every reply (`answers/NAME.jsonl`), `results.json` and `report.md`. Read some replies before you
trust a score.

## Options

| Option | Default | |
|---|---|---|
| `--max-new-tokens` | 256 | Replies cut at this length are counted and reported. Raise it for models that reason first. |
| `--samples`, `--temperature`, `--top-p`, `--seed` | one greedy reply | Several samples per task need a temperature above 0. |
| `--batch-size` | 8 | Lower it if memory runs out. |
| `--device` | `auto` | CUDA, then Apple GPU, then CPU. |
| `--dtype` | `auto` | `bfloat16` on a GPU, `float32` on a CPU. |

The same settings on the same machine give the same replies. Another device, data type or batch size can change some of
them.
