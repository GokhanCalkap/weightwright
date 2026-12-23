# probe

```bash
weightwright probe BASE FINE_TUNE --tasks tasks.jsonl [--answers DIR] [--groups 7] [--recipes FILE ...] [--out map.json]
```

Shows which parts of the network carry the fine-tune's gain and which carry its damage. Only `dev` tasks are used.

The probe keeps the base in memory, switches on one part of the fine-tune's change, and measures how likely fixed reference
replies are. A part that makes the gain replies likelier carries gain; a part that makes the keep replies less likely
carries damage. The parts are the attention and the MLP of neighbouring blocks (`--groups` sets how many windows) and
everything outside the blocks. A few plain merges are scored too. This map is from the
[SmolLM2 example](../../examples/smollm2-gsm8k/):

```text
share of the fine-tune's gain and damage that each part brings alone (log-likelihood, dev tasks)
  part             gain  damage
  ---------------  ----  ------
  mlp 0-4          53 %    -3 %
  attention 0-4    30 %    -3 %
  mlp 5-9          54 %     2 %
  attention 5-9    46 %    -2 %
  mlp 10-14        59 %     4 %
  attention 10-14  50 %     1 %
  mlp 15-19        61 %    12 %
  attention 15-19  53 %     3 %
  mlp 20-24        55 %     4 %
  attention 20-24  43 %     0 %
  mlp 25-29        50 %     7 %
  attention 25-29  43 %     0 %
  outside blocks   14 %     0 %
  wise-ft-0.1      55 %    -1 %
  wise-ft-0.3      78 %     8 %
  wise-ft-0.5      90 %    27 %
  wise-ft-0.7      97 %    50 %
note: 25 tasks were left out: no correct reference reply
```

Here every part alone brings about half of the gain, while the damage sits mostly in the later MLPs.

## Reference replies

The best references are the models' own correct replies. Run `evaluate` first and pass its output folder:

```bash
weightwright evaluate BASE FINE_TUNE --tasks tasks.jsonl --split dev --out before
weightwright probe BASE FINE_TUNE --tasks tasks.jsonl --answers before
```

The fine-tune's correct replies then stand for the gain, the base's for what should be kept. Without `--answers`, the probe
takes the task's `target`, or else the bare `answer`.

## How to read the map

- The numbers are shares in log-likelihood, not accuracy. They are good for locating, not for deciding. Decide with
  `evaluate`.
- Parts interact, so the shares do not add up to 100 %, and one part alone can even be negative.
- The small normalization vectors inside the blocks are not probed on their own.
- `--recipes` scores your own recipe files in the same table. That is a cheap test before you build a model.
