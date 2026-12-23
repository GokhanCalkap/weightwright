# Example: a real pair on a laptop

- Base: [`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
- Fine-tune: [`YukiHSun/SmolLM2-135M-Instruct-GSM8K-SFT`](https://huggingface.co/YukiHSun/SmolLM2-135M-Instruct-GSM8K-SFT),
  trained on the GSM8K word problems

Together they are 0.8 GB. The fine-tune learned to end an answer with a line like `#### 42`. It also writes that line under
answers that have nothing to do with arithmetic, and it became worse at simple sums. `tasks.jsonl` measures this:

- `gain`: a word problem, right if the reply ends with a `####` line. This is a format, not a skill.
- `keep`: other word problems, right if the last number is right; and capital cities, right if the city is named and no
  `####` line appears.

## Run it

```bash
BASE=HuggingFaceTB/SmolLM2-135M-Instruct
TUNED=YukiHSun/SmolLM2-135M-Instruct-GSM8K-SFT

weightwright evaluate base=$BASE tuned=$TUNED --tasks tasks.jsonl --split dev --out before --max-new-tokens 128 --batch-size 16
weightwright probe $BASE $TUNED --tasks tasks.jsonl --answers before --groups 6 --out map.json
weightwright search $BASE $TUNED --tasks tasks.jsonl --answers before --groups 6 --out search --max-new-tokens 128 --batch-size 16
weightwright apply $BASE $TUNED --recipe search/best.json --out repaired
weightwright apply $BASE $TUNED --alpha 0.3 --out plain-merge
weightwright evaluate base=$BASE tuned=$TUNED repaired plain-merge --tasks tasks.jsonl --split test --max-new-tokens 128 --batch-size 16
```

## Result

On an Apple M1 with 16 GB, using its GPU, the search took 6 minutes. On the dev tasks that chose it, the edit kept 100 % of the
gain and recovered 100 % of the damage. On the test tasks:

```text
  model        gain tasks  keep tasks  gain kept  damage recovered
  -----------  ----------  ----------  ---------  ----------------
  base              1.0 %      73.6 %          -                 -
  tuned            99.0 %      17.9 %          -                 -
  repaired         97.0 %      56.4 %       98 %              69 %
  plain-merge      99.0 %      49.3 %      100 %              56 %
  100 gain tasks, 140 keep tasks
  repaired minus base, points (95 % interval): gain +96.0 (+92.0 to +99.0), keep -17.1 (-27.1 to -7.1)
  repaired minus tuned, points (95 % interval): gain -2.0 (-6.0 to +2.0), keep +38.6 (+30.0 to +47.1)
  plain-merge minus base, points (95 % interval): gain +98.0 (+95.0 to +100.0), keep -24.3 (-33.6 to -15.0)
  plain-merge minus tuned, points (95 % interval): gain +0.0 (-3.0 to +3.0), keep +31.4 (+22.9 to +40.0)
note: replies cut at 128 tokens: {'base': 12, 'tuned': 23, 'repaired': 4, 'plain-merge': 2}
```

- The edit repairs a large part of the damage, less than the dev tasks promised. That is why `test` tasks exist.
- Edit minus plain merge, in points with a paired 95 % interval: +7.1 (+1.4 to +12.9) on the keep tasks, -2.0 (-5.0 to 0.0)
  on the gain tasks.
- This is a demonstration on tasks written for it, not a pre-registered experiment.

`recipe.json` is the edit that was found. It rebuilds the same weights, byte for byte, without a search:

```bash
weightwright apply --recipe recipe.json --out repaired
```
