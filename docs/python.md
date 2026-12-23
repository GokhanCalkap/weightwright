# Python API

The commands are plain functions that return dictionaries. Models are paths, Hugging Face ids or `"name=folder"`.

```python
import weightwright as ww

pair = "demo/base", "demo/fine-tune"

best = ww.search(*pair, "demo/tasks.jsonl", "search")
ww.apply(*pair, best["recipe"], "repaired")

result = ww.evaluate([*pair, "repaired"], "demo/tasks.jsonl", split="test")
print(result["models"]["repaired"]["accuracy"])

assert ww.verify("repaired", *pair)["ok"]
```

A recipe can be a file, a dictionary such as `{"default": 0.0, "rules": [...]}`, or `ww.wise_ft(0.3)`. `ww.plan(...)` is
the dry run of `apply`. The other functions are `compare`, `probe`, `propose`, `load_recipe` and `load_tasks`.

Problems a user can fix raise `weightwright.errors.WwError`, with the advice in `.fix`.

## Generation settings

```python
from weightwright.tool.inference import Generation

ww.evaluate(
    [*pair], "tasks.jsonl", generation=Generation(max_new_tokens=512, samples=4, temperature=0.7, seed=1)
)
```

## Your own grader

```python
def is_short(reply: str, answer: str) -> bool:
    return len(reply.split()) <= int(answer)


ww.evaluate([*pair], "tasks.jsonl", graders={"short": is_short})  # tasks use "grader": "short"
```

`probe` and `search` take `graders` too.
