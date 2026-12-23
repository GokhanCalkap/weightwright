# Task files

Your evaluation set is a text file with one JSON object per line:

```json
{"id": "sum-1", "set": "gain", "split": "dev", "prompt": "What is 17 + 25?", "answer": "42", "grader": "number"}
{"id": "fr-1", "set": "keep", "split": "dev", "prompt": "Name the capital of France.", "answer": "Paris"}
```

| Field | Meaning |
|---|---|
| `set` | `gain`: what the fine-tune should do better than the base. `keep`: what the base did well and the fine-tune may have lost. |
| `split` | `dev` (default): used by `probe` and `search` to choose an edit. `test`: only for the final measurement. |
| `prompt` | The user's message. The base model's chat template is applied. |
| `messages` | Instead of `prompt`: a list of `{"role": ..., "content": ...}`, for system prompts and longer conversations. |
| `answer` | What the grader compares the reply with. |
| `grader` | See below. Default `contains`. |
| `target` | Optional: a complete good reply. `probe` scores it instead of a saved reply. |
| `id` | Optional name, unique in the file. Default: the line number. |

## Graders

| Grader | The reply is right when |
|---|---|
| `contains` | it contains the answer |
| `exact` | it equals the answer, apart from spaces at the ends |
| `number` | its last number equals the answer |
| `boxed` | the last `\boxed{}` in it is mathematically equal to the answer |
| `regex` | the answer, as a Python regular expression, matches somewhere in it |

For models that write their reasoning first, only the text after the last `</think>` is graded. From Python you can add
[your own grader](python.md#your-own-grader).

## What makes a useful set

- **Both sets.** Without `keep` tasks no one can see the damage.
- **Separate splits.** The edit is chosen on the dev tasks, so its score there is too good. In the
  [SmolLM2 example](../examples/smollm2-gsm8k/) the chosen edit recovered 100 % of the damage on dev and 69 % on test.
- **Enough tasks.** With 100 tasks a 95 % interval is roughly ten points wide on each side. `evaluate` prints it.
- **Tasks that ask for what you mean.** If the grader wants a format, the gain you keep may be only that format.
