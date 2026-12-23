# propose

```bash
weightwright propose BASE FINE_TUNE --map map.json --out DIR [--results results.json] [--count 2]
```

Gives the measurements to an LLM and gets [recipes](../recipes.md) back. The LLM sees the names of the tensors, the
[probe](probe.md) map and, with `--results`, the accuracies of earlier models. It does not see your prompts, replies or
weights. If your own recipes are in the map (`probe --recipes`), it sees them too, so you can work in rounds.

The answer is treated as data: it is parsed, checked against the tensors and saved, one file per recipe. Nothing in it is
executed. If it cannot be used, the LLM gets the error message and up to two more tries. `exchange.json` keeps the whole
conversation.

## Any OpenAI-compatible endpoint

This covers hosted services and local servers such as vLLM, Ollama or LM Studio:

```bash
export WEIGHTWRIGHT_LLM_BASE_URL=http://localhost:11434/v1
export WEIGHTWRIGHT_LLM_MODEL=your-model
export WEIGHTWRIGHT_LLM_API_KEY=...   # only if the server needs one
weightwright propose BASE FINE_TUNE --map map.json --out proposals
```

## Claude

```bash
pip install "weightwright[claude] @ git+https://github.com/GokhanCalkap/weightwright"
export ANTHROPIC_API_KEY=...
weightwright propose BASE FINE_TUNE --map map.json --out proposals --provider claude
```

The default model is `claude-opus-5-6`; `--model` changes it. Other ways to sign in that the `anthropic` package supports work
as well. Hosted services charge your account.

## Without an API

```bash
weightwright propose BASE FINE_TUNE --map map.json --out question --prompt-only
# paste question/prompt.md into any chat, save the answer as reply.txt
weightwright propose BASE FINE_TUNE --map map.json --out proposals --reply reply.txt
```

## Then

Score the proposals with `weightwright probe ... --recipes proposals/*.json`, build the promising ones with
[`apply`](apply.md) and compare them with a plain merge in [`evaluate`](evaluate.md).

In the published experiment the editor was an LLM agent that could ask for its own probes and write notes. `propose` is a
simpler, single exchange. It has been tested for correct operation, not for the quality of its edits.
