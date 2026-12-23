# search

```bash
weightwright search BASE FINE_TUNE --tasks tasks.jsonl --out DIR [--answers DIR] [--groups 7] [--candidates 3]
```

Finds a recipe without an LLM. It uses `dev` tasks only:

1. [Probe](probe.md) every part of the network and some plain merges.
2. Build recipes one part at a time, by the probe: once starting from the base, once from the best plain merge. A change
   stays if gain kept plus damage recovered goes up.
3. Let the best few recipes, and the plain merges at 0.3, 0.5 and 0.7, answer the dev tasks.
4. Keep the recipe with the highest gain kept plus damage recovered, each counted up to 100 %.

If a plain merge wins, that is the result. `DIR` then holds `best.json` (the recipe for `apply`), `search.json` (everything
that was tried) and `report.md`. Generation options are those of [`evaluate`](evaluate.md).

With `--groups 7` the search probes about 60 recipes. On an Apple M1 it took 6 minutes for the 135-million-weight
[example](../../examples/smollm2-gsm8k/), most of it in the probe.

## Two warnings

- **The dev score is too good**, because the recipe was chosen by it. Measure the result once on test tasks.
- **This search is new.** The published 3B result came from an LLM editor, not from this command. How the two compare has not
  been measured.
