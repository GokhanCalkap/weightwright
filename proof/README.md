# Proof pack

The record of every Phase A (evidence) run. Failed runs and failed tests stay here too. A summary of what each run
found is in [`docs/RESULTS.md`](../docs/RESULTS.md) and [`docs/RESULTS_EARLIER.md`](../docs/RESULTS_EARLIER.md).

- `index.json`: one entry per run: kind, run status, experiment outcome, fingerprint, pre-registration
  (path, SHA-256, commit), the files copied here and the files that stay in the data directory.
- `<run_id>/`: the small files of the run: `prereg.yaml` and `prereg.json` (what was fixed before the run),
  `manifest.json` (environment, model, data, seeds, sampling), `results.json`, `report.md`, `events.log` (the
  hash-chained log) and `checksums.sha256`.

**Run status vs outcome.** `status` says whether the run finished or stopped on an error. `outcome` says what
the experiment found: `pass`/`fail` for runs with a pre-registered rule, or `measurement` for runs that only
measure. For example, A2 v1 finished and its outcome is `fail`. Where the index says `measurement` for a run with a
pre-registered conclusion (the M6 pilot: `stop_no_clear_tradeoff`), the conclusion is in its `report.md`.

**Checking.** The SHA-256 of `checksums.sha256` is the run's fingerprint (`index.json`). Every copied file must
match the hash listed there. Large raw files (all answers, activations, patches) are listed in
`checksums.sha256` by hash but kept outside the repo; they can be checked wherever they are published.

```bash
ww proof verify          # checks this folder, no data directory needed
ww verify RUN_ID         # checks the full run in the data directory
ww proof add RUN_ID      # copy a finished, verified Phase A run here
```

The commit IDs in `index.json` and `prereg.json` belong to the development repository, which is not public. They cannot
be looked up here (see [`prereg/README.md`](../prereg/README.md)).

## Files withheld from the public copy

Some run files record absolute paths of the machine they ran on (the Python interpreter, the model folders in the
data directory, the repository location). These files are hashed, so they cannot be edited without breaking the
fingerprint. They are left out of the public copy instead of being altered; for most runs this is `manifest.json`,
for some also `results.json` or `events.log`.

Each affected entry in `index.json` lists them under `withheld_from_public_snapshot` and no longer under
`files_in_pack`, so `ww proof verify` checks the files that remain. Their SHA-256 is still recorded in each run's
`checksums.sha256`, so the originals can be checked byte for byte if they are published later. The numbers in
`docs/RESULTS.md` and `docs/RESULTS_EARLIER.md` can be read from the files that remain (`report.md`, and
`results.json` where it is kept).
