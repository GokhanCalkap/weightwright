# The research code

The published result was made with the research code in this repository. It has its own command, `ww`, and is tied to the
models, data sets and hardware of those experiments. To edit your own model, use `weightwright` instead
([README](../README.md)); it is built on the same merge and probe engine.

What the research code contains:

- An evidence chain: run folders with manifests, append-only event logs and checksums, pre-registration locks,
  `ww verify`, and a proof pack of the finished Phase A runs ([`proof/`](../proof/README.md)).
- Engines (vLLM generation, torch sessions), an edit and patch-stack layer, and evaluation with paired statistics.
- Merge tools (`ww merge`): checkpoint pairing, WiSE-FT, LiNeS, per-component scales, task-vector statistics.
- The repair workflow (`ww repair`): an editor workspace, forward-only and generation probes, candidate evaluation against
  references, a round record.
- An evaluation suite (`ww suite`): LiveCodeBench, HumanEval+, MBPP+, IFEval, MMLU-Pro, GSM8K, graded in a sandbox.
- A campaign loop in which an editor agent diagnoses and edits weights round by round (`ww campaign`).

Planned and not built: task-aware pruning with recovery, speed from speculative drafts and tables, n-gram memory research
([`PLAN.md`](PLAN.md)). The commands of these later stages are not listed by `ww --help`; they exit with code 2.

Where to read on: [`RESULTS.md`](RESULTS.md) (what is shown and what is not), [`PLAN.md`](PLAN.md) (goal, evidence standard,
experiments), [`RESEARCH.md`](RESEARCH.md) (literature and measured findings), [`DECISIONS.md`](DECISIONS.md) (design
decisions), [`DEPENDENCIES.md`](DEPENDENCIES.md) (licences), [`prereg/`](../prereg/) (pre-registrations, kept as they were
committed before each run).

## Layout of a working setup

- **Source:** this repository. On Windows it can live on the Windows disk; WSL2 reaches it under `/mnt/<drive>/…`.
- **Data directory:** everything large or private (datasets, model files, run folders, caches). Default
  `~/weightwright-data`. On WSL2 keep it on the Linux (ext4) disk, not under `/mnt/<drive>`, and never inside a
  synced folder (OneDrive and similar) or the repository. `ww doctor` warns about bad locations. Change it with
  `ww config --set-data-dir PATH` or the `WEIGHTWRIGHT_DATA_DIR` environment variable.
- **GPU stack:** Linux or WSL2 Ubuntu (vLLM and the Gated DeltaNet fast kernels are Linux-only). On Windows, update
  WSL first: `wsl --update`, then `wsl --shutdown` (`ww doctor` checks for WSL 2.7.0 or later, which CUDA graphs need).

Reference machine: one NVIDIA RTX 5070 Ti Laptop GPU (12 GB VRAM), Windows 11 with WSL2 Ubuntu 24.04, vLLM 0.33.0,
torch 2.14.0 (CUDA 13.0 wheels).

## CPU only (Windows, Linux or macOS): commands and tests

```bash
uv sync --frozen
uv run pytest -q
uv run ww doctor
```

## Linux / WSL2 Ubuntu (the GPU environment)

Install uv once: `curl -LsSf https://astral.sh/uv/install.sh | sh`.

When the repository on `/mnt/<drive>` is shared with Windows, keep the Linux virtual environment on the ext4 disk so
it does not clash with the Windows `.venv`:

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/weightwright" UV_LINK_MODE=copy
cd /path/to/weightwright
uv sync --frozen --extra gpu        # GPU stack: vLLM, torch (CUDA 13), transformers, flash-linear-attention
uv run --frozen --extra gpu pytest -q
uv run --frozen --extra gpu ww doctor --gpu
```

Always pass `--extra gpu` there; without it `uv sync` removes the GPU packages.

The first vLLM start on a new machine takes about 3 minutes (torch.compile, FlashInfer JIT, CUDA graph capture);
later starts use the caches in `~/.cache/vllm` and `~/.cache/flashinfer`. The first torch prefill compiles the
`fla` Triton kernels (about 25 s).

## Checks before a change is done

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
WW_TEST_NETWORK=1 uv run pytest -q tests/test_network.py   # online: re-checks pins, fetches the real datasets
```

## M1 commands

| Command | What it does |
|---|---|
| `ww doctor [--gpu]` | Checks Python, platform, WSL version, GPU, data directory, disk, uv, tool commit, registry, price-table age, engines. `--gpu` makes the GPU stack required. |
| `ww config [--set-data-dir PATH]` | Shows or sets the data directory. |
| `ww registry [--check]` | Lists pinned models with licence flags; `--check` re-checks the pins online. |
| `ww data list`, `ww data fetch NAME…/all`, `ww data overlap A B` | Pinned datasets: download, verify file hashes, normalize, check for duplicate questions between pools. |
| `ww dev dummy-run`, `ww verify RUN / --all` | Make a small finalized run; re-check every hash, the event chain, missing and extra files. |

## M2 commands (GPU)

| Command | What it does |
|---|---|
| `ww model fetch qwen3.5-0.8b`, `ww model verify ID` | Download the pinned snapshot into the data directory and check every file hash. |
| `ww exp m2-parity` | vLLM vs torch teacher-forced log-probabilities on 16 MATH-train texts (`prereg/M2.yaml`). |
| `ww exp m2-pilot` | 30 MATH-train answers with thinking on, loop detector in shadow mode: loop symptom and early-stop calibration data. |
| `ww bench` (= `ww exp m2-bench`) | Generation and prefill throughput; writes `<data_dir>/bench/latest.json` for the cost menu. |
| `ww dev licences` | Licence audit of the installed environment (`docs/DEPENDENCIES.md`). |

## M4 commands and modules

| Command / module | What it does |
|---|---|
| `weightwright/domains/pack.py` | Domain packs: `gsm8k-nothink` and `math-guard-nothink` (guard set). Prompt, sampling, `max_tokens` 8,192, loop mode, grader and answer-format fields. Grader tests with Goodhart checks: `tests/test_domain_packs.py`. |
| `weightwright/eval/` | `evaluate` (k samples per item through vLLM, graded rows in the run), `evaluate_sealed` (opens a sealed split and logs it first), `summarize` (accuracy with SE over items, cut share, length and format stats), `stats` (paired difference, flip rate, within-item variance, power and MDE, gain breakdown). |
| `weightwright/experiments/e2mini_data.py` | The fixed GSM8K data plan: 500-item GSM8K-train calibration slice, dev pool, sealed GSM8K test (1,319), 200-item MATH-train guard set. |
| `ww exp m4-aa` | The A/A noise run (`prereg/M4-AA.yaml`), about 70 minutes on the reference GPU. |
| `ww proof add RUN… / --phase-a`, `ww proof verify` | Copy a verified Phase A run's small files into `proof/` and index it; check `proof/` without the data directory. |

## M5 commands and modules (campaign loop)

Built for a GSM8K experiment (E2-mini) that was shelved before any Phase A run; the loop is reused by later modules.
A campaign is an open Phase A run folder that lives across many commands; `weightwright/campaign/` holds it.

| Command / module | What it does |
|---|---|
| `ww campaign init --arm editor\|blind\|closedform --label L --prereg NAME [--seed S] [--smoke]` | Start a campaign under the locked `prereg/NAME.yaml` (settings in its `campaign` section; the student model is its `model` field). `--smoke` makes a tiny `phase="dev"` campaign that is never evidence; `--smoke --force-commit` also commits the validation winner whatever its CI, so the commit, guard and final-test paths can be exercised (Phase A campaigns refuse it). |
| `ww campaign round` | The round's 64 discovery items (the same for every campaign: round r is the r-th fixed block of the dev pool), 4 answers each from the current version. |
| `ww campaign discovery [--item ID]` | The discovery items, or one item's question, reference solution and answers. |
| `ww campaign diagnose components\|contrast`, `ww campaign analyze SCRIPT` | Attribution at critical tokens, correct-vs-wrong contrast, or the editor's own prefill-only script. Counted against the round's prefill budget; directions are saved as artifacts for edit programs. |
| `ww campaign candidate PROGRAM`, `ww campaign drop ID` | Run an edit program (CPU-only process), realize it bit-exactly on the current version, screen it (KL limits on drift texts). |
| `ww campaign validate` | Successive halving paired against the current version with the same seeds, the commit rule, the guard set; then the stopping rule. |
| `ww campaign status`, `show FILE`, `end`, `close [--transcript PATH]` | State and next step; read diagnosis/candidate files; end; finalize the run with the editor's session transcript. |
| `ww campaign auto` | A whole blind-search or closed-form campaign. |
| `ww campaign workspace --path DIR --brief FILE` | The editor's folder: the fixed brief and a `ww.cmd` that calls `scripts/ww-campaign.sh` in WSL. The editor agent works in a fresh session in that folder. |
| `ww exp e2mini-final` | Final evaluation of the shelved GSM8K experiment. Its pre-registration is not part of this repository, so the command stops with "no pre-registration". |

## M6 commands and modules (fine-tune repair)

| Command | What it does |
|---|---|
| `ww model fetch qwen3.5-4b` (also `qwen3.5-4b-base`, `aztec-coder-4b`, `smirki-terminal-v1`, `tmax-4b`, `qwopus3.5-4b-coder`) | The student and the E4 material (registry role `reference`); every weight file's hash is pinned. Qwopus stays `output_use: unknown` (trained on Claude Opus traces, so its use is left open). |
| `ww merge plan BASE FT` | Match a base and a fine-tune tensor by tensor (registry id or folder): shared, base-only (vision, MTP), fine-tune-only, shape and dtype differences, tied embeddings. Header-only, seconds. |
| `ww merge run BASE FT --method wise-ft\|lines --alpha A [--beta B] [--one-d merge\|base\|ft] [--out DIR]` | Stream a merge into a new checkpoint in the base's layout (default `<data_dir>/merges/<ft>--<method>-<params>`), built under `<out>.partial`, with `.ww-merge.json` (inputs, plan, counts, λ of every tensor, output hashes). |
| `ww merge run BASE FT --method scales --spec FILE [--allow-extra-vocab-rows] [--out DIR]` | Per-component scales of the task vector from a JSON spec (`{"default": λ, "rules": [{"match": regex, "layers": [..], "alpha": λ, "note": ..}]}`, first match wins, λ in [−1, 2]); a rule that matches nothing is an error. `{"default": 0.3}` gives byte-identical weights to WiSE-FT 0.3 (checked on the Llama pair). |
| `ww merge stats BASE FT --out DIR [--no-spectrum]` | Where the fine-tune changed the base: per tensor ‖θ_b‖, ‖τ‖, relative change, share of ‖τ‖², max \|τ\|, changed share, cos(θ_b, τ), and for 2-D tensors the top-1/8/64 energy and effective rank of τ; aggregates by block, part and module (`delta_stats.json`, `.csv`). CPU; Llama-3.2-3B pair 4.3 min, peak RSS 13.4 GB. |
| `ww repair workspace PATH --budget N [--stats-from DIR]` | The editor's workspace for repairing the Llama math expert: `BRIEF.md`, pilot data, per-item scores, dev items, task-vector statistics, helper scripts (`build.sh`, `eval.sh`, `probe.sh`, `genprobe.sh`, `watch.sh`, `result.sh`, `status.sh`, `py.sh`), `.ww-workspace.json` with the candidate budget. |
| `ww repair eval MODEL --name N [--editor ID] [--rationale F] [--tasks gsm8k,ifeval] [--workspace PATH]` | One candidate on the pilot's dev items (GSM8K test half A, IFEval dev, 8 samples), phase dev; paired comparison with the pilot's seven models (strict and lenient GSM8K), shares kept/recovered. Verifies the pilot run first; refuses when the workspace budget is used (failed runs do not count). |
| `ww repair budget PATH N --reason TEXT` | Change a workspace's candidate budget (recorded in its history). |
| `ww repair probe --workspace WS --texts F --variants F --out F [--max-tokens 1024] [--token-budget 12000]` | Forward-only probe (GPU, under the GPU lock; no candidate budget): one model stays loaded, each variant (a scales spec) is set in memory by rewriting only the tensors whose plan changed, and fixed dev texts are scored: mean NLL per token of `target` after the evaluation's own chat prompt (+ `prefix`), NLL of `<|eot_id|>` after it, mean probability of `watch` token ids. Refuses items outside the pilot's GSM8K half A / IFEval dev. Variant weights equal the candidate built from the same spec (tested bit for bit on the tiny model). Result JSON with per-set means, per-text arrays, input hashes, tool commit; `<out>.partial.json` after every variant. Development measurement, never a claim. |
| `ww repair genprobe --workspace WS --variants F --config F --out F [--editor ID]` | Generation probe (GPU; no candidate budget): for each variant spec, build to a temporary folder, generate with the suite engine, mode `llama32-instruct` and the GSM8K prompt on a problem set outside the evaluation sets (`config.json`: `{"dataset": "svamp", "n_items": N, "samples": S}`; evaluation sets and GSM8K/MATH train are refused by name), grade strict and lenient, delete the model. One dev run (`m6-llama-genprobe`) with all variants; per variant accuracy, boxed share, accuracy when boxed, cut/loop shares, per-item means, and all pairwise differences with paired bootstrap intervals. Development measurement, never a claim. |
| `ww repair side-effects MODEL --name N [--editor ID] [--workspace PATH]` | Side effects of an already evaluated candidate (GPU, Docker; no candidate budget, nothing is selected with it): MMLU-Pro dev (the pilot's 300 items) and HumanEval+ (164), eight samples, the pilot's settings; one dev run (`m6-llama-side-effects`) with the paired comparison against the pilot's seven models and the side-effect guard (flag when the whole 95 % interval of candidate minus base is below −2.0 points). About 1.5 h. |
| `ww exp m6-llama-final-smoke` | Dev check of the final's code path (GPU, ~10 min): finds and re-hashes the six models, builds the control recipe if it is missing, checks identical prompts, lets candidate 1 and the base answer 16 dev items per task with the final's sample counts, and exercises the reuse of finished evaluations. Not evidence. |
| `ww exp m6-llama-final` | The pre-registered final of the Llama math material (`prereg/M6-llama-final.yaml`, Phase A): candidate 1, base, WiSE-FT 0.5, WiSE-FT 0.3, the control recipe and the fine-tune on GSM8K test half B (659 × 8 samples) and the IFEval sealed half (271 × 16); criteria P1–P3 and the outcome in the first lines of `report.md`. About 5 h. A stopped run stays open and the same command continues it (finished evaluations are reused); after it has finished, the command refuses to run again. |
| `ww repair close PATH --transcript FILE [--session-dir DIR] [--memory-dir DIR] [--related-run RUN]... [--note TEXT]` | Close an editor round (after the editor session is closed): the editor's Claude Code session file, optionally its side folder and memory folder, and every file of the workspace are copied into one finalized dev run (`m6-llama-repair-record`); `results.json` lists the workspace's runs (candidates, side effects, generation probes) and the related runs given by hand (a final); the workspace history gets `closed_by`. Once per workspace. |
| `ww repair tools PATH --reason TEXT` | Add the helper scripts an existing workspace lacks (`probe.sh`, `genprobe.sh`, `sidefx.sh`, `final.sh`, …) and write the current `TOOLS_ADDENDUM.md`; other existing files stay; recorded in the workspace history. |

Scales specs may refine a rule for 2-D tensors (`weightwright/merge/fine.py`): `"top": {"r": n, "alpha": λ}` gives
the top-n singular directions of that tensor's τ their own λ (Gram matrix on the smaller side, float64 `eigh`), and
`"rows": {"ids": [..] | "ids_file": path, "alpha": λ}` gives listed rows their own λ on the whole τ row (rows win
over the spectral split). The merge record stores the split's singular values and energy share (`fine_by_key`).

`weightwright/merge/`: `checkpoint.py` (lazy reader, layout-free keys `text:`/`visual:`/`mtp:`/`head:`), `pair.py`
(pair plan and refusal rules), `methods.py` (WiSE-FT, LiNeS, Scales; `torch.lerp` so the endpoints are exact),
`fine.py` (spectral split and row scales), `stats.py` (task-vector statistics), `writer.py` (streaming writer;
elementwise methods run in row chunks so memory stays near one tensor plus one shard). `weightwright/repair/`:
`candidate.py`, `probe.py`, `genprobe.py`, `workspace.py`, `cli.py`.

## Long jobs

Long GPU jobs run detached inside WSL: `bash scripts/ww-detached.sh NAME <ww arguments>` (`setsid -f` + `nohup`; log
and pid in `<data_dir>/logs/`). It returns only after the job runs in its own session, because `wsl.exe` kills the
caller's process group on exit and a plain `setsid … &` lost that race 1 time in 5. `bash scripts/ww-progress.sh
[NAME]` shows running jobs, RAM, GPU, the GPU lock and the newest run's outputs; `bash scripts/ww-watch.sh NAME
[INTERVAL_S] [HOT_C]` prints one line per status, error, heat or throttling event, and the end.

WSL stops the distribution a few seconds after the last `wsl.exe` client exits, which kills detached jobs, unless
`%USERPROFILE%\.wslconfig` contains `[general] instanceIdleTimeout=-1` and `[wsl2] vmIdleTimeout=-1` (then stop WSL
by hand with `wsl --shutdown`). The reference setup also caps WSL memory in the same file (`memory=16GB`,
`swap=8GB`, `[experimental] autoMemoryReclaim=gradual`); campaign steps log `resources` events (RAM available, swap,
GPU memory) in `events.log`. Runs that use `sysinfo.GpuSampler` keep GPU temperature, power and throttling every
15 s in `telemetry/gpu.jsonl`.

Only one GPU command runs at a time (`<data_dir>/cache/gpu.lock`; stale locks are cleared). Candidate and committed
versions are exported as full checkpoints into `<data_dir>/cache/campaigns/` for vLLM and deleted after each
evaluation (their hashes are logged).

Do not start other GPU applications while a job runs: vLLM reserves its KV cache after loading the model, and if
another program takes GPU memory in between, the engine fails to start.

## Pre-registration lock and failed runs

Phase A experiments refuse to run unless their `prereg/*.yaml` file is committed and unmodified. A run that fails is
kept, marked `failed` and finalized, so it still passes `ww verify` and stays in the record.

Every command prints a summary, a JSON block and a `Next:` line; `--json` prints only the JSON. Commands of later
milestones exist and exit with code 2, naming their milestone.

## Evidence chain (what `ww verify` checks)

- `events.log`: append-only JSON lines, each with the hash of the previous line. Editing, deleting or reordering a
  line breaks the chain.
- `checksums.sha256`: `sha256sum` format over every file in the run, written at `finalize`. After that the run is
  read-only. Its own SHA-256 is the run **fingerprint**; cite it to pin the whole record.
- `manifest.json`: environment (tool commit and dirty flag, `uv.lock` hash, Python, OS, WSL, CPU, RAM, GPU clocks and
  temperature, package versions) and the calibration-constants version. Phase A runs cannot be finalized while a
  manifest section (model, datasets, seeds, sampling, budgets, teachers, authorizations, quantization) is empty.
- Model files may only be deleted through `RunDir.delete_external`, which logs the hash and source first.

## Pinned data

`weightwright/data/sources.json` pins each dataset's revision and file SHA-256. Fetched on 2026-11-05:

| Name | Source | Items | Note |
|---|---|---|---|
| `gsm8k-train` | `openai/gsm8k` (MIT) | 7,473 | development pool |
| `gsm8k-test` | `openai/gsm8k` (MIT) | 1,319 | sealed test pool |
| `math-train` | `EleutherAI/hendrycks_math` (MIT) | 7,500 | development pool; 2 items have an empty `\boxed{}` upstream (`number_theory/00661`, `00663`) |
| `math500` | `HuggingFaceH4/MATH-500` (MIT, inherited from MATH and `openai/prm800k`) | 500 | sealed test pool |

`ww data overlap` found 0 identical questions between `math-train` and `math500`, and between `gsm8k-train` and
`gsm8k-test`.

## Evaluation suite (M6.2): `ww suite`

| Command | What it does |
|---|---|
| `ww suite list` | Tasks (`lcb`, `humanevalplus`, `mbppplus`, `ifeval`, `mmlu-pro`, `gsm8k`), their data state, the pinned grader images. |
| `ww suite fetch [NAME…/all]` | Datasets (`data/sources.json`: IFEval, MMLU-Pro, GSM8K, LiveCodeBench lite v1–v6, about 4.5 GB) and assets (`bench/assets.json`: punkt_tab, HumanEval+/MBPP+ release files), every file hash checked. |
| `ww suite images [--pull]` | Checks or pulls the digest-pinned grader images (`bench/images.json`). |
| `ww suite splits [--write]` | Builds the dev/sealed id lists (`bench/splits.py`); `--write` saves them to `weightwright/bench/splits/`. |
| `ww suite selftest` | Grades code with known verdicts in the sandboxes (LCB port incl. hostile code, all EvalPlus canonical solutions, IFEval). Run it after installing Docker or changing an image. Three canonical solutions fail under upstream evalplus itself and are allowed by name (`selftest.KNOWN_CANONICAL_FAILS`, `RESEARCH.md` §17.3). |
| `ww exp m6-suite-smoke` | Development run: 40 dev items per task, thinking off and on; lengths, times, GPU-hour estimate. |
| `ww exp m6-pilot` | Phase A pilot (`prereg/M6-pilot.yaml`): base and two coding fine-tunes, then merges if the gate passes. |

### Sandbox for coding graders (Docker Engine in WSL Ubuntu)

Model-written code runs only inside a container: `--network none`, read-only root, user `nobody`, all capabilities
dropped, `no-new-privileges`, memory/swap/pid limits, inputs mounted read-only, images pinned by digest
(`weightwright/bench/sandbox.py`). The host home folder, the data directory and `/mnt/<drive>` are never mounted.

One-time install (needs sudo). The reference setup uses the native Docker Engine inside WSL Ubuntu rather than
Docker Desktop's WSL integration, so overnight jobs do not depend on a Windows application:

```bash
sudo apt-get update && sudo apt-get install -y docker.io
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"   # then open a new shell
docker run --rm hello-world
```

If Docker Desktop is also installed, keep its WSL integration for that distribution switched off so the two do not
compete for `/var/run/docker.sock`. Then: `ww suite images --pull` and `ww suite selftest`.

Fetched counts (2026-11-07, `ww data list`): livecodebench 1,055 (4.49 GB, one test file per problem in
`datasets/livecodebench/tests/`), ifeval 541, mmlu-pro-test 12,032, mmlu-pro-validation 70.
