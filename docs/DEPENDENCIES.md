# Dependency licences

Rule: dependencies must have Apache-2.0-compatible licences; no GPL/AGPL. Weightwright does
not vendor or modify any of the packages below. Run `ww dev licences` to audit an environment.

## Audit of 2026-11-06 (WSL2 environment with `--extra gpu`, `uv.lock` at that date)

210 installed distributions: **0 blocked**, 34 needed a manual look. Results of that look:

| Package(s) | Metadata says | Finding | Verdict |
|---|---|---|---|
| `nvidia-*` (cuBLAS, cuDNN, NCCL, CUDA runtime, nvcc, CUTLASS DSL, …), `cuda-toolkit` | NVIDIA proprietary | NVIDIA's CUDA runtime, installed from PyPI by torch and vLLM. Standard for any CUDA project; not redistributed by Weightwright. | allowed as runtime |
| `certifi` | MPL-2.0 | File-level weak copyleft; used unmodified. | allowed |
| `pycountry` | LGPL-2.1 | Weak copyleft; a transitive runtime dependency of vLLM, used unmodified and not vendored. | allowed as runtime |
| `flash-linear-attention`, `fla-core` | empty | MIT (PyPI licence text and GitHub `fla-org/flash-linear-attention`) | ok |
| `tiktoken` | empty | MIT (PyPI licence text, GitHub `openai/tiktoken`) | ok |
| `tokenspeed-mla` | empty | MIT (PyPI licence text, GitHub `lightseekorg/tokenspeed`) | ok |
| `torchcodec` | empty | BSD-3-Clause (GitHub `pytorch/torchcodec`) | ok |
| `instanttensor` | empty | Apache (PyPI licence field) | ok |
| `quack-kernels` | empty | No metadata. Upstream `Dao-AILab/quack` is Apache-2.0 (GitHub API). | ok (upstream) |
| `oss-harmony` | empty | "fork of openai-harmony"; no metadata. Upstream `openai/harmony` is Apache-2.0 (GitHub API). | ok (upstream) |

Direct dependencies and their licences: `pyyaml` (MIT), `huggingface-hub` (Apache-2.0), `pyarrow` (Apache-2.0),
`math-verify` (Apache-2.0; pulls `latex2sympy2-extended` MIT, `sympy` BSD, `antlr4-python3-runtime` BSD).
GPU extra: `vllm` (Apache-2.0), `torch` (BSD-style), `transformers` (Apache-2.0), `flash-linear-attention` (MIT).

Since version 0.1.0 `torch`, `transformers` and `safetensors` (Apache-2.0) are installed by default, because the
`weightwright` command needs them. The optional extra `claude` adds `anthropic` (MIT).

Not installed on purpose:
- `kernels` (Hugging Face Hub kernels): transformers would download and run unpinned kernel code at runtime,
  which breaks the evidence standard. The pinned local `flash-linear-attention` package is used instead.
- `causal-conv1d` (BSD-3-Clause): no prebuilt wheel for torch 2.14 / CUDA 13. transformers falls back to a
  PyTorch depthwise convolution, which is cheap; the expensive Gated DeltaNet kernel comes from `fla`.

## Additions of 2026-11-08 (M6.2 evaluation suite)

| Package / material | Licence | Use | Checked |
|---|---|---|---|
| `nltk` 3.10.4 (pinned exactly: its punkt loading changed between versions) | Apache-2.0 | IFEval grader tokenization | PyPI + GitHub |
| `langdetect` 1.0.9 | Apache-2.0 (GitHub LICENSE; PyPI field says MIT) | IFEval language checks | GitHub |
| `immutabledict` 4.3.1 | MIT | IFEval grader | PyPI + GitHub |
| transitive: `joblib` (BSD-3), `cloudpickle` (BSD-3), `click` (BSD-3), `regex` (Apache-2.0 AND CNRI-Python), `tqdm` (MPL-2.0 AND MIT), `defusedxml` (PSF), `six` (MIT) | as listed | nltk / langdetect | PyPI |
| punkt_tab data (nltk_data @ 4f15a3d) | Apache-2.0 (nltk_data LICENSE) | pinned asset, `weightwright/bench/assets.json` | GitHub |
| Vendored: google-research `instruction_following_eval` @ e6890f8 | Apache-2.0 | `weightwright/bench/ifeval_google/` (see NOTICE) | GitHub |
| Ported: LiveCodeBench `lcb_runner` test harness @ 28fef95 | MIT | `weightwright/bench/lcb_grader.py` (MIT notice in the file, NOTICE) | GitHub |
| Docker images (not Python deps): `python:3.12-slim` amd64 digest, `ganler/evalplus:v0.3.1` digest | PSF / Apache-2.0 | grading sandboxes, `weightwright/bench/images.json` | Docker Hub |

Not used on purpose: `lm-eval` (its IFEval copy downloads NLTK data at import time and pulls a large tree),
`lcb_runner` itself (loads an unpinned HF revision through remote code, needs torch and vLLM, runs `pickle.loads` on
downloaded data), the BigCodeBench remote grader (code would leave the machine).

Open licence question: the LiveCodeBench HF card says `license: cc` (no variant) while its loader script and GitHub
repository say MIT. We record MIT from the repository and note the mismatch in `data/sources.json`.

Dataset added 2026-11-10: SVAMP, pinned as `svamp` in `data/sources.json` (Hugging Face mirror
`ChilleD/SVAMP` @ `5e0bf1e5`, card licence MIT; upstream `arkilpatel/SVAMP` MIT per the GitHub API). Development
use only (generation probe, `ww repair genprobe`).
