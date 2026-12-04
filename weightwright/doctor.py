"""``ww doctor``: check the machine, the engines and the data directory.

Each check has a status:
- ``ok``: fine;
- ``warn``: works, but something should be fixed (the ``fix`` says how);
- ``fail``: blocks the work this doctor run was asked to check;
- ``skip``: not needed yet (for example GPU engines before milestone M2), or not applicable.

Without ``--gpu`` the GPU engines are optional. With ``--gpu`` (from M2 on) they are required.
"""

from __future__ import annotations

import os
import shutil
import sys
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass

from weightwright import sysinfo
from weightwright.config.settings import Settings, data_dir_warnings, repo_root
from weightwright.config.tables import price_table_age_days, price_table_is_stale
from weightwright.models.registry import validate_registry
from weightwright.provenance.environment import package_versions

MIN_PYTHON = (3, 11)
MIN_WSL = "2.7.0"  # CUDA graphs on Blackwell under WSL2 (docs/RESEARCH.md §10.5)
DISK_FAIL_GB = 20
DISK_WARN_GB = 100
GPU_ENGINES = ["torch", "transformers", "vllm", "flash-linear-attention", "causal-conv1d"]


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail | skip
    detail: str
    fix: str | None = None


def check_python() -> Check:
    v = sys.version_info
    ok = (v.major, v.minor) >= MIN_PYTHON
    return Check(
        "python",
        "ok" if ok else "fail",
        f"Python {v.major}.{v.minor}.{v.micro}",
        None if ok else f"use Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]} (uv python install 3.12)",
    )


def check_platform() -> Check:
    if sysinfo.is_wsl():
        return Check("platform", "ok", f"WSL2 ({os.environ.get('WSL_DISTRO_NAME', 'unknown distro')})")
    if sys.platform.startswith("linux"):
        return Check("platform", "ok", "native Linux")
    if sysinfo.is_windows():
        return Check(
            "platform",
            "warn",
            "native Windows: CPU-only commands work here; the GPU stack (vLLM, fast kernels) needs WSL2",
            "run GPU commands from WSL2 Ubuntu (see docs/DEVELOPMENT.md)",
        )
    return Check("platform", "warn", f"untested platform {sys.platform}")


def check_wsl(probe: Callable[[], dict | None] = sysinfo.wsl_version) -> Check:
    if not (sysinfo.is_windows() or sysinfo.is_wsl()):
        return Check("wsl", "skip", "not on Windows or WSL")
    info = probe()
    if not info or not info.get("version"):
        return Check(
            "wsl", "warn", "could not read the WSL version", "run `wsl --version` in Windows PowerShell"
        )
    ver = info["version"]
    if sysinfo.version_at_least(ver, MIN_WSL):
        return Check("wsl", "ok", f"WSL {ver}")
    return Check(
        "wsl",
        "warn",
        f"WSL {ver} is older than {MIN_WSL}; CUDA graphs on Blackwell under WSL2 were reported to need {MIN_WSL}+",
        "in Windows PowerShell run `wsl --update`, then `wsl --shutdown`, before any GPU work",
    )


def check_gpu(require: bool, probe: Callable[[], list[dict] | None] = sysinfo.gpu_info) -> Check:
    gpus = probe()
    if not gpus:
        return Check(
            "gpu",
            "fail" if require else "warn",
            "nvidia-smi not found or returned no GPU",
            "install the NVIDIA driver (Windows side for WSL2) and check `nvidia-smi`",
        )
    g = gpus[0]
    return Check(
        "gpu",
        "ok",
        f"{g['name']}, driver {g['driver_version']}, {g['memory.total']} MiB, "
        f"max memory clock {g['clocks.max.memory']} MHz, {g['temperature.gpu']} C",
    )


def check_data_dir(settings: Settings) -> list[Check]:
    checks: list[Check] = []
    path = settings.data_dir
    try:
        settings.ensure()
        probe = path / f".ww-write-test-{uuid.uuid4().hex}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return [
            Check(
                "data_dir",
                "fail",
                f"{path} is not writable: {exc}",
                "choose another location with `ww config --set-data-dir PATH` or WEIGHTWRIGHT_DATA_DIR",
            )
        ]
    warnings = data_dir_warnings(path, repo_root())
    checks.append(
        Check(
            "data_dir",
            "warn" if warnings else "ok",
            f"{path} (from {settings.data_dir_source})" + ("; " + " ".join(warnings) if warnings else ""),
            "set a better location with `ww config --set-data-dir PATH`" if warnings else None,
        )
    )
    free_gb = shutil.disk_usage(path).free / 1e9
    status = "fail" if free_gb < DISK_FAIL_GB else "warn" if free_gb < DISK_WARN_GB else "ok"
    checks.append(
        Check(
            "disk",
            status,
            f"{free_gb:.0f} GB free in the data directory",
            None
            if status == "ok"
            else f"free space; the E1 ladder and caches need well over {DISK_WARN_GB} GB",
        )
    )
    return checks


def check_uv() -> Check:
    res = sysinfo.run_cmd(["uv", "--version"])
    if res is None or res[0] != 0:
        return Check("uv", "warn", "uv not found", "install uv: https://docs.astral.sh/uv/")
    return Check("uv", "ok", res[1].strip())


def check_tool() -> Check:
    root = repo_root()
    if root is None:
        return Check("tool", "ok", "installed package")
    git = sysinfo.git_info(root)
    if git.get("commit") is None:
        return Check("tool", "warn", f"source tree {root} without git metadata", "runs record no tool commit")
    dirty = " (uncommitted changes: Phase A runs will record dirty=true)" if git.get("dirty") else ""
    return Check("tool", "ok", f"commit {git['commit'][:12]}{dirty}")


def check_engines(require: bool, versions: dict[str, str | None] | None = None) -> list[Check]:
    versions = versions or package_versions(GPU_ENGINES)
    checks = []
    for name in GPU_ENGINES:
        v = versions.get(name)
        if v:
            checks.append(Check(f"engine:{name}", "ok", v))
        elif require:
            checks.append(
                Check(f"engine:{name}", "fail", "not installed", "install the GPU extras in WSL2 (M2)")
            )
        else:
            checks.append(Check(f"engine:{name}", "skip", "not installed (needed from milestone M2)"))
    return checks


def check_torch_cuda(require: bool) -> Check:
    if package_versions(["torch"])["torch"] is None:
        return Check("cuda", "fail" if require else "skip", "torch not installed")
    from weightwright.provenance.environment import torch_cuda_info

    info = torch_cuda_info() or {}
    if info.get("cuda_available"):
        return Check(
            "cuda",
            "ok",
            f"torch CUDA {info.get('torch_cuda')}, {info.get('device')} sm_{info.get('capability')}",
        )
    return Check(
        "cuda",
        "fail" if require else "warn",
        f"torch cannot use CUDA ({info.get('error') or 'cuda_available=False'})",
        "install a CUDA build of torch that supports this GPU (Blackwell needs CUDA 12.8+)",
    )


def check_fast_path(require: bool) -> Check:
    """Which Gated DeltaNet kernels transformers bound (transformers >= 5.16 picks them per function)."""
    if package_versions(["transformers"])["transformers"] is None:
        return Check("fast_path", "fail" if require else "skip", "transformers not installed")
    try:
        from weightwright.runtime.torch_model import kernel_report

        rep = kernel_report()
    except Exception as exc:
        return Check("fast_path", "fail" if require else "warn", f"cannot inspect Qwen3.5 kernels: {exc}")
    delta = rep.get("torch_chunk_gated_delta_rule", "")
    hub = rep.get("hub_kernels_package", "")
    detail = f"delta rule: {delta}; conv1d: {rep.get('causal_conv1d_fn')}; hub kernels: {hub}"
    if hub.startswith("installed"):
        return Check(
            "fast_path",
            "warn",
            detail,
            "uninstall `kernels`: hub kernels download unpinned code at runtime (docs/DEPENDENCIES.md)",
        )
    if delta.startswith("fla."):
        return Check("fast_path", "ok", detail)
    return Check(
        "fast_path",
        "fail" if require else "warn",
        detail + " (pure-PyTorch delta rule is much slower)",
        "install the gpu extra in WSL2: uv sync --extra gpu",
    )


def check_registry() -> Check:
    problems = validate_registry()
    if problems:
        return Check("registry", "fail", "; ".join(problems), "fix weightwright/models/registry.json")
    return Check("registry", "ok", "model registry is well-formed; all Hugging Face entries pinned")


def check_prices() -> Check:
    age = price_table_age_days("anthropic")
    if price_table_is_stale("anthropic"):
        return Check(
            "prices",
            "warn",
            f"Claude price table is {age} days old",
            "refresh weightwright/config/prices.json from the provider documentation (only matters for the gated "
            "Claude teacher)",
        )
    return Check("prices", "ok", f"Claude price table is {age} days old")


def run_doctor(settings: Settings, gpu: bool = False) -> list[Check]:
    checks = [check_python(), check_platform(), check_wsl(), check_gpu(require=gpu)]
    checks += check_data_dir(settings)
    checks += [check_uv(), check_tool(), check_registry(), check_prices()]
    checks += check_engines(require=gpu)
    checks += [check_torch_cuda(require=gpu), check_fast_path(require=gpu)]
    checks.append(Check("llama.cpp", "skip", "pinned in milestone M6"))
    return checks


def summarize(checks: list[Check]) -> dict:
    counts = {s: sum(1 for c in checks if c.status == s) for s in ("ok", "warn", "fail", "skip")}
    first_fix = next((c for c in checks if c.status == "fail"), None) or next(
        (c for c in checks if c.status == "warn" and c.fix), None
    )
    return {
        "ok": counts["fail"] == 0,
        "counts": counts,
        "checks": [asdict(c) for c in checks],
        "first_fix": asdict(first_fix) if first_fix else None,
    }
