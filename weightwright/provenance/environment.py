"""Capture the environment a run happens in, for the manifest (``docs/PLAN.md`` §3)."""

from __future__ import annotations

import importlib.metadata as md
import platform
import sys
from pathlib import Path

from weightwright import __version__, sysinfo
from weightwright.config.settings import repo_root
from weightwright.provenance.hashing import sha256_file

# Distributions whose versions matter for reproducing a result. Missing ones are recorded as None.
TRACKED_PACKAGES = [
    "weightwright",
    "torch",
    "transformers",
    "vllm",
    "flash-linear-attention",
    "causal-conv1d",
    "safetensors",
    "accelerate",
    "numpy",
    "math-verify",
    "huggingface-hub",
    "pyarrow",
    "pyyaml",
]


def package_versions(names: list[str] | None = None) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names or TRACKED_PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def torch_cuda_info() -> dict | None:
    """CUDA details from torch, if torch is installed. Imports torch, which is slow; call only when needed."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return None
    info: dict = {"torch_cuda": getattr(torch.version, "cuda", None), "cuda_available": False}
    try:
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["device"] = torch.cuda.get_device_name(0)
            info["capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
            info["cudnn"] = torch.backends.cudnn.version()
    except Exception as exc:  # report, do not fail the capture
        info["error"] = repr(exc)
    return info


def tool_info() -> dict:
    root = repo_root()
    info: dict = {"version": __version__, "source": str(root) if root else "installed package"}
    if root is not None:
        info.update(sysinfo.git_info(root))
        lock = root / "uv.lock"
        info["uv_lock_sha256"] = sha256_file(lock) if lock.is_file() else None
    return info


def capture_environment(deep: bool = False) -> dict:
    """Everything the manifest records about the machine and software.

    ``deep=True`` also imports torch to read CUDA details (slow, only for GPU runs).
    """
    env = {
        "tool": tool_info(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "os": sysinfo.os_info(),
        "wsl": sysinfo.wsl_version(),
        "cpu": sysinfo.cpu_info(),
        "ram_total_bytes": sysinfo.ram_total_bytes(),
        "gpus": sysinfo.gpu_info(),
        "packages": package_versions(),
    }
    if deep:
        env["torch_cuda"] = torch_cuda_info()
    return env


def describe_path(path: Path) -> dict:
    """Record of a file used by a run: path, size and hash."""
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha256_file(path)}
