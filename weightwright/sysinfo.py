"""Small, dependency-free probes of the host system (OS, WSL, GPU, RAM, git).

Every probe returns plain data and never raises: a missing tool gives ``None``. The doctor and the manifest
both use these, so the same facts end up in both.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

_TIMEOUT = 20


def run_cmd(args: list[str], timeout: float = _TIMEOUT, cwd: Path | None = None) -> tuple[int, str] | None:
    """Run a command and return (exit code, decoded output), or None if it cannot be started."""
    exe = shutil.which(args[0])
    if exe is None:
        return None
    try:
        proc = subprocess.run(
            [exe, *args[1:]],
            capture_output=True,
            timeout=timeout,
            cwd=cwd,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.returncode, decode_output(proc.stdout + proc.stderr)


def decode_output(raw: bytes) -> str:
    """Decode command output. ``wsl.exe`` writes UTF-16LE, most tools write UTF-8."""
    if raw[:2] == b"\xff\xfe" or (len(raw) > 3 and raw[1:2] == b"\x00" and raw[3:4] == b"\x00"):
        text = raw.decode("utf-16-le", errors="replace")
    else:
        text = raw.decode("utf-8", errors="replace")
    return text.replace("\x00", "").replace("﻿", "")


def is_windows() -> bool:
    return sys.platform == "win32"


def is_wsl() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8").lower()
    except OSError:
        return False


def os_info() -> dict:
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "is_wsl": is_wsl(),
        "wsl_distro": os.environ.get("WSL_DISTRO_NAME"),
    }


_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?")


def parse_wsl_version(text: str) -> tuple[int, ...] | None:
    """Parse the first version number in ``wsl.exe --version`` output.

    The output is localized, but its first line is always the WSL version.
    """
    for line in text.splitlines():
        m = _VERSION_RE.search(line)
        if m:
            return tuple(int(g) for g in m.groups() if g is not None)
    return None


def wsl_version() -> dict | None:
    """The WSL version, reachable from Windows and (through interop) from inside WSL."""
    if not (is_windows() or is_wsl()):
        return None
    res = run_cmd(["wsl.exe", "--version"])
    if res is None:
        return None
    _, text = res
    ver = parse_wsl_version(text)
    return {"version": ".".join(map(str, ver)) if ver else None, "raw": text.strip()}


def version_at_least(found: str | None, minimum: str) -> bool:
    if not found:
        return False

    def parts(v: str) -> tuple[int, ...]:
        return tuple(int(x) for x in re.findall(r"\d+", v))

    a, b = parts(found), parts(minimum)
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) >= b + (0,) * (n - len(b))


_GPU_FIELDS = [
    "name",
    "driver_version",
    "memory.total",
    "memory.used",
    "clocks.max.memory",
    "clocks.max.sm",
    "clocks.current.memory",
    "clocks.current.sm",
    "temperature.gpu",
    "power.draw",
    "pstate",
]


def gpu_info() -> list[dict] | None:
    """Query ``nvidia-smi`` for every GPU. Returns None if nvidia-smi is not available."""
    res = run_cmd(["nvidia-smi", f"--query-gpu={','.join(_GPU_FIELDS)}", "--format=csv,noheader,nounits"])
    if res is None or res[0] != 0:
        return None
    gpus = []
    for line in res[1].strip().splitlines():
        values = [v.strip() for v in line.split(",")]
        if len(values) != len(_GPU_FIELDS):
            continue
        gpus.append(dict(zip(_GPU_FIELDS, values, strict=True)))
    return gpus or None


def cpu_info() -> dict:
    name = platform.processor() or None
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    return {"name": name, "logical_cores": os.cpu_count()}


def ram_total_bytes() -> int | None:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError):
            return None
    if is_windows():

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MemoryStatus()
        stat.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return int(stat.ullTotalPhys)
    if sys.platform == "darwin":
        try:
            return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError):
            return None
    return None


def git_info(repo_root: Path) -> dict:
    """Commit and dirty flag of the tool's own source tree, if it is a git checkout."""
    if not (repo_root / ".git").exists():
        return {"commit": None, "dirty": None, "note": "not a git checkout"}
    head = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_root)
    status = run_cmd(["git", "status", "--porcelain"], cwd=repo_root)
    commit = head[1].strip() if head and head[0] == 0 else None
    dirty = bool(status[1].strip()) if status and status[0] == 0 else None
    return {"commit": commit, "dirty": dirty}


def memory_snapshot() -> dict:
    """Host RAM and swap from /proc/meminfo (Linux/WSL), GPU memory (MiB), temperature (°C) and power (W) from
    nvidia-smi. Logged by long campaign steps so memory pressure and heat can be traced from the run record.
    Missing values are None."""
    out: dict = {"ram_total": None, "ram_available": None, "swap_used": None, "gpu_used": None}  # MiB
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0]) // 1024
        out["ram_total"] = info.get("MemTotal")
        out["ram_available"] = info.get("MemAvailable")
        if "SwapTotal" in info and "SwapFree" in info:
            out["swap_used"] = info["SwapTotal"] - info["SwapFree"]
    except (OSError, ValueError):
        pass
    t = gpu_telemetry()
    out["gpu_used"] = t.get("memory_used_mib") if t else None
    out["gpu_temp_c"] = t.get("temp_c") if t else None
    out["gpu_power_w"] = t.get("power_w") if t else None
    return out


# GPU telemetry (temperature, power, clocks, throttling). Fan speed and memory temperature read N/A under WSL.
TELEMETRY_FIELDS = [
    ("timestamp", "timestamp", str),
    ("temperature.gpu", "temp_c", float),
    ("temperature.gpu.tlimit", "temp_margin_c", float),  # degrees below the slowdown limit
    ("power.draw", "power_w", float),
    ("enforced.power.limit", "power_limit_w", float),
    ("utilization.gpu", "util_pct", float),
    ("memory.used", "memory_used_mib", float),
    ("clocks.sm", "sm_mhz", float),
    ("clocks.mem", "mem_mhz", float),
    ("clocks_event_reasons.hw_thermal_slowdown", "hw_thermal_slowdown", str),
    ("clocks_event_reasons.sw_thermal_slowdown", "sw_thermal_slowdown", str),
    ("clocks_event_reasons.sw_power_cap", "sw_power_cap", str),
]


def parse_telemetry(line: str) -> dict:
    """One ``nvidia-smi --format=csv,noheader,nounits`` line of TELEMETRY_FIELDS into a dict (N/A -> None)."""
    vals = [v.strip() for v in line.split(",")]
    out: dict = {}
    for (_, key, typ), v in zip(TELEMETRY_FIELDS, vals, strict=False):
        if v in ("", "N/A", "[N/A]", "[Not Supported]"):
            out[key] = None
            continue
        try:
            out[key] = typ(v)
        except ValueError:
            out[key] = None
    if out.get("memory_used_mib") is not None:
        out["memory_used_mib"] = int(out["memory_used_mib"])
    return out


def gpu_telemetry() -> dict | None:
    """Current GPU telemetry of the first GPU, or None when nvidia-smi is missing or fails."""
    query = ",".join(f for f, _, _ in TELEMETRY_FIELDS)
    res = run_cmd(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"], timeout=10)
    if not res or res[0] != 0 or not res[1].strip():
        return None
    return parse_telemetry(res[1].strip().splitlines()[0])


class GpuSampler:
    """Background thread that appends GPU telemetry to a JSONL file every ``every_s`` seconds.

    ``mark(label)`` tags the following samples (e.g. the evaluation running), ``summary(label)`` gives max/mean
    temperature, power and the share of samples with thermal or power throttling for one label or all."""

    def __init__(self, path: Path, every_s: float = 15.0):
        import threading

        self.path = Path(path)
        self.every_s = every_s
        self.label = "start"
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name="gpu-sampler", daemon=True)

    def __enter__(self) -> GpuSampler:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=30)

    def mark(self, label: str) -> None:
        with self._lock:
            self.label = label

    def _loop(self) -> None:
        import json
        import time

        while not self._stop.is_set():
            t = gpu_telemetry()
            if t is not None:
                with self._lock:
                    t = {"label": self.label, "unix": round(time.time(), 1), **t}
                    self.samples.append(t)
                    with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                        fh.write(json.dumps(t) + "\n")
            self._stop.wait(self.every_s)

    def summary(self, label: str | None = None) -> dict:
        with self._lock:
            rows = [s for s in self.samples if label is None or s["label"] == label]
        return summarize_telemetry(rows)


def summarize_telemetry(rows: list[dict]) -> dict:
    def vals(k: str) -> list[float]:
        return [r[k] for r in rows if r.get(k) is not None]

    def active(k: str) -> float | None:
        v = [r[k] for r in rows if r.get(k) is not None]
        return round(sum(x == "Active" for x in v) / len(v), 4) if v else None

    temp, power = vals("temp_c"), vals("power_w")
    return {
        "samples": len(rows),
        "temp_c_max": max(temp) if temp else None,
        "temp_c_mean": round(sum(temp) / len(temp), 1) if temp else None,
        "temp_margin_c_min": min(vals("temp_margin_c")) if vals("temp_margin_c") else None,
        "power_w_max": max(power) if power else None,
        "power_w_mean": round(sum(power) / len(power), 1) if power else None,
        "hw_thermal_slowdown_share": active("hw_thermal_slowdown"),
        "sw_thermal_slowdown_share": active("sw_thermal_slowdown"),
        "sw_power_cap_share": active("sw_power_cap"),
    }
