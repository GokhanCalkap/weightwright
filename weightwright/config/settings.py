"""Settings: where the data directory lives and how it was chosen.

The data directory holds everything large or private (model files, datasets, run folders, caches). It must be
outside the repo and outside OneDrive; on WSL it should be on the ext4 disk, not under ``/mnt/<drive>``.

Resolution order (first match wins):
1. an explicit override (the ``--data-dir`` CLI flag);
2. the ``WEIGHTWRIGHT_DATA_DIR`` environment variable;
3. ``data_dir`` in the config file (``WEIGHTWRIGHT_CONFIG`` or ``~/.config/weightwright/config.yaml``);
4. the default ``~/weightwright-data``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from weightwright import sysinfo
from weightwright.errors import WwError

ENV_DATA_DIR = "WEIGHTWRIGHT_DATA_DIR"
ENV_CONFIG = "WEIGHTWRIGHT_CONFIG"
DEFAULT_DATA_DIR_NAME = "weightwright-data"

# Sub-folders of the data directory.
RUNS = "runs"
DATASETS = "datasets"
MODELS = "models"
CACHE = "cache"


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def repo_root() -> Path | None:
    """The source checkout this package runs from, or None for an installed wheel."""
    root = package_root().parent
    return root if (root / "pyproject.toml").is_file() else None


def config_path() -> Path:
    env = os.environ.get(ENV_CONFIG)
    if env:
        return Path(env).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "weightwright" / "config.yaml"


def read_config_file(path: Path | None = None) -> dict:
    path = path or config_path()
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise WwError(f"config file {path} is not valid YAML: {exc}", fix="fix or delete the file") from exc
    if not isinstance(data, dict):
        raise WwError(f"config file {path} must contain a mapping", fix="fix or delete the file")
    return data


def write_config_value(key: str, value: str, path: Path | None = None) -> Path:
    path = path or config_path()
    data = read_config_file(path)
    data[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")
    return path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    data_dir_source: str  # "flag" | "env" | "config" | "default"
    config_file: Path

    def sub(self, name: str) -> Path:
        return self.data_dir / name

    @property
    def runs_dir(self) -> Path:
        return self.sub(RUNS)

    @property
    def datasets_dir(self) -> Path:
        return self.sub(DATASETS)

    @property
    def models_dir(self) -> Path:
        return self.sub(MODELS)

    @property
    def cache_dir(self) -> Path:
        return self.sub(CACHE)

    def ensure(self) -> None:
        for name in (RUNS, DATASETS, MODELS, CACHE):
            self.sub(name).mkdir(parents=True, exist_ok=True)


def load_settings(data_dir_override: str | Path | None = None) -> Settings:
    cfg_path = config_path()
    if data_dir_override:
        raw, source = str(data_dir_override), "flag"
    elif os.environ.get(ENV_DATA_DIR):
        raw, source = os.environ[ENV_DATA_DIR], "env"
    else:
        cfg = read_config_file(cfg_path)
        if cfg.get("data_dir"):
            raw, source = str(cfg["data_dir"]), "config"
        else:
            raw, source = str(Path.home() / DEFAULT_DATA_DIR_NAME), "default"
    return Settings(data_dir=Path(raw).expanduser().resolve(), data_dir_source=source, config_file=cfg_path)


def data_dir_warnings(path: Path, repo: Path | None = None, wsl: bool | None = None) -> list[str]:
    """Placement problems with the data directory. Empty list means the location is fine."""
    warnings: list[str] = []
    resolved = path.expanduser().resolve()
    parts_lower = [p.lower() for p in resolved.parts]
    if any(p.startswith("onedrive") for p in parts_lower):
        warnings.append("data directory is inside OneDrive; large files there get synced. Move it out.")
    if repo is not None:
        try:
            resolved.relative_to(repo.resolve())
            warnings.append("data directory is inside the source repo; keep large files outside the repo.")
        except ValueError:
            pass
    wsl = sysinfo.is_wsl() if wsl is None else wsl
    if wsl and (resolved.as_posix().startswith("/mnt/") or path.as_posix().startswith("/mnt/")):
        warnings.append(
            "data directory is on a Windows drive (/mnt/...), which is slow from WSL. "
            "Prefer the WSL ext4 disk, for example ~/weightwright-data."
        )
    return warnings
