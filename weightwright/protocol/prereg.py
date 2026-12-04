"""Pre-registration lock for Phase A experiments (``docs/PLAN.md`` §3).

A Phase A experiment may run only from a pre-registration file that is committed in git with no local changes.
The run records the file's path, SHA-256 and the commit, so anyone can check that the thresholds were fixed
before the result.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from weightwright import sysinfo
from weightwright.config.settings import repo_root
from weightwright.errors import WwError
from weightwright.provenance.hashing import sha256_file


def prereg_dir() -> Path:
    root = repo_root()
    if root is None:
        raise WwError(
            "pre-registration needs the source checkout", fix="run Phase A experiments from the repo"
        )
    return root / "prereg"


def lock_prereg(name: str, require_committed: bool = True) -> dict:
    """Load ``prereg/<name>.yaml`` and return its record. Refuses an uncommitted or modified file."""
    root = repo_root()
    path = prereg_dir() / f"{name}.yaml"
    if not path.is_file():
        raise WwError(f"no pre-registration {path}", fix=f"write prereg/{name}.yaml and commit it first")
    rel = path.relative_to(root).as_posix()
    commit = None
    if require_committed:
        tracked = sysinfo.run_cmd(["git", "ls-files", "--error-unmatch", rel], cwd=root)
        changed = sysinfo.run_cmd(["git", "status", "--porcelain", "--", rel], cwd=root)
        if tracked is None or tracked[0] != 0:
            raise WwError(f"{rel} is not committed", fix=f"git add {rel} && git commit, then run again")
        if changed is None or changed[1].strip():
            raise WwError(
                f"{rel} has uncommitted changes", fix="commit the change (it is flagged as an amendment)"
            )
        last = sysinfo.run_cmd(["git", "log", "-1", "--format=%H", "--", rel], cwd=root)
        commit = last[1].strip() if last and last[0] == 0 else None
    text = path.read_text(encoding="utf-8")
    return {
        "name": name,
        "path": rel,
        "sha256": sha256_file(path),
        "commit": commit,
        "content": yaml.safe_load(text),
        "text": text,
    }
