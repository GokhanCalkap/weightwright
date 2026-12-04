"""The editor's workspace (D32): a folder outside the repo where a fresh coding-agent session works on one campaign.

It holds only the fixed brief (as ``CLAUDE.md``, the file Claude Code reads first when it starts in a folder), a
``ww.cmd`` that runs ``ww campaign ...`` for this campaign in WSL, and empty ``programs/`` and ``analysis/``
folders. The brief's SHA-256 and git commit are logged in the campaign run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from weightwright import sysinfo
from weightwright.campaign.state import Campaign
from weightwright.config.settings import repo_root
from weightwright.errors import WwError
from weightwright.provenance.hashing import sha256_file


def _windows_path(wsl_path: Path) -> str:
    """/mnt/c/X/Y -> C:\\X\\Y (the workspace must be on a Windows drive)."""
    parts = wsl_path.as_posix().split("/")
    if len(parts) < 3 or parts[1] != "mnt" or len(parts[2]) != 1:
        raise WwError(
            f"{wsl_path} is not on a Windows drive", fix="use a path like /mnt/c/path/to/campaigns/editor-1"
        )
    return parts[2].upper() + ":\\" + "\\".join(parts[3:])


def make_workspace(c: Campaign, path: Path, brief_rel: str) -> dict[str, Any]:
    root = repo_root()
    if root is None:
        raise WwError("run this from the source checkout")
    brief = root / brief_rel
    if not brief.is_file():
        raise WwError(f"no brief at {brief}")
    commit = None
    if c.info["phase"] == "A":
        changed = sysinfo.run_cmd(["git", "status", "--porcelain", "--", brief_rel], cwd=root)
        tracked = sysinfo.run_cmd(["git", "ls-files", "--error-unmatch", brief_rel], cwd=root)
        if tracked is None or tracked[0] != 0 or changed is None or changed[1].strip():
            raise WwError(f"{brief_rel} must be committed with no local changes")
        last = sysinfo.run_cmd(["git", "log", "-1", "--format=%H", "--", brief_rel], cwd=root)
        commit = last[1].strip() if last and last[0] == 0 else None
    path = path.resolve()
    if path.exists() and any(path.iterdir()):
        raise WwError(f"{path} exists and is not empty", fix="use a new folder per campaign")
    win = _windows_path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / "programs").mkdir()
    (path / "analysis").mkdir()
    text = brief.read_text(encoding="utf-8")
    header = (
        f"<!-- campaign {c.run.run_id}; brief {brief_rel} sha256 {sha256_file(brief)} commit {commit} -->\n"
    )
    (path / "CLAUDE.md").write_text(header + text.replace("{CAMPAIGN_ID}", c.run.run_id), encoding="utf-8")
    script = (root / "scripts" / "ww-campaign.sh").as_posix()
    (path / "ww.cmd").write_text(
        f"@wsl.exe -d Ubuntu --exec bash {script} {c.run.run_id} {path.as_posix()} %*\r\n", encoding="utf-8"
    )
    c.run.log(
        "workspace_created",
        path=win,
        local_path=str(path),
        brief=brief_rel,
        brief_sha256=sha256_file(brief),
        brief_commit=commit,
    )
    return {"path": win, "brief_sha256": sha256_file(brief), "brief_commit": commit}
