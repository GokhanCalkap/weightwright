"""Close an editor round: store the editor's transcript and the whole workspace as a finalized run.

``close_round`` copies the editor's agent session file (a Claude Code transcript, ``.jsonl``; and, when given, the
session's side folder and the editor's memory folder) and every file of the workspace into one dev run of kind
``m6-llama-repair-record``, lists the runs that belong to the workspace, finalizes the run (hashes of every file,
checked by ``ww verify``) and notes the closing in the workspace's history. The round's results stay in their own
runs; this run is the record of how the editor worked. A workspace is closed once.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from weightwright.config.settings import Settings
from weightwright.errors import WwError
from weightwright.experiments.common import write_report
from weightwright.provenance.events import utc_now
from weightwright.provenance.run import CHECKSUMS, RunDir
from weightwright.repair.candidate import WORKSPACE_FILE, read_workspace

KIND = "m6-llama-repair-record"
RUN_KINDS = (  # runs an editor round can produce, found by the workspace id in their manifest
    "m6-llama-candidate",
    "m6-llama-side-effects",
    "m6-llama-genprobe",
)


def _files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def workspace_runs(settings: Settings, ws_id: str) -> list[dict[str, Any]]:
    """Finalized runs whose manifest names this workspace (candidates, side effects, generation probes)."""
    out = []
    for p in sorted(Path(settings.runs_dir).glob("*-m6-llama-*")):
        mf = p / "manifest.json"
        if not mf.is_file() or not (p / CHECKSUMS).is_file():
            continue
        m = json.loads(mf.read_text(encoding="utf-8"))
        if m.get("kind") not in RUN_KINDS:
            continue
        if ((m.get("model") or {}).get("workspace") or {}).get("id") != ws_id:
            continue
        res = p / "results.json"
        failed = res.is_file() and json.loads(res.read_text(encoding="utf-8")).get("status") == "failed"
        out.append({"run_id": p.name, "kind": m["kind"], "failed": bool(failed)})
    return out


def close_round(
    settings: Settings,
    workspace: str | Path,
    transcript: str | Path,
    *,
    session_dir: str | Path | None = None,
    memory_dir: str | Path | None = None,
    related_runs: list[str] | None = None,
    note: str | None = None,
) -> tuple[RunDir, dict[str, Any]]:
    """``related_runs``: further run ids that belong to the round but do not name the workspace in their manifest
    (for example a pre-registered final); each must exist and be finalized."""
    ws = Path(workspace)
    meta = read_workspace(ws)
    if any(h.get("closed_by") for h in meta.get("history", [])):
        raise WwError(f"workspace {meta['id']} is already closed", fix="its record run is in the history")
    transcript = Path(transcript)
    if not transcript.is_file():
        raise WwError(f"no transcript file {transcript}")
    extra = {"editor_session": session_dir, "editor_memory": memory_dir}
    for name, d in extra.items():
        if d is not None and not Path(d).is_dir():
            raise WwError(f"{name}: {d} is not a folder")
    related = []
    for rid in related_runs or []:
        p = Path(settings.runs_dir) / rid
        if not (p / CHECKSUMS).is_file():
            raise WwError(f"related run {rid} does not exist or is not finalized")
        related.append({"run_id": rid, "kind": json.loads((p / "manifest.json").read_text())["kind"]})
    editor_file = ws / "EDITOR.txt"
    editor = (
        editor_file.read_text(encoding="utf-8").splitlines()[0].strip() if editor_file.is_file() else None
    )
    settings.ensure()
    run = RunDir.create(
        settings.runs_dir,
        kind=KIND,
        phase="dev",
        model={"workspace": {"id": meta["id"], "path": str(ws), "budget": meta["budget"]}, "editor": editor},
    )
    with run.failure_guard():
        run.write_bytes("editor_transcript.jsonl", transcript.read_bytes())
        counts = {"workspace": 0, "editor_session": 0, "editor_memory": 0}
        for f in _files(ws):
            run.write_bytes(f"workspace/{f.relative_to(ws).as_posix()}", f.read_bytes())
            counts["workspace"] += 1
        for name, d in extra.items():
            if d is None:
                continue
            for f in _files(Path(d)):
                run.write_bytes(f"{name}/{f.relative_to(d).as_posix()}", f.read_bytes())
                counts[name] += 1
        if note:
            run.log("close_note", note=note)
        runs = workspace_runs(settings, meta["id"])
        results = {
            "experiment": "M6 Llama repair: record of an editor round (dev)",
            "workspace": meta["id"],
            "editor": editor,
            "transcript": {"source": str(transcript), "bytes": transcript.stat().st_size},
            "files": counts,
            "workspace_history": meta.get("history", []),
            "runs": runs,
            "related_runs": related,
            "note": note,
        }
        lines = [
            f"- workspace `{meta['id']}` ({ws}); editor: {editor or 'not given'}",
            f"- `editor_transcript.jsonl`: {results['transcript']['bytes']} bytes, from `{transcript}`",
            f"- files copied: workspace {counts['workspace']}, editor session folder {counts['editor_session']}, "
            f"editor memory {counts['editor_memory']}",
        ]
        if note:
            lines.append(f"- note: {note}")
        lines += ["", "## Runs of this round", "", "| run | kind | state |", "|---|---|---|"]
        lines += [
            f"| `{r['run_id']}` | {r['kind']} | {'failed' if r['failed'] else 'finished'} |" for r in runs
        ]
        lines += [f"| `{r['run_id']}` | {r['kind']} | related |" for r in related]
        write_report(run, f"Record of editor round `{meta['id']}`", results, lines)
        run.finalize()
    meta.setdefault("history", []).append(
        {"at": utc_now(), "budget": meta["budget"], "reason": "round closed", "closed_by": run.run_id}
    )
    (ws / WORKSPACE_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return run, results
