"""``ww repair``: editor-driven repair of the M6 Llama math expert (dev exploration)."""

from __future__ import annotations

import argparse

from weightwright.output import CommandResult


def cmd_repair(args: argparse.Namespace) -> CommandResult:
    from weightwright.config.settings import load_settings

    settings = load_settings(getattr(args, "data_dir", None))
    if args.repair_cmd in ("eval", "side-effects"):
        from weightwright.provenance.run import verify_run
        from weightwright.repair.candidate import run_candidate

        side = args.repair_cmd == "side-effects"
        tasks = [t.strip() for t in args.tasks.split(",")] if not side and args.tasks else None
        run, results = run_candidate(
            settings,
            args.model,
            args.name,
            editor=args.editor,
            rationale=None if side else args.rationale,
            tasks=tasks,
            workspace=args.workspace,
            side_effects=side,
        )
        rep = verify_run(run.path)
        report = (run.path / "report.md").read_text(encoding="utf-8")
        lines = [
            f"run {run.run_id} finalized; verify {'OK' if rep.ok else 'FAILED'}",
            "",
            *report.splitlines(),
        ]
        return CommandResult(
            f"repair {args.repair_cmd}",
            rep.ok,
            lines,
            {"run_id": run.run_id, "results": results},
            f"ww verify {run.run_id}",
        )
    if args.repair_cmd == "probe":
        from weightwright.repair.probe import run_probe

        res = run_probe(
            settings,
            workspace=args.workspace,
            texts=args.texts,
            variants=args.variants,
            out=args.out,
            max_tokens=args.max_tokens,
            token_budget=args.token_budget,
        )
        lines = [
            f"{len(res['variants'])} variants × {len(res['texts'])} texts "
            f"({res['total_sequence_tokens']} tokens per variant) in {res['seconds']} s "
            f"({res['seconds_per_variant']} s per variant, {res['tokens_per_second']} tokens/s) -> {args.out}",
        ]
        for v in res["variants"]:
            cells = ", ".join(
                f"{k} {s['mean_nll']:.4f}"
                if s["mean_nll"] is not None
                else f"{k} eot {s['mean_eot_nll']:.4f}"
                for k, s in v["sets"].items()
            )
            lines.append(f"{v['name']}: {cells}")
        return CommandResult(
            "repair probe", True, lines, {"out": str(args.out), "seconds": res["seconds"]}, None
        )
    if args.repair_cmd == "genprobe":
        from weightwright.provenance.run import verify_run
        from weightwright.repair.genprobe import run_genprobe

        run, res = run_genprobe(
            settings,
            workspace=args.workspace,
            variants=args.variants,
            config=args.config,
            out=args.out,
            editor=args.editor,
        )
        rep = verify_run(run.path)
        report = (run.path / "report.md").read_text(encoding="utf-8")
        lines = [
            f"run {run.run_id} finalized; verify {'OK' if rep.ok else 'FAILED'}",
            "",
            *report.splitlines(),
        ]
        return CommandResult(
            "repair genprobe",
            rep.ok,
            lines,
            {"run_id": run.run_id, "out": str(args.out)},
            f"ww verify {run.run_id}",
        )
    if args.repair_cmd == "close":
        from weightwright.provenance.run import verify_run
        from weightwright.repair.record import close_round

        run, res = close_round(
            settings,
            args.path,
            args.transcript,
            session_dir=args.session_dir,
            memory_dir=args.memory_dir,
            related_runs=args.related_run,
            note=args.note,
        )
        rep = verify_run(run.path)
        lines = [
            f"run {run.run_id} finalized; verify {'OK' if rep.ok else 'FAILED'}",
            f"transcript {res['transcript']['bytes']} bytes; files {res['files']}; "
            f"{len(res['runs'])} runs of the workspace, {len(res['related_runs'])} related",
        ]
        return CommandResult(
            "repair close", rep.ok, lines, {"run_id": run.run_id, "results": res}, f"ww verify {run.run_id}"
        )
    if args.repair_cmd == "tools":
        from weightwright.repair.workspace import add_tools

        meta = add_tools(settings, args.path, args.reason)
        added = meta["history"][-1]["added"]
        return CommandResult(
            "repair tools",
            True,
            [f"workspace {meta['id']}: added {', '.join(added) if added else 'nothing (up to date)'}"],
            {"added": added},
            None,
        )
    if args.repair_cmd == "workspace":
        from weightwright.repair.workspace import build_workspace

        meta = build_workspace(
            settings, args.path, args.budget, stats=not args.no_stats, stats_from=args.stats_from
        )
        lines = [
            f"workspace {meta['id']} at {meta['path']}: budget {meta['budget']} candidates, "
            f"{len(meta['files'])} files",
            "open a fresh coding-agent session in it for the editor; the editor starts with BRIEF.md",
        ]
        return CommandResult("repair workspace", True, lines, meta, None)
    from weightwright.repair.workspace import set_budget

    meta = set_budget(args.path, args.budget, args.reason)
    return CommandResult(
        "repair budget",
        True,
        [f"workspace {meta['id']}: budget {meta['budget']}"],
        {"budget": meta["budget"]},
        None,
    )


def add_parser(sub, common: argparse.ArgumentParser) -> None:
    s = sub.add_parser(
        "repair",
        parents=[common],
        help="[M6] editor-driven repair of the Llama math expert (dev exploration)",
    )
    rsub = s.add_subparsers(dest="repair_cmd", metavar="REPAIR_COMMAND", required=True)
    d = rsub.add_parser(
        "eval",
        parents=[common],
        help="evaluate one repaired model on the pilot's dev items and compare it with the pilot's models (GPU)",
    )
    d.add_argument("model", help="model folder (usually written by `ww merge run --method scales`)")
    d.add_argument("--name", required=True, help="candidate name: lowercase letters, digits, dashes")
    d.add_argument("--editor", help="exact model id of the editor that made it (recorded)")
    d.add_argument("--rationale", help="the editor's rationale file (copied into the run)")
    d.add_argument(
        "--tasks", help="comma list from gsm8k,ifeval,mmlu-pro,humanevalplus (default gsm8k,ifeval)"
    )
    d.add_argument("--workspace", help="editor workspace: its candidate budget is enforced and recorded")
    d.set_defaults(func=cmd_repair)
    d = rsub.add_parser(
        "side-effects",
        parents=[common],
        help="measure an evaluated candidate on the pilot's secondary tasks, MMLU-Pro dev and HumanEval+ (GPU, "
        "Docker; no candidate budget)",
    )
    d.add_argument("model", help="model folder of the candidate")
    d.add_argument("--name", required=True, help="candidate name: lowercase letters, digits, dashes")
    d.add_argument("--editor", help="exact model id of the editor (recorded)")
    d.add_argument("--workspace", help="editor workspace (recorded; its budget is not used)")
    d.set_defaults(func=cmd_repair)
    d = rsub.add_parser(
        "probe",
        parents=[common],
        help="score fixed dev texts under many weight variants, forward passes only (GPU; no candidate budget)",
    )
    d.add_argument("--workspace", required=True, help="editor workspace (recorded)")
    d.add_argument(
        "--texts", required=True, help="texts.jsonl: id, set, task, item_id, target, [prefix, eot, watch]"
    )
    d.add_argument(
        "--variants", required=True, help='variants.json: [{"name": .., "spec": {scales spec}}, ..]'
    )
    d.add_argument("--out", required=True, help="new result file (a .partial.json next to it while running)")
    d.add_argument(
        "--max-tokens", type=int, default=1024, help="scored tokens per text (longer texts are cut)"
    )
    d.add_argument("--token-budget", type=int, default=12000, help="padded tokens per forward batch")
    d.set_defaults(func=cmd_repair)
    d = rsub.add_parser(
        "genprobe",
        parents=[common],
        help="generate and grade answers of weight variants on problems outside the evaluation sets (GPU; no "
        "candidate budget)",
    )
    d.add_argument("--workspace", required=True, help="editor workspace (recorded)")
    d.add_argument(
        "--variants", required=True, help='variants.json: [{"name": .., "spec": {scales spec}}, ..]'
    )
    d.add_argument(
        "--config", required=True, help='config.json: {"dataset": "svamp", "n_items": N, "samples": S}'
    )
    d.add_argument("--out", required=True, help="new result file (a .partial.json next to it while running)")
    d.add_argument("--editor", help="exact model id of the editor (recorded)")
    d.set_defaults(func=cmd_repair)
    d = rsub.add_parser(
        "close",
        parents=[common],
        help="store the editor's transcript and the whole workspace as a finalized record run (once per workspace)",
    )
    d.add_argument("path", help="workspace folder")
    d.add_argument("--transcript", required=True, help="the editor's agent session file (Claude Code .jsonl)")
    d.add_argument("--session-dir", help="the session's side folder (helper agents, tool results), if any")
    d.add_argument("--memory-dir", help="the editor's memory folder, if any")
    d.add_argument(
        "--related-run",
        action="append",
        help="a run of the round that does not name the workspace (repeatable)",
    )
    d.add_argument("--note", help="a note stored with the record")
    d.set_defaults(func=cmd_repair)
    d = rsub.add_parser(
        "tools", parents=[common], help="add helper scripts and notes of newer tools to an existing workspace"
    )
    d.add_argument("path", help="workspace folder")
    d.add_argument("--reason", required=True, help="why (recorded in the workspace history)")
    d.set_defaults(func=cmd_repair)
    d = rsub.add_parser(
        "workspace", parents=[common], help="build a new editor workspace (brief, data, scripts)"
    )
    d.add_argument("path", help="new folder, e.g. /mnt/c/path/to/campaigns/m6-llama-repair-1")
    d.add_argument("--budget", type=int, required=True, help="number of candidates the editor may evaluate")
    d.add_argument("--no-stats", action="store_true", help="skip the task-vector statistics (tests only)")
    d.add_argument(
        "--stats-from", help="copy delta_stats.json/.csv from this folder instead of computing them"
    )
    d.set_defaults(func=cmd_repair)
    d = rsub.add_parser(
        "budget", parents=[common], help="change a workspace's candidate budget (operator's decision)"
    )
    d.add_argument("path", help="workspace folder")
    d.add_argument("budget", type=int)
    d.add_argument("--reason", required=True, help="why (recorded in the workspace history)")
    d.set_defaults(func=cmd_repair)
