"""The ``ww`` command line.

Every command prints a short summary, a JSON block and a "Next:" line. ``--json`` prints only the
JSON block. Commands of later milestones are not listed in the help; they say which milestone builds them.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from weightwright import __version__
from weightwright.config.settings import load_settings, write_config_value
from weightwright.errors import WwError
from weightwright.output import CommandResult

# Commands that later milestones build (milestones: docs/PLAN.md §10). M5 built a minimal campaign loop as
# `ww campaign ...` (weightwright/campaign/); the full Phase B commands below follow in M10.
PLANNED: dict[str, tuple[str, str]] = {
    "init": ("M10", "C0: ask the setup questions and write campaign.yaml"),
    "prereg": ("M10", "C1: write and lock the pre-registration"),
    "baseline": ("M10", "C3: run the original model and cheap baselines on the sealed sets"),
    "round": ("M10", "R1: draw fresh round data and answer it"),
    "teach": ("M9", "R2: get verified teacher answers"),
    "triage": ("M10", "R3: label failures and set priorities"),
    "diagnose": (
        "M10",
        "R4: teacher-forced and self-contrast diagnosis (the lab/ primitives exist since M3)",
    ),
    "screen": ("M10", "R6: cheap prefill screening of candidate edits"),
    "validate": ("M10", "R7: successive-halving validation"),
    "commit": ("M10", "R8: commit the best validated edit to the patch stack"),
    "guard": ("M10", "R9: guard set and drift"),
    "status": ("M10", "R10: round and campaign status"),
    "next": ("M10", "print the exact next command of the campaign"),
    "final": ("M10", "open the sealed test once and measure"),
    "report": ("M10", "verdict, campaign report and before/after viewer"),
    "view": ("M10", "open the before/after answers"),
    "revert": (
        "M10",
        "go back to any version on the campaign's patch stack (edits/stack.py exists since M3)",
    ),
}


def _settings(args: argparse.Namespace):
    return load_settings(getattr(args, "data_dir", None))


# ---- commands -------------------------------------------------------------------------------------------------
def cmd_version(args: argparse.Namespace) -> CommandResult:
    return CommandResult("version", True, [f"weightwright {__version__}"], {"version": __version__})


def cmd_doctor(args: argparse.Namespace) -> CommandResult:
    from weightwright.doctor import run_doctor, summarize

    settings = _settings(args)
    checks = run_doctor(settings, gpu=args.gpu)
    data = summarize(checks)
    data["data_dir"] = str(settings.data_dir)
    data["mode"] = "gpu" if args.gpu else "base"
    lines = [f"[{c.status.upper():4}] {c.name}: {c.detail}" for c in checks]
    c = data["counts"]
    lines.append(f"{c['ok']} ok, {c['warn']} warn, {c['fail']} fail, {c['skip']} skip")
    fix = data["first_fix"]
    if fix:
        next_step = f"fix {fix['name']}: {fix['fix'] or fix['detail']}"
    else:
        next_step = "ww data fetch all" if not args.gpu else "ww bench (milestone M2)"
    return CommandResult("doctor", data["ok"], lines, data, next_step)


def cmd_config(args: argparse.Namespace) -> CommandResult:
    from weightwright.config.settings import config_path

    if args.set_data_dir:
        target = Path(args.set_data_dir).expanduser().resolve()
        path = write_config_value("data_dir", str(target))
        return CommandResult(
            "config", True, [f"data_dir set to {target} in {path}"], {"data_dir": str(target)}, "ww doctor"
        )
    s = _settings(args)
    data = {
        "data_dir": str(s.data_dir),
        "data_dir_source": s.data_dir_source,
        "config_file": str(config_path()),
    }
    return CommandResult("config", True, [f"{k}: {v}" for k, v in data.items()], data, "ww doctor")


def cmd_registry(args: argparse.Namespace) -> CommandResult:
    from weightwright.models.registry import load_registry, registry_meta, validate_registry

    reg = load_registry()
    problems = validate_registry(reg)
    rows = [
        {
            "id": e.id,
            "provider": e.provider,
            "repo_id": e.repo_id,
            "revision": e.revision,
            "licence": e.licence,
            "output_use": e.output_use,
            "roles": list(e.roles),
            "pinned_files": len(e.files),
        }
        for e in reg.values()
    ]
    lines = [
        f"{r['id']:<20} {r['output_use']:<8} {','.join(r['roles']):<16} {r['repo_id'] or r['provider']}"
        for r in rows
    ]
    data: dict = {"meta": registry_meta(), "models": rows, "problems": problems}
    ok = not problems
    if args.check:
        from weightwright.models.hub import check_entry

        results = [check_entry(e) for e in reg.values() if e.provider == "huggingface"]
        data["hub_check"] = results
        for r in results:
            status = "OK" if not r["problems"] else "PROBLEM"
            newer = (
                " (newer revision exists upstream; pin unchanged)"
                if r.get("newer_revision_available")
                else ""
            )
            lines.append(f"hub check {r['id']}: {status}{newer}")
            lines += [f"    {p}" for p in r["problems"]]
        ok = ok and all(not r["problems"] for r in results)
    lines += [f"problem: {p}" for p in problems]
    return CommandResult("registry", ok, lines, data, None if ok else "fix weightwright/models/registry.json")


def cmd_data(args: argparse.Namespace) -> CommandResult:
    from weightwright.data import fetch

    settings = _settings(args)
    if args.data_cmd == "list":
        rows = []
        for name, src in fetch.list_sources().items():
            try:
                rec = fetch.load_record(settings, name)
                state = f"fetched, {rec['n_items']} items"
            except WwError:
                rec, state = None, "not fetched"
            rows.append({"name": name, "repo_id": src["repo_id"], "licence": src["licence"], "state": state})
        lines = [f"{r['name']:<12} {r['licence']:<5} {r['state']:<24} {r['repo_id']}" for r in rows]
        missing = [r["name"] for r in rows if r["state"] == "not fetched"]
        return CommandResult(
            "data list", True, lines, {"datasets": rows}, "ww data fetch all" if missing else "ww doctor"
        )

    if args.data_cmd == "fetch":
        names = list(fetch.list_sources()) if args.names == ["all"] else args.names
        settings.ensure()
        records = []
        lines = []
        for name in names:
            rec = fetch.fetch_dataset(name, settings)
            records.append(rec)
            lines.append(
                f"{name}: {rec['n_items']} items, licence {rec['source']['licence']}, "
                f"ids sha256 {rec['ids_sha256'][:12]}…, {rec['missing_answers']} without extracted answer"
            )
        return CommandResult(
            "data fetch", True, lines, {"datasets": records}, "ww data overlap math-train math500"
        )

    if args.data_cmd == "overlap":
        from weightwright.data.normalize import overlap

        a = fetch.load_items(settings, args.a)
        b = fetch.load_items(settings, args.b)
        pairs = overlap(a, b)
        ok = not pairs
        lines = [f"{len(pairs)} identical questions between {args.a} ({len(a)}) and {args.b} ({len(b)})"]
        lines += [f"  {x} == {y}" for x, y in pairs[:20]]
        return CommandResult(
            "data overlap",
            ok,
            lines,
            {"a": args.a, "b": args.b, "n_overlap": len(pairs), "pairs": pairs},
            None if ok else "exclude the overlapping items from the development pool before splitting",
        )
    raise WwError(f"unknown data command {args.data_cmd!r}")


def _resolve_run(settings, run: str) -> Path:
    p = Path(run)
    if p.is_dir():
        return p
    candidate = settings.runs_dir / run
    if candidate.is_dir():
        return candidate
    raise WwError(
        f"run {run!r} not found", fix=f"pass a run folder path or a run id under {settings.runs_dir}"
    )


def cmd_verify(args: argparse.Namespace) -> CommandResult:
    from weightwright.provenance.run import verify_run

    settings = _settings(args)
    if args.all:
        paths = (
            sorted(p for p in settings.runs_dir.glob("*") if p.is_dir()) if settings.runs_dir.is_dir() else []
        )
        if not paths:
            raise WwError(f"no runs under {settings.runs_dir}", fix="run `ww dev dummy-run` to create one")
    elif args.run:
        paths = [_resolve_run(settings, args.run)]
    else:
        raise WwError("no run given", fix="use `ww verify RUN_ID_OR_PATH` or `ww verify --all`")
    reports = [verify_run(p) for p in paths]
    lines = []
    for r in reports:
        lines.append(
            f"{r.run_id}: {'OK' if r.ok else 'FAILED'} ({r.files_checked} files, fingerprint {r.fingerprint})"
        )
        lines += [f"    {p}" for p in r.problems]
    ok = all(r.ok for r in reports)
    return CommandResult(
        "verify",
        ok,
        lines,
        {"runs": [r.to_json() for r in reports]},
        None if ok else "do not use these results; find out what changed the files (see events.log)",
    )


def cmd_dev(args: argparse.Namespace) -> CommandResult:
    if args.dev_cmd == "dummy-run":
        from weightwright.provenance.dummy import make_dummy_run

        settings = _settings(args)
        settings.ensure()
        run, fingerprint = make_dummy_run(settings.runs_dir)
        return CommandResult(
            "dev dummy-run",
            True,
            [f"created and finalized {run.path}", f"fingerprint {fingerprint}"],
            {"run_id": run.run_id, "path": str(run.path), "fingerprint": fingerprint},
            f"ww verify {run.run_id}",
        )
    if args.dev_cmd == "licences":
        from weightwright.devtools.licences import audit_installed

        rows = audit_installed()
        flagged = [r for r in rows if r["verdict"] != "ok"]
        blocked = [r for r in rows if r["verdict"] == "blocked"]
        lines = [f"{len(rows)} installed distributions; {len(flagged)} need review, {len(blocked)} blocked"]
        lines += [f"  [{r['verdict']}] {r['name']} {r['version']}: {r['licence']}" for r in flagged]
        return CommandResult(
            "dev licences",
            not blocked,
            lines,
            {"distributions": rows},
            "record the review in docs/DEPENDENCIES.md" if flagged else None,
        )
    raise WwError(f"unknown dev command {args.dev_cmd!r}")


def cmd_model(args: argparse.Namespace) -> CommandResult:
    from weightwright.models.fetch import fetch_model, load_model_record

    settings = _settings(args)
    settings.ensure()
    if args.model_cmd == "fetch":
        rec = fetch_model(args.model_id, settings)
    else:
        rec = load_model_record(settings, args.model_id, verify=True)
    total = sum(f["size"] for f in rec["files"].values())
    lines = [
        f"{rec['id']}: {rec['repo_id']}@{rec['revision'][:12]} in {rec['path']}",
        f"{len(rec['files'])} files, {total / 1e9:.2f} GB",
        f"pinned files verified: {', '.join(rec['pinned_files_verified'])}",
    ]
    return CommandResult(f"model {args.model_cmd}", True, lines, rec, "ww doctor --gpu")


def _proof_root() -> Path:
    from weightwright.config.settings import repo_root

    root = repo_root()
    if root is None:
        raise WwError("the proof pack lives in the source checkout", fix="run `ww proof` from the repo")
    return root / "proof"


def cmd_proof(args: argparse.Namespace) -> CommandResult:
    from weightwright.provenance.proof import add_run, verify_proof

    proof_root = _proof_root()
    if args.proof_cmd == "add":
        settings = _settings(args)
        if args.phase_a:
            import json

            paths = []
            for p in sorted(settings.runs_dir.glob("*")):
                mf = p / "manifest.json"
                if mf.is_file() and json.loads(mf.read_text(encoding="utf-8")).get("phase") == "A":
                    paths.append(p)
        elif args.runs:
            paths = [_resolve_run(settings, r) for r in args.runs]
        else:
            raise WwError("no run given", fix="use `ww proof add RUN...` or `ww proof add --phase-a`")
        added = [add_run(p, proof_root) for p in paths]
        lines = [f"{a['run_id']}: {a['status']}, fingerprint {a['fingerprint'][:16]}…" for a in added]
        return CommandResult("proof add", True, lines, {"added": added}, "ww proof verify")
    rep = verify_proof(proof_root)
    lines = [f"{rep.runs_checked} runs checked: {'OK' if rep.ok else 'FAILED'}", *rep.problems]
    return CommandResult(
        "proof verify",
        rep.ok,
        lines,
        {"ok": rep.ok, "runs_checked": rep.runs_checked, "problems": rep.problems},
        None if rep.ok else "find out what changed the files in proof/ (git log -p proof/)",
    )


EXPERIMENTS = {
    "m2-parity": ("m2", "run_parity", "vLLM vs torch teacher-forced log-probabilities (prereg/M2.yaml)"),
    "m2-pilot": ("m2", "run_pilot_loops", "Qwen3.5-0.8B thinking-loop symptom + early-stop calibration data"),
    "m2-bench": ("m2", "run_bench", "generation and prefill throughput"),
    "m3-a2": ("a2", "run_a2", "A2 planted-defect test v1 (prereg/M3-A2.yaml; failed)"),
    "m3-a2v2": ("a2", "run_a2v2", "A2 planted-defect test v2 (prereg/M3-A2v2.yaml)"),
    "m4-aa": (
        "m4",
        "run_aa",
        "A/A noise run: base model twice, GSM8K calibration slice + guard (prereg/M4-AA.yaml)",
    ),
    "m6-suite-smoke": (
        "m6_suite",
        "run_suite_smoke",
        "M6.2: the evaluation suite on 40 dev items per task, thinking off and on; lengths, times, estimate (dev)",
    ),
    "m6-pilot": (
        "m6_pilot",
        "run_pilot",
        "M6 pilot: damage to repair in two coding fine-tunes, and simple merges (prereg/M6-pilot.yaml)",
    ),
    "m6-llama": (
        "m6_llama",
        "run_pilot",
        "M6 Llama pilot: Llama-3.2-3B math expert, gain/damage gate and simple merges (prereg/M6-llama.yaml)",
    ),
    "m6-llama-smoke": (
        "m6_llama",
        "run_smoke",
        "M6 Llama pilot dev smoke: base, fine-tune and one merge on 40 dev items per task (not evidence)",
    ),
    "m6-llama-final": (
        "m6_llama_final",
        "run_final",
        "M6 Llama final: candidate 1, base, merges and a control on the held-out items (prereg/M6-llama-final.yaml)",
    ),
    "m6-llama-final-smoke": (
        "m6_llama_final",
        "run_final_smoke",
        "M6 Llama final dev smoke: six models verified, two answer 16 dev items per task (not evidence)",
    ),
    "m6-gate2-llama-coding": (
        "m6_gate2",
        "run_llama_coding",
        "M6 gate 2, block 1: Llama-3.2-3B coding expert, gain/damage gate and two merges "
        "(prereg/M6-gate2-llama-coding.yaml)",
    ),
    "m6-gate2-llama-coding-smoke": (
        "m6_gate2",
        "run_llama_coding_smoke",
        "M6 gate 2 dev smoke: base, coding expert and one merge on 24 dev items per task (not evidence)",
    ),
    "m6-gate2-gemma": (
        "m6_gate2",
        "run_gemma",
        "M6 gate 2, block 1: gemma-2-2b-it coding and math experts, gain/damage gate and two merges "
        "(prereg/M6-gate2-gemma.yaml)",
    ),
    "m6-gate2-gemma-smoke": (
        "m6_gate2",
        "run_gemma_smoke",
        "M6 gate 2 dev smoke: Gemma base, two experts and one merge on 24 dev items per task (not evidence)",
    ),
    "m6-feasibility": (
        "m6",
        "run_feasibility",
        "M6.1: Qwen3.5-4B on this GPU: vLLM context limits, throughput, answer lengths, torch memory (dev)",
    ),
    "e2mini-final": (
        "e2mini",
        "run_final",
        "E2-mini final: open the sealed GSM8K test once for the base model and every closed campaign",
    ),
    "e2mini-final-smoke": (
        "e2mini",
        "run_final_smoke",
        "development check of the E2-mini final pipeline on smoke campaigns (calibration items; not evidence)",
    ),
}


def cmd_exp(args: argparse.Namespace) -> CommandResult:
    import importlib

    name = "m2-bench" if args.command == "bench" else args.exp_name
    module, func, _ = EXPERIMENTS[name]
    fn = getattr(importlib.import_module(f"weightwright.experiments.{module}"), func)
    run, results = fn(_settings(args))
    from weightwright.provenance.run import verify_run

    rep = verify_run(run.path)
    report = (run.path / "report.md").read_text(encoding="utf-8")
    lines = [
        f"run {run.run_id} finalized; verify {'OK' if rep.ok else 'FAILED'}; fingerprint {rep.fingerprint}"
    ]
    lines += ["", *report.splitlines()]
    return CommandResult(
        f"exp {name}", rep.ok, lines, {"run_id": run.run_id, "results": results}, f"ww verify {run.run_id}"
    )


def _planned(name: str) -> Callable[[argparse.Namespace], CommandResult]:
    milestone, what = PLANNED[name]

    def run(args: argparse.Namespace) -> CommandResult:
        return CommandResult(
            name,
            False,
            [f"`ww {name}` ({what}) is not built yet: planned for milestone {milestone} (docs/PLAN.md §10)."],
            {"planned_milestone": milestone},
            "ww doctor",
        )

    return run


# ---- parser ---------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-dir", help="data directory (overrides WEIGHTWRIGHT_DATA_DIR and the config file)"
    )
    common.add_argument("--json", action="store_true", help="print only the JSON block")

    p = argparse.ArgumentParser(
        prog="ww",
        description="Weightwright: a weight-space programming toolkit. Edits model weights without training, "
        "with an LLM editor and a verifiable before/after evidence trail.",
        parents=[common],
    )
    sub = p.add_subparsers(dest="command", metavar="COMMAND")

    s = sub.add_parser("version", parents=[common], help="print the version")
    s.set_defaults(func=cmd_version)

    s = sub.add_parser("doctor", parents=[common], help="check machine, engines and data directory")
    s.add_argument("--gpu", action="store_true", help="require the GPU stack (from milestone M2)")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("config", parents=[common], help="show settings or set the data directory")
    s.add_argument("--set-data-dir", metavar="PATH", help="store the data directory in the config file")
    s.set_defaults(func=cmd_config)

    s = sub.add_parser("registry", parents=[common], help="list pinned models and licence flags")
    s.add_argument("--check", action="store_true", help="re-check pins against the Hugging Face Hub (online)")
    s.set_defaults(func=cmd_registry)

    s = sub.add_parser("data", parents=[common], help="pinned datasets: list, fetch, overlap check")
    dsub = s.add_subparsers(dest="data_cmd", metavar="DATA_COMMAND", required=True)
    d = dsub.add_parser("list", parents=[common], help="list known datasets and whether they are fetched")
    d.set_defaults(func=cmd_data)
    d = dsub.add_parser("fetch", parents=[common], help="download, verify and normalize datasets")
    d.add_argument("names", nargs="+", help="dataset names, or 'all'")
    d.set_defaults(func=cmd_data)
    d = dsub.add_parser("overlap", parents=[common], help="find identical questions in two datasets")
    d.add_argument("a")
    d.add_argument("b")
    d.set_defaults(func=cmd_data)

    s = sub.add_parser("verify", parents=[common], help="re-check every hash of a run")
    s.add_argument("run", nargs="?", help="run id or run folder path")
    s.add_argument("--all", action="store_true", help="verify every run in the data directory")
    s.set_defaults(func=cmd_verify)

    s = sub.add_parser("proof", parents=[common], help="proof pack in the repo: add finished runs, verify")
    psub = s.add_subparsers(dest="proof_cmd", metavar="PROOF_COMMAND", required=True)
    d = psub.add_parser("add", parents=[common], help="copy a verified Phase A run's small files into proof/")
    d.add_argument("runs", nargs="*", help="run ids or run folder paths")
    d.add_argument("--phase-a", action="store_true", help="add every Phase A run in the data directory")
    d.set_defaults(func=cmd_proof)
    d = psub.add_parser(
        "verify", parents=[common], help="check every file in proof/ against its run's hashes"
    )
    d.set_defaults(func=cmd_proof)

    s = sub.add_parser("dev", parents=[common], help="developer helpers")
    dvs = s.add_subparsers(dest="dev_cmd", metavar="DEV_COMMAND", required=True)
    d = dvs.add_parser("dummy-run", parents=[common], help="create a small finalized run to test `ww verify`")
    d.set_defaults(func=cmd_dev)
    d = dvs.add_parser("licences", parents=[common], help="audit licences of every installed distribution")
    d.set_defaults(func=cmd_dev)

    s = sub.add_parser(
        "exp", parents=[common], help="Phase A experiments (need a committed pre-registration)"
    )
    s.add_argument("exp_name", choices=sorted(EXPERIMENTS))
    s.set_defaults(func=cmd_exp)

    s = sub.add_parser("bench", parents=[common], help="measure generation and prefill throughput (GPU)")
    s.set_defaults(func=cmd_exp)

    s = sub.add_parser("model", parents=[common], help="pinned model snapshots: fetch, verify")
    msub = s.add_subparsers(dest="model_cmd", metavar="MODEL_COMMAND", required=True)
    for name, text in (
        ("fetch", "download and verify a pinned model"),
        ("verify", "re-hash a fetched model"),
    ):
        d = msub.add_parser(name, parents=[common], help=text)
        d.add_argument("model_id")
        d.set_defaults(func=cmd_model)

    from weightwright.campaign.cli import add_parser as add_campaign_parser

    add_campaign_parser(sub, common)

    from weightwright.merge.cli import add_parser as add_merge_parser

    add_merge_parser(sub, common)

    from weightwright.bench.cli import add_parser as add_suite_parser

    add_suite_parser(sub, common)

    from weightwright.repair.cli import add_parser as add_repair_parser

    add_repair_parser(sub, common)

    for name, (milestone, what) in PLANNED.items():  # without help text, so not in the command list
        s = sub.add_parser(name, parents=[common], description=f"[{milestone}] {what}")
        s.set_defaults(func=_planned(name))
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    json_only = bool(getattr(args, "json", False))
    try:
        result = args.func(args)
    except WwError as exc:
        result = CommandResult(
            args.command, False, [f"error: {exc.message}"], {"error": exc.message, "fix": exc.fix}, exc.fix
        )
    _print(result.render(json_only=json_only))
    if result.data.get("planned_milestone"):
        return 2
    return 0 if result.ok else 1


def _print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:  # legacy Windows consoles
        sys.stdout.buffer.write((text + "\n").encode("utf-8", errors="replace"))


if __name__ == "__main__":
    raise SystemExit(main())
