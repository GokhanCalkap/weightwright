"""``ww campaign ...``: the campaign commands. Each prints a short summary, a JSON block and the
next step. GPU commands take the GPU lock, so two campaigns never share the GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from weightwright.errors import WwError
from weightwright.output import CommandResult

SMOKE = {
    "max_rounds": 1,
    "plateau_rounds": 1,
    "discovery_n": 8,
    "validation_n": 16,
    "seed_indices": [0, 1],
    "halving": [[2, 8], [1, 16]],
    "max_screened": 3,
    "prefill_budget": 2_000_000,
    "drift_n": 4,
    "guard_n": 8,
    "closedform_texts": 4,
}

# Files of the campaign run that the editor may read with `ww campaign show` (never per-item validation data).
SHOW_ALLOWED = ("diagnosis/", "analysis/", "candidates/", "artifacts/", "state.json", "campaign.json")


def _posix(path: str) -> str:
    """The editor types Windows paths (`programs\\x.py`) into ww.cmd; the command runs in WSL."""
    return path.replace("\\", "/")


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f} %"


def _open(args: argparse.Namespace):
    from weightwright.campaign.state import Campaign
    from weightwright.config.settings import load_settings

    return Campaign.open(load_settings(getattr(args, "data_dir", None)), args.campaign)


def _gpu(c: Any, what: str):
    from weightwright.campaign.state import gpu_lock

    return gpu_lock(c.settings, f"{what} ({c.run.run_id})")


def cmd_campaign(args: argparse.Namespace) -> CommandResult:
    sub = args.campaign_cmd
    fn = globals()[f"_c_{sub}"]
    return fn(args)


def _c_init(args):
    from weightwright.campaign.state import Campaign
    from weightwright.config.settings import load_settings

    settings = load_settings(getattr(args, "data_dir", None))
    if args.force_commit and not args.smoke:
        raise WwError("--force-commit needs --smoke (development only)")
    overrides = {**SMOKE, "force_commit": bool(args.force_commit)} if args.smoke else None
    c = Campaign.create(
        settings,
        args.arm,
        args.label,
        seed=args.seed,
        prereg_name=args.prereg,
        dev_overrides=overrides,
    )
    nxt = (
        f"ww campaign workspace --campaign {c.run.run_id} --path DIR   (then the operator starts the editor session)"
        if args.arm == "editor"
        else f"ww campaign auto --campaign {c.run.run_id}   (long: run in the background)"
    )
    lines = [f"campaign {c.run.run_id} started: arm {args.arm}, label {args.label}, phase {c.info['phase']}"]
    return CommandResult("campaign init", True, lines, {"campaign": c.run.run_id, **c.info}, nxt)


def _c_status(args):
    from weightwright.campaign.steps import status

    c = _open(args)
    s = status(c)
    b = s["budget"]
    lines = [
        f"{s['campaign']} ({s['arm']}, {s['label']}): {s['status']}"
        + (f", stop reason {s['stop_reason']}" if s["stop_reason"] else ""),
        f"version {s['version']} ({len(s['patches'])} committed edits); rounds {len(s['rounds'])} of "
        f"{b['max_rounds']}; no-gain streak {s['no_gain_streak']}",
        f"answers used: discovery {b['answers_used']['discovery']}, validation {b['answers_used']['validation']}, "
        f"guard {b['answers_used']['guard']}; prefill tokens {b['prefill_tokens']}",
    ]
    for r in s["rounds"]:
        lines.append(
            f"round {r['index']}: {r['status']}, outcome {r['outcome']}, screened {r['screened']}, "
            f"candidates {r['candidates']}, prefill {r['prefill_used']:,} of {b['prefill_budget_per_round']:,}"
        )
    return CommandResult("campaign status", True, lines, s, s["next"])


def _c_round(args):
    from weightwright.campaign.steps import VllmEvaluator, start_round

    c = _open(args)
    with _gpu(c, "campaign round"):
        out = start_round(c, VllmEvaluator(c))
    lines = [
        f"round {out['round']} discovery: {out['items']} items × {out['samples_per_item']} answers from version "
        f"{out['version']}",
        f"accuracy {_pct(out['accuracy']['mean'])} (SE {_pct(out['accuracy']['se'])}), cut "
        f"{_pct(out['cut_share']['mean'])}, finished-answer accuracy {_pct(out['accuracy_finished_answers'])}",
        f"items: {out['all_wrong']} all wrong, {out['mixed']} mixed, {out['all_right']} all right",
    ]
    return CommandResult(
        "campaign round",
        True,
        lines,
        out,
        "ww campaign discovery (read the answers), then ww campaign diagnose components|contrast",
    )


def _c_discovery(args):
    from weightwright.campaign.data import reference_text
    from weightwright.campaign.steps import discovery_answers, round_discovery_items

    c = _open(args)
    rnd = c.current_round(require_open=False)
    r = rnd["index"]
    summary = c.run.read_json(f"rounds/r{r}/discovery_summary.json")
    if not args.item:
        rows = summary["items"]
        lines = [f"round {r}: {len(rows)} discovery items (correct/samples, cut, mean tokens), hardest first"]
        lines += [
            f"{x['id']}: {x['correct']}/{x['samples']}, cut {x['cut']}, {x['mean_tokens']} tok" for x in rows
        ]
        return CommandResult(
            "campaign discovery",
            True,
            lines,
            summary["overall"],
            "ww campaign discovery --item ID to read one item's question, reference and answers",
        )
    items = {it["id"]: it for it in round_discovery_items(c, r)}
    if args.item not in items:
        raise WwError(f"{args.item} is not a discovery item of round {r}")
    it = items[args.item]
    answers = discovery_answers(c, r)[args.item]
    cap = args.max_chars

    def clip(t: str) -> str:
        return (
            t
            if cap <= 0 or len(t) <= cap
            else t[: cap // 2] + f"\n…[{len(t) - cap} chars cut]…\n" + t[-cap // 2 :]
        )

    lines = [
        f"QUESTION: {it['question']}",
        f"REFERENCE ANSWER: {it['answer']}",
        f"REFERENCE SOLUTION: {reference_text(it)}",
    ]
    for a in answers:
        lines.append(
            f"--- attempt {a['slot']}: {'CORRECT' if a['correct'] else 'WRONG'}, pred {a['pred']!r}, "
            f"{a['n_tokens']} tokens, {'CUT' if a['cut'] else a['finish']}"
        )
        lines.append(clip(a["text"]))
    data = {
        "id": args.item,
        "answer": it["answer"],
        "attempts": [{k: a[k] for k in ("slot", "correct", "pred", "n_tokens", "cut")} for a in answers],
    }
    return CommandResult("campaign discovery", True, lines, data, "ww campaign diagnose components|contrast")


def _table_lines(rows: list[dict], keys: list[str]) -> list[str]:
    def f(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    return [" | ".join(f"{k}={f(r.get(k))}" for k in keys) for r in rows]


def _c_diagnose(args):
    from weightwright.campaign import diagnose

    c = _open(args)
    with _gpu(c, "campaign diagnose"):
        if args.kind == "components":
            out = diagnose.components(c, source=args.source, max_texts=args.max_texts)
            keys = ["rank", "component", "score", "se", "z", "dla"]
        else:
            out = diagnose.contrast(c, max_items=args.max_items)
            keys = ["component", "diff_norm", "z", "items"]
    lines = [out["how_to_read"], f"prefill tokens: {out['prefill_tokens']:,}; artifact: {out['artifact']}"]
    lines += _table_lines(out["top"], keys)
    data = {k: v for k, v in out.items() if k != "all"}
    return CommandResult(
        f"campaign diagnose {args.kind}",
        True,
        lines,
        data,
        f"full table: ww campaign show {out['saved']}; write an edit program and run ww campaign candidate FILE",
    )


def _c_analyze(args):
    from weightwright.campaign import diagnose

    c = _open(args)
    with _gpu(c, "campaign analyze"):
        out = diagnose.analyze(c, _posix(args.script))
    ok = out["error"] is None
    lines = [f"prefill tokens: {out['prefill_tokens']:,}; artifacts: {out['artifacts']}"]
    if not ok:
        lines.append(f"error: {out['error']}")
    return CommandResult("campaign analyze", ok, lines, out, "ww campaign candidate PROGRAM.py")


def _c_candidate(args):
    from weightwright.campaign.proposers import candidate_from_program

    c = _open(args)
    with _gpu(c, "campaign candidate"):
        rec = candidate_from_program(c, _posix(args.program))
    sc = rec["screen"]
    lines = [
        f"{rec['id']} ({rec['name']}, {rec['mode']}): {rec['status']}",
        f"size: {rec['size']['tensors']} tensors, {rec['size']['weights_changed']:,} weights changed, "
        f"delta Frobenius {rec['size']['delta_frobenius']:.4g}",
        f"KL vs current version {sc['kl_step']['mean']:.4g} (limit {c.config.kl_limit_step}), vs base "
        f"{sc['kl_total']['mean']:.4g} (limit {c.config.kl_limit_total}) nats/token",
    ]
    if "proxy_nll_change" in sc:
        p = sc["proxy_nll_change"]
        lines.append(f"NLL change on discovery reference solutions {p['mean']:+.4g} (SE {p['se']:.2g})")
    st = c.state()
    nxt = f"ww campaign validate (screened candidates: {st['rounds'][-1]['candidates']})"
    return CommandResult("campaign candidate", rec["status"] == "screened", lines, rec, nxt)


def _c_drop(args):
    from weightwright.campaign.steps import drop_candidate

    c = _open(args)
    drop_candidate(c, args.candidate)
    return CommandResult("campaign drop", True, [f"dropped {args.candidate}"], {}, "ww campaign status")


def _c_validate(args):
    from weightwright.campaign.steps import VllmEvaluator, validate_round

    c = _open(args)
    with _gpu(c, "campaign validate"):
        out = validate_round(c, VllmEvaluator(c))
    lines = [f"round {out['round']}: {out['outcome']}"]
    for s in out["stages"]:
        lines.append(f"stage {s['stage']} ({s['items']} items):")
        for x in s["ranking"]:
            lines.append(
                f"  {x['candidate']}: gain {100 * x['diff']:+.2f} pts (SE {100 * x['se']:.2f}, 95 % CI "
                f"{100 * x['ci'][0]:+.2f} to {100 * x['ci'][1]:+.2f}); base {_pct(x['mean_a'])}"
            )
    if out.get("guard"):
        g = out["guard"]
        lines.append(
            f"guard: {100 * g['diff']:+.2f} pts (SE {100 * g['se']:.2f}) vs base; regressed: {g['regressed']}"
        )
    lines.append(f"version now {out['version_after']}; stop: {out['stop_reason']}")
    nxt = "campaign ended; tell the operator" if out["stop_reason"] else "ww campaign round"
    return CommandResult("campaign validate", True, lines, out, nxt)


def _c_end(args):
    from weightwright.campaign.steps import end_campaign

    c = _open(args)
    s = end_campaign(c, args.reason)
    return CommandResult(
        "campaign end",
        True,
        [f"ended at version {s['version']}: {args.reason}"],
        s,
        "the operator's session closes the campaign and runs the final test",
    )


def _c_close(args):
    from weightwright.campaign.steps import close_campaign

    c = _open(args)
    out = close_campaign(c, args.transcript, args.note)
    return CommandResult(
        "campaign close",
        True,
        [f"{out['run_id']} finalized, fingerprint {out['fingerprint']}"],
        {"run_id": out["run_id"], "fingerprint": out["fingerprint"]},
        f"ww verify {out['run_id']}",
    )


def _c_auto(args):
    from weightwright.campaign.proposers import run_auto
    from weightwright.campaign.steps import VllmEvaluator

    c = _open(args)
    out = run_auto(c, VllmEvaluator(c))
    lines = [
        f"{out['run_id']}: {len(out['rounds'])} rounds, final version {out['final_version']}, "
        f"stop {out['stop_reason']}, fingerprint {out['fingerprint']}"
    ]
    return CommandResult(
        "campaign auto",
        True,
        lines,
        {k: out[k] for k in ("run_id", "fingerprint")},
        f"ww verify {out['run_id']}",
    )


def _c_show(args):
    c = _open(args)
    rel = args.file.replace("\\", "/")
    if rel.startswith("/") or ".." in rel.split("/") or not rel.startswith(SHOW_ALLOWED):
        raise WwError(f"`show` reads only {', '.join(SHOW_ALLOWED)} of the campaign")
    p = c.run.path / rel
    if p.is_dir():
        files = sorted(x.relative_to(c.run.path).as_posix() for x in p.rglob("*") if x.is_file())
        return CommandResult("campaign show", True, files, {"files": files}, None)
    if not p.is_file():
        raise WwError(f"no file {rel} in the campaign")
    if p.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(p), framework="pt") as f:
            keys = {k: list(f.get_slice(k).get_shape()) for k in f.keys()}  # noqa: SIM118
            meta = f.metadata()
        return CommandResult(
            "campaign show",
            True,
            [f"{k}: {v}" for k, v in keys.items()],
            {"tensors": keys, "metadata": meta},
            None,
        )
    text = p.read_text(encoding="utf-8")
    data = json.loads(text) if p.suffix == ".json" else {"text": text}
    return CommandResult("campaign show", True, [] if p.suffix == ".json" else text.splitlines(), data, None)


def _c_workspace(args):
    from weightwright.campaign.workspace import make_workspace

    c = _open(args)
    out = make_workspace(c, Path(args.path), args.brief)
    return CommandResult(
        "campaign workspace",
        True,
        [f"workspace ready: {out['path']}"],
        out,
        "the operator opens a fresh coding-agent session in that folder",
    )


def add_parser(sub: Any, common: argparse.ArgumentParser) -> None:
    s = sub.add_parser("campaign", parents=[common], help="edit campaigns: rounds, diagnosis, candidates")
    cs = s.add_subparsers(dest="campaign_cmd", metavar="CAMPAIGN_COMMAND", required=True)
    camp = argparse.ArgumentParser(add_help=False)
    camp.add_argument("--campaign", help="campaign run id (default: $WW_CAMPAIGN)")

    def add(name: str, help_: str) -> argparse.ArgumentParser:
        p = cs.add_parser(name, parents=[common, camp] if name != "init" else [common], help=help_)
        p.set_defaults(func=cmd_campaign)
        return p

    p = add("init", "start a campaign under a locked pre-registration")
    p.add_argument("--arm", required=True, choices=["editor", "blind", "closedform"])
    p.add_argument("--label", required=True, help="for example editor-1, blind-1")
    p.add_argument("--seed", help="arm seed (blind, closedform)")
    p.add_argument("--prereg", required=True, help="pre-registration name: prereg/<NAME>.yaml")
    p.add_argument(
        "--smoke", action="store_true", help="tiny phase=dev campaign to test the pipeline (no evidence)"
    )
    p.add_argument(
        "--force-commit",
        action="store_true",
        help="with --smoke: commit the validation winner whatever its CI, to test commit, guard and final",
    )
    add("status", "campaign state, budget used and the next step")
    add("round", "R1: start the next round (discovery answers from the current version)")
    p = add("discovery", "the round's discovery items, or one item's question, reference and answers")
    p.add_argument("--item")
    p.add_argument("--max-chars", type=int, default=6000, help="clip long answers (0 = full text)")
    p = add("diagnose", "R4: components (attribution) or contrast (correct vs wrong answers)")
    p.add_argument("kind", choices=["components", "contrast"])
    p.add_argument("--source", default="reference", choices=["reference", "self"])
    p.add_argument("--max-texts", type=int, default=32)
    p.add_argument("--max-items", type=int, default=32)
    p = add("analyze", "run your own analysis script (prefill only, counted against the round's budget)")
    p.add_argument("script")
    p = add("candidate", "R5/R6: run an edit program, store the candidate and screen it")
    p.add_argument("program")
    p = add("drop", "remove a screened candidate from this round's validation")
    p.add_argument("candidate")
    add("validate", "R7-R9: successive halving, commit rule, guard (long)")
    p = add("end", "end the campaign now")
    p.add_argument("--reason", default="editor ended the campaign")
    p = add("close", "operator: store the transcript and finalize the campaign run")
    p.add_argument("--transcript")
    p.add_argument("--note")
    add("auto", "run a whole blind or closed-form campaign (long)")
    p = add("show", "print a diagnosis, analysis, candidate or artifact file of the campaign")
    p.add_argument("file")
    p = add("workspace", "operator: make the editor's workspace folder with the brief")
    p.add_argument("--path", required=True)
    p.add_argument("--brief", required=True, help="the editor brief committed with the pre-registration")
