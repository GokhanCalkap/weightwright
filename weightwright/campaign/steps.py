"""Campaign steps: round data (R1), candidates and screening (R5, R6), validation by successive
halving (R7), commit (R8), guard (R9), the stopping rule, and end/close.

Generation goes through an ``Evaluator`` so the logic can be tested without a GPU. ``VllmEvaluator`` exports the
version's checkpoint, runs the vLLM worker, grades the answers, records everything in the run and deletes the
exported checkpoint (logging its hashes). A finished evaluation is read back from its graded file, so an
interrupted step resumes without spending the same answers twice.

What the editor sees from validation is aggregate only: per candidate the paired gain, its SE and
CI, and the halving decisions; never per-item validation results.
"""

from __future__ import annotations

import json
import shutil
import statistics
from collections.abc import Sequence
from typing import Any, Protocol

from weightwright.campaign.candidates import load_candidate, save_candidate, update_candidate
from weightwright.campaign.data import round_slices
from weightwright.campaign.state import Campaign
from weightwright.campaign.versions import export_version, realize, tensors_at
from weightwright.domains.pack import GSM8K_NO_THINKING, MATH_GUARD_NO_THINKING, DomainPack
from weightwright.edits.patch import Patch
from weightwright.errors import WwError
from weightwright.eval import stats
from weightwright.eval.evaluate import summarize


class Evaluator(Protocol):
    def run(
        self,
        name: str,
        version: int,
        candidate: str | None,
        items: list[dict[str, Any]],
        seed_indices: Sequence[int],
        pack: DomainPack,
    ) -> list[dict[str, Any]]: ...


def read_graded(c: Campaign, name: str) -> list[dict[str, Any]] | None:
    p = c.run.path / f"outputs/{name}_graded.jsonl"
    if not p.is_file():
        return None
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class VllmEvaluator:
    def __init__(self, c: Campaign):
        self.c = c
        self._tok = None

    def _tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(str(self.c.base_dir), local_files_only=True)
        return self._tok

    def run(self, name, version, candidate, items, seed_indices, pack):
        from weightwright.eval.evaluate import evaluate
        from weightwright.sysinfo import memory_snapshot

        done = read_graded(self.c, name)
        if done is not None:
            return done
        c = self.c
        c.run.log("resources", at=f"before {name}", **memory_snapshot())
        if version == 0 and candidate is None:
            rows = evaluate(c.run, name, pack, self._tokenizer(), c.base_dir, items, list(seed_indices))
            c.run.log("resources", at=f"after {name}", **memory_snapshot())
            return rows
        out = c.settings.cache_dir / "campaigns" / c.run.run_id / name
        if out.exists():
            shutil.rmtree(out)
        diffs = load_candidate(c.run.path, candidate)[2] if candidate else None
        info = export_version(c.stack, c.base_dir, version, out, diffs)
        c.run.log("checkpoint_exported", name=name, version=version, candidate=candidate, files=info["files"])
        try:
            rows = evaluate(c.run, name, pack, self._tokenizer(), out, items, list(seed_indices))
            c.run.log("resources", at=f"after {name}", **memory_snapshot())
            return rows
        finally:
            shutil.rmtree(out, ignore_errors=True)
            c.run.log(
                "checkpoint_deleted",
                path=str(out),
                files=info["files"],
                reason="exported only for this evaluation; rebuilt from the patch stack when needed",
            )


# ---- R1: round data -----------------------------------------------------------------------------------------------
def discovery_summary(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    s = summarize(rows)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r)
    items = []
    for iid, rs in by.items():
        items.append(
            {
                "id": iid,
                "correct": sum(bool(r["correct"]) for r in rs),
                "samples": len(rs),
                "cut": sum(bool(r["cut"]) for r in rs),
                "mean_tokens": round(statistics.fmean(r["n_tokens"] for r in rs)),
            }
        )
    items.sort(key=lambda x: (x["correct"], -x["cut"], x["id"]))
    return {
        "overall": {
            "items": len(items),
            "samples_per_item": k,
            "accuracy": s["accuracy"],
            "cut_share": s["cut_share"],
            "accuracy_finished_answers": s["accuracy_finished_answers"],
            "tokens": s["tokens"],
            "format": s["format"],
            "all_wrong": sum(x["correct"] == 0 for x in items),
            "mixed": sum(0 < x["correct"] < x["samples"] for x in items),
            "all_right": sum(x["correct"] == x["samples"] for x in items),
        },
        "items": items,
    }


def start_round(c: Campaign, ev: Evaluator) -> dict[str, Any]:
    st = c.require_open()
    cfg = c.config
    if st["rounds"] and st["rounds"][-1]["status"] not in ("done", "discovery"):
        raise WwError(
            f"round {st['rounds'][-1]['index']} is still open",
            fix="validate it with `ww campaign validate` (or end the campaign)",
        )
    resuming = bool(st["rounds"]) and st["rounds"][-1]["status"] == "discovery"
    r = st["rounds"][-1]["index"] if resuming else len(st["rounds"]) + 1
    if r > cfg.max_rounds:
        raise WwError(f"the campaign allows {cfg.max_rounds} rounds")
    sl = round_slices(c.data.dev_ids(), cfg, r)
    if not resuming:
        c.run.write_json(f"rounds/r{r}/items.json", sl)
        st["rounds"].append(
            {
                "index": r,
                "status": "discovery",
                "version_at_start": st["version"],
                "prefill_used": 0,
                "screened": 0,
                "candidates": [],
                "analyses": 0,
                "outcome": None,
            }
        )
        c.save_state(st)
        c.run.log("round_started", round=r, version=st["version"])
    rows = ev.run(
        f"r{r}_discovery",
        st["version"],
        None,
        c.data.gsm(sl["discovery"]),
        cfg.seed_indices,
        GSM8K_NO_THINKING,
    )
    summary = discovery_summary(rows, len(cfg.seed_indices))
    c.run.write_json(f"rounds/r{r}/discovery_summary.json", summary)
    st = c.state()
    st["rounds"][-1]["status"] = "open"
    st["rounds"][-1]["discovery"] = {
        k: summary["overall"][k] for k in ("accuracy", "cut_share", "all_wrong", "mixed", "all_right")
    }
    c.save_state(st)
    return {"round": r, "version": st["version"], **summary["overall"]}


def discovery_answers(c: Campaign, r: int) -> dict[str, list[dict[str, Any]]]:
    """Raw discovery answers of round r (texts) joined with their grades, by item id."""
    graded = {(g["id"], g["slot"]): g for g in read_graded(c, f"r{r}_discovery") or []}
    out: dict[str, list[dict[str, Any]]] = {}
    with open(c.run.path / f"outputs/r{r}_discovery.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                g = graded[(row["id"], row["sample"])]
                out.setdefault(row["id"], []).append({**g, "text": row["text"]})
    for v in out.values():
        v.sort(key=lambda x: x["slot"])
    return out


def round_discovery_items(c: Campaign, r: int) -> list[dict[str, Any]]:
    return c.data.gsm(c.run.read_json(f"rounds/r{r}/items.json")["discovery"])


# ---- R5/R6: candidates ------------------------------------------------------------------------------------------
def new_candidate(
    c: Campaign,
    patch: Patch,
    meta: dict[str, Any],
    source: str | None,
    screener: Any,
) -> dict[str, Any]:
    """Realize a candidate on the current version, store it and screen it (``screener(diffs) -> metrics``)."""
    st = c.require_open()
    rnd = c.current_round(st)
    cfg = c.config
    if rnd["screened"] >= cfg.max_screened:
        raise WwError(
            f"this round's screening budget is used up ({cfg.max_screened} candidates)",
            fix="validate the candidates you have with `ww campaign validate`",
        )
    diffs = realize(c.stack, c.base_dir, st["version"], patch, meta.get("lifted"))
    cid = f"r{rnd['index']}-c{rnd['screened'] + 1}"
    record = save_candidate(
        c.run, cid, {**meta, "round": rnd["index"], "version": st["version"]}, patch, diffs, source
    )
    st = c.state()
    st["rounds"][-1]["screened"] += 1
    c.save_state(st)
    screen = screener(diffs)
    ok = screen["kl_step"]["mean"] <= cfg.kl_limit_step and screen["kl_total"]["mean"] <= cfg.kl_limit_total
    status = "screened" if ok else "rejected_kl"
    record = update_candidate(c.run, cid, screen=screen, status=status)
    st = c.state()
    if ok:
        st["rounds"][-1]["candidates"].append(cid)
    c.save_state(st)
    c.run.log(
        "candidate_screened",
        candidate=cid,
        status=status,
        kl_step=screen["kl_step"]["mean"],
        kl_total=screen["kl_total"]["mean"],
    )
    return record


def drop_candidate(c: Campaign, cid: str) -> None:
    st = c.require_open()
    rnd = c.current_round(st)
    if cid not in rnd["candidates"]:
        raise WwError(f"{cid} is not a screened candidate of round {rnd['index']}")
    rnd["candidates"].remove(cid)
    c.save_state(st)
    update_candidate(c.run, cid, status="dropped")
    c.run.log("candidate_dropped", candidate=cid)


# ---- R7-R9: validation, commit, guard ---------------------------------------------------------------------------
def _cmp(base: list[dict], cand: list[dict], alpha: float) -> dict[str, Any]:
    p = stats.paired(stats.item_means(base), stats.item_means(cand), alpha)
    return {k: p[k] for k in ("n_items", "mean_a", "mean_b", "diff", "se", "ci", "items_changed")}


def validate_round(c: Campaign, ev: Evaluator) -> dict[str, Any]:
    """Successive halving over the round's screened candidates, then the commit rule and the guard."""
    st = c.require_open()
    rnd = c.current_round(st, require_open=False)
    if rnd["status"] not in ("open", "validating"):
        raise WwError(
            f"round {rnd['index']} is {rnd['status']}", fix="start the next round: ww campaign round"
        )
    cfg = c.config
    # The round's starting version, not the current one: a job killed after the commit (during the guard) resumes
    # here with the stack one patch higher.
    r, version = rnd["index"], rnd.get("version_at_start", st["version"])
    cands = list(rnd["candidates"])
    if len(cands) > cfg.max_candidates:
        raise WwError(
            f"{len(cands)} screened candidates; validation takes at most {cfg.max_candidates}",
            fix="drop some with `ww campaign drop CANDIDATE`",
        )
    result: dict[str, Any] = {"round": r, "version_before": version, "candidates": cands, "stages": []}
    if not cands:
        result.update(outcome="no_candidates", winner=None)
        return _finish_round(c, result, committed=False)
    val_items = c.data.gsm(c.run.read_json(f"rounds/r{r}/items.json")["validation"])
    rnd["status"] = "validating"
    c.save_state(st)
    base_rows: list[dict] = []
    cand_rows: dict[str, list[dict]] = {cid: [] for cid in cands}
    alive, prev = cands, 0
    for s, (keep, n_items) in enumerate(cfg.halving, start=1):
        alive = alive[:keep]
        chunk = val_items[prev:n_items]
        base_rows += ev.run(f"r{r}_val_base_s{s}", version, None, chunk, cfg.seed_indices, GSM8K_NO_THINKING)
        rows = []
        for cid in alive:
            cand_rows[cid] += ev.run(
                f"r{r}_val_{cid}_s{s}", version, cid, chunk, cfg.seed_indices, GSM8K_NO_THINKING
            )
            rows.append({"candidate": cid, **_cmp(base_rows, cand_rows[cid], cfg.alpha)})
        order = {cid: i for i, cid in enumerate(cands)}
        rows.sort(key=lambda x: (-x["diff"], order[x["candidate"]]))
        alive = [x["candidate"] for x in rows]
        result["stages"].append({"stage": s, "items": n_items, "kept": len(rows), "ranking": rows})
        prev = n_items
    winner = result["stages"][-1]["ranking"][0]
    result["winner"] = winner
    result["commit_rule"] = (
        f"commit if the lower {100 * (1 - cfg.alpha):.0f} % CI bound of the winner's gain > 0"
    )
    if winner["ci"][0] <= 0:
        if not cfg.force_commit:
            result["outcome"] = "no_gain"
            return _finish_round(c, result, committed=False)
        result["forced_commit"] = True  # development smoke only (refused in Phase A)
    stack = c.stack
    if (
        c.state()["version"] == version + 1
        and stack.meta(version + 1)["extra"].get("candidate") == winner["candidate"]
    ):
        version_id = stack.entry(version + 1)[
            "version_id"
        ]  # committed before the job stopped; resume at the guard
        c.run.log("commit_resumed", candidate=winner["candidate"], version=version + 1)
    else:
        version_id = commit_candidate(c, winner["candidate"], {"validation": winner, "round": r})[
            "version_id"
        ]
    result["committed_version_id"] = version_id
    guard = run_guard(c, ev, version + 1, r)
    result["guard"] = guard
    if guard["regressed"]:
        remove_top_patch(c, reason="guard regression")
        result["outcome"] = "guard_rejected"
        return _finish_round(c, result, committed=False)
    result["outcome"] = "committed"
    return _finish_round(c, result, committed=True)


def commit_candidate(c: Campaign, cid: str, extra: dict[str, Any]) -> dict[str, Any]:
    st = c.state()
    record, patch, diffs, source = load_candidate(c.run.path, cid)
    if record["version"] != st["version"]:
        raise WwError(f"{cid} was made for version {record['version']}, the campaign is at {st['version']}")
    stack = c.stack
    weights = tensors_at(stack, c.base_dir, st["version"], [d.tensor for d in diffs])
    meta = stack.commit(
        weights,
        patch,
        name=record["name"],
        rationale=record["rationale"],
        mode=record["mode"],
        lifted=record.get("lifted"),
        program_source=source,
        extra={"candidate": cid, **extra},
        realized=diffs,
    )
    pdir = stack.entry(len(stack))["dir"]
    for f in sorted((stack.path / pdir).iterdir()):
        c.run.record_file(f"patches/{pdir}/{f.name}")
    c.run.record_file("patches/stack.json")
    st["version"] = len(stack)
    c.save_state(st)
    update_candidate(c.run, cid, status="committed", version_id=meta["version_id"])
    c.run.log("patch_committed", candidate=cid, version=st["version"], version_id=meta["version_id"])
    return meta


def remove_top_patch(c: Campaign, reason: str) -> None:
    stack = c.stack
    top = stack.entry(len(stack))
    meta = stack.meta(len(stack))
    stack.pop()
    c.run.record_file("patches/stack.json")
    st = c.state()
    st["version"] = len(stack)
    c.save_state(st)
    update_candidate(c.run, meta["extra"]["candidate"], status="removed", removed_reason=reason)
    c.run.log(
        "patch_removed", dir=top["dir"], version_id=top["version_id"], files=meta["files"], reason=reason
    )


def run_guard(c: Campaign, ev: Evaluator, version: int, r: int) -> dict[str, Any]:
    """Guard set (other math, thinking off): v(r) vs the base model with the same seeds. A regression is a 95 %
    CI entirely below zero."""
    cfg = c.config
    items = c.data.guard(cfg)
    g0 = ev.run("guard_v0", 0, None, items, cfg.guard_seed_indices, MATH_GUARD_NO_THINKING)
    gv = ev.run(
        f"guard_r{r}_v{version}", version, None, items, cfg.guard_seed_indices, MATH_GUARD_NO_THINKING
    )
    cmp = _cmp(g0, gv, cfg.alpha)
    cut0 = stats.clustered_mean(g0, "cut")["mean"]
    cutv = stats.clustered_mean(gv, "cut")["mean"]
    return {**cmp, "cut_share_base": cut0, "cut_share_version": cutv, "regressed": cmp["ci"][1] < 0}


def _finish_round(c: Campaign, result: dict[str, Any], committed: bool) -> dict[str, Any]:
    st = c.state()
    cfg = c.config
    r = result["round"]
    c.run.write_json(f"rounds/r{r}/validation.json", result)
    rnd = st["rounds"][-1]
    rnd["status"] = "done"
    rnd["outcome"] = result["outcome"]
    rnd["validation"] = {
        "winner": result.get("winner"),
        "stages": [
            {"stage": s["stage"], "items": s["items"], "ranking": s["ranking"]} for s in result["stages"]
        ],
        "guard": result.get("guard"),
    }
    st["no_gain_streak"] = 0 if committed else st["no_gain_streak"] + 1
    stop = None
    if st["no_gain_streak"] >= cfg.plateau_rounds:
        stop = "plateau"
    elif r >= cfg.max_rounds:
        stop = "max_rounds"
    else:
        try:
            round_slices(c.data.dev_ids(), cfg, r + 1)
        except WwError:
            stop = "pool_exhausted"
    if stop:
        st["status"] = "ended"
        st["stop_reason"] = stop
    c.save_state(st)
    c.run.log("round_finished", round=r, outcome=result["outcome"], version=st["version"], stop=stop)
    result["stop_reason"] = stop
    result["version_after"] = st["version"]
    return result


# ---- end and close ------------------------------------------------------------------------------------------------
def end_campaign(c: Campaign, reason: str) -> dict[str, Any]:
    st = c.require_open()
    if st["rounds"] and st["rounds"][-1]["status"] != "done":
        rnd = st["rounds"][-1]
        rnd["status"] = "done"
        rnd["outcome"] = "abandoned"
        for cid in rnd["candidates"]:
            update_candidate(c.run, cid, status="abandoned")
    st["status"] = "ended"
    st["stop_reason"] = reason
    c.save_state(st)
    c.run.log("campaign_ended", reason=reason, version=st["version"])
    return status(c)


def status(c: Campaign) -> dict[str, Any]:
    st = c.state()
    cfg = c.config
    stack = c.stack
    used = c.answers_used()
    out = {
        "campaign": c.run.run_id,
        "arm": c.arm,
        "label": c.info["label"],
        "status": st["status"],
        "stop_reason": st["stop_reason"],
        "version": st["version"],
        "version_id": stack.version_ids()[st["version"]],
        "patches": [
            {"index": e["index"], "name": e["name"], "mode": stack.meta(e["index"])["mode"]}
            for e in stack.doc()["patches"]
        ],
        "rounds": [
            {
                k: r.get(k)
                for k in ("index", "status", "outcome", "discovery", "screened", "candidates", "prefill_used")
            }
            for r in st["rounds"]
        ],
        "no_gain_streak": st["no_gain_streak"],
        "budget": {
            "max_rounds": cfg.max_rounds,
            "answers_used": used,
            "answers_per_round": cfg.answers_per_round(),
            "prefill_tokens": st["prefill_tokens"],
            "prefill_budget_per_round": cfg.prefill_budget,
            "max_screened_per_round": cfg.max_screened,
            "max_candidates_in_validation": cfg.max_candidates,
        },
    }
    out["next"] = next_step(st, cfg)
    return out


def next_step(st: dict[str, Any], cfg: Any) -> str:
    if st["status"] != "open":
        return "the campaign has ended; the operator's session closes it and runs the final test"
    if not st["rounds"] or st["rounds"][-1]["status"] == "done":
        return "ww campaign round"
    rnd = st["rounds"][-1]
    if rnd["status"] == "discovery":
        return "ww campaign round   (resumes the interrupted discovery generation)"
    if rnd["status"] == "validating":
        return "ww campaign validate   (resumes the interrupted validation)"
    if not rnd["candidates"]:
        return (
            "diagnose (ww campaign diagnose ...), then add candidates with ww campaign candidate PROGRAM.py"
        )
    return (
        f"add more candidates (up to {cfg.max_candidates} screened) or run ww campaign validate "
        "(long: run it in the background)"
    )


def _workspace_notes(c: Campaign):
    """The editor's NOTES.md in the campaign's workspace (the brief says the notes stay with the campaign)."""
    from pathlib import Path

    path = None
    for line in (c.run.path / "events.log").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["event"] == "workspace_created":
            path = e["data"].get("local_path")
    if not path:
        return None
    notes = Path(path) / "NOTES.md"
    return notes if notes.is_file() else None


def close_campaign(c: Campaign, transcript: str | None, note: str | None = None) -> dict[str, Any]:
    """Store the editor transcript (editor arm), write results and report, and finalize the run."""
    from pathlib import Path

    from weightwright.experiments.common import write_report

    st = c.state()
    if st["status"] != "ended":
        raise WwError("the campaign has not ended", fix="end it first (`ww campaign end`)")
    if transcript:
        data = Path(transcript).read_bytes()
        c.run.write_bytes("editor_transcript.jsonl", data)
    elif c.arm == "editor" and c.info["phase"] == "A" and not note:
        raise WwError(
            "an editor campaign needs its transcript (docs/PLAN.md §3)",
            fix="pass --transcript PATH (the editor's agent session file), or --note why it is missing",
        )
    if note:
        c.run.log("close_note", note=note)
    notes = _workspace_notes(c)
    if notes is not None:
        c.run.write_bytes("editor_notes.md", notes.read_bytes())
    summ = status(c)
    rounds = []
    for r in st["rounds"]:
        v = c.run.path / f"rounds/r{r['index']}/validation.json"
        rounds.append(
            {
                "index": r["index"],
                "outcome": r["outcome"],
                "validation": json.loads(v.read_text(encoding="utf-8")) if v.is_file() else None,
            }
        )
    results = {
        "experiment": "campaign",
        "arm": c.arm,
        "label": c.info["label"],
        "seed": c.info["seed"],
        "final_version": st["version"],
        "final_version_id": summ["version_id"],
        "stop_reason": st["stop_reason"],
        "rounds": rounds,
        "patches": [c.stack.meta(e["index"]) for e in c.stack.doc()["patches"]],
        "budget_used": summ["budget"],
        "stack_problems": c.stack.verify(),
    }
    lines = [
        f"Arm **{c.arm}** ({c.info['label']}), stop reason: {st['stop_reason']}, final version "
        f"{st['version']} (`{summ['version_id'][:16]}…`).",
        "",
        "| round | outcome | winner | validation gain (SE) |",
        "|---|---|---|---|",
    ]
    for r in rounds:
        w = (r["validation"] or {}).get("winner") or {}
        gain = f"{100 * w['diff']:+.2f} pts ({100 * w['se']:.2f})" if w else "—"
        lines.append(f"| {r['index']} | {r['outcome']} | {w.get('candidate', '—')} | {gain} |")
    lines += [
        "",
        "Validation gains are on development items and are selected (biased upward); the sealed test "
        "decides.",
    ]
    write_report(c.run, f"Campaign {c.info['label']}", results, lines)
    fingerprint = c.run.finalize()
    return {"run_id": c.run.run_id, "fingerprint": fingerprint, **results}
