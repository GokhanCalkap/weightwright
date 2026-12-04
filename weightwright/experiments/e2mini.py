"""E2-mini final test (D31, D32; pre-registered in ``prereg/E2-mini.yaml``).

After every campaign of the experiment is closed, this run opens the sealed GSM8K test split once and measures:
- the base model twice (seed indices A and B: the A/A check that the SE is right);
- each campaign's final version with the same seeds as base A (common random numbers).

Every campaign started under the same pre-registration (same prereg SHA-256) is included; none can be left out.
The analysis functions are pure and unit-tested (``tests/test_e2mini_final.py``).
"""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from typing import Any

from weightwright.eval import stats

PARTS = ("both_finished", "cut_changed", "both_cut", "total")


# ---- pure analysis --------------------------------------------------------------------------------------------
def item_parts(rows_a: list[dict], rows_b: list[dict]) -> dict[str, dict[str, float]]:
    """Per item, the accuracy change b - a split like ``stats.gain_breakdown`` (parts add up to ``total``)."""
    ia = {(r["id"], r["slot"]): r for r in rows_a}
    ib = {(r["id"], r["slot"]): r for r in rows_b}
    if set(ia) != set(ib):
        raise ValueError("item_parts needs the same (item, slot) pairs in both runs")
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: {p: [] for p in PARTS})
    for key, ra in ia.items():
        rb = ib[key]
        delta = float(rb["correct"]) - float(ra["correct"])
        if not ra["cut"] and not rb["cut"]:
            part = "both_finished"
        elif ra["cut"] != rb["cut"]:
            part = "cut_changed"
        else:
            part = "both_cut"
        slot = acc[key[0]]
        for p in PARTS[:-1]:
            slot[p].append(delta if p == part else 0.0)
        slot["total"].append(delta)
    return {i: {p: sum(v[p]) / len(v[p]) for p in PARTS} for i, v in acc.items()}


def _summ(values: list[float], alpha: float) -> dict[str, Any]:
    n = len(values)
    mean = sum(values) / n
    sd = (sum((x - mean) ** 2 for x in values) / (n - 1)) ** 0.5 if n > 1 else float("nan")
    se = sd / n**0.5
    z = stats.Z.inv_cdf(1 - alpha / 2)
    return {"n_items": n, "diff": mean, "se": se, "ci": [mean - z * se, mean + z * se]}


def pooled(parts_list: list[dict[str, dict[str, float]]], alpha: float) -> dict[str, Any]:
    """Average the per-item parts over campaigns (each campaign weighs the same), then SE over items."""
    items = sorted(parts_list[0])
    out = {}
    for p in PARTS:
        vals = [sum(pl[i][p] for pl in parts_list) / len(parts_list) for i in items]
        out[p] = _summ(vals, alpha)
    return out


def arm_difference(
    a: list[dict[str, dict[str, float]]], b: list[dict[str, dict[str, float]]], alpha: float
) -> dict[str, Any]:
    """Pooled arm a minus pooled arm b, per item, total gain."""
    items = sorted(a[0])
    vals = [
        sum(pl[i]["total"] for pl in a) / len(a) - sum(pl[i]["total"] for pl in b) / len(b) for i in items
    ]
    return _summ(vals, alpha)


def significant(x: dict[str, Any] | None) -> bool:
    return bool(x) and x["ci"][0] > 0


def decide(arms: dict[str, dict[str, Any]]) -> dict[str, str]:
    """The pre-registered decision rule (prereg/E2-mini.yaml ``decision``), applied in order."""
    e, b = arms.get("editor"), arms.get("blind")
    if e is None or b is None:
        return {"decision": "INCOMPLETE", "why": "the editor or the blind-search arm has no campaign"}
    et, bt = e["total"]["diff"], b["total"]["diff"]
    if significant(e["both_finished"]) and et >= bt:
        return {
            "decision": "GO",
            "why": "significant pooled editor gain on finished answers, and editor >= blind",
        }
    if (significant(e["total"]) or significant(b["total"])) and bt >= et:
        return {"decision": "BLIND_AT_LEAST_AS_GOOD", "why": "a significant gain exists and blind >= editor"}
    if significant(e["total"]) and not significant(e["both_finished"]):
        return {"decision": "OBSTACLE_ONLY", "why": "the editor gain is significant only through cut answers"}
    if not any(significant(a["total"]) for a in arms.values()):
        return {"decision": "NO_SIGNIFICANT_GAIN", "why": "no arm's pooled gain is significant"}
    return {"decision": "OTHER", "why": "none of the rules above applies; the operator decides (D33)"}


def final_analysis(
    base_a: list[dict], base_b: list[dict], finals: dict[str, dict[str, Any]], alpha: float
) -> dict[str, Any]:
    """``finals``: label -> {"arm", "rows"}. Returns per-campaign and pooled results and the decision."""
    per: dict[str, Any] = {}
    by_arm: dict[str, list] = defaultdict(list)
    for label, f in sorted(finals.items()):
        parts = item_parts(base_a, f["rows"])
        p = stats.paired(stats.item_means(base_a), stats.item_means(f["rows"]), alpha)
        per[label] = {
            "arm": f["arm"],
            "accuracy": stats.clustered_mean(f["rows"]),
            "cut_share": stats.clustered_mean(f["rows"], "cut"),
            "paired": p,
            "gain_breakdown": stats.gain_breakdown(base_a, f["rows"]),
            "significant": p["ci"][0] > 0,
        }
        by_arm[f["arm"]].append(parts)
    arms = {arm: {**pooled(pl, alpha), "campaigns": len(pl)} for arm, pl in sorted(by_arm.items())}
    aa = stats.paired(stats.item_means(base_a), stats.item_means(base_b), alpha)
    out = {
        "base": {
            "accuracy_a": stats.clustered_mean(base_a),
            "accuracy_b": stats.clustered_mean(base_b),
            "cut_share_a": stats.clustered_mean(base_a, "cut"),
            "aa": aa,
            "aa_ci_includes_zero": aa["ci"][0] <= 0 <= aa["ci"][1],
        },
        "campaigns": per,
        "arms": arms,
    }
    if "editor" in by_arm and "blind" in by_arm:
        out["editor_minus_blind"] = arm_difference(by_arm["editor"], by_arm["blind"], alpha)
    out["decision"] = decide(arms)
    return out


# ---- the run ----------------------------------------------------------------------------------------------------
def find_campaigns(settings: Any, prereg_sha256: str, phase: str = "A") -> list[Any]:
    from weightwright.campaign.state import CAMPAIGN

    out = []
    for p in sorted(settings.runs_dir.glob("*")):
        f = p / CAMPAIGN
        if f.is_file():
            info = json.loads(f.read_text(encoding="utf-8"))
            if info.get("prereg", {}).get("sha256") == prereg_sha256 and info.get("phase") == phase:
                out.append(p)
    return out


SMOKE_ITEMS = 16


def run_final_smoke(settings: Any):
    """Development check of the whole final pipeline (``phase="dev"``, not evidence): the smoke campaigns, and
    16 calibration-slice items with 2 samples in place of the sealed test, which stays closed."""
    return run_final(settings, smoke=True)


def run_final(settings: Any, smoke: bool = False):
    from transformers import AutoTokenizer

    from weightwright.campaign.data import CampaignData
    from weightwright.campaign.versions import export_version
    from weightwright.data.fetch import load_items
    from weightwright.domains.pack import GSM8K_NO_THINKING
    from weightwright.edits.stack import PatchStack
    from weightwright.errors import WwError
    from weightwright.eval.evaluate import DEFAULT_EVAL_ENGINE, evaluate, evaluate_sealed
    from weightwright.experiments.common import (
        BF16,
        NO_AUTH,
        NO_TEACHER,
        model_section,
        phase_a_run,
        write_report,
    )
    from weightwright.protocol.prereg import lock_prereg
    from weightwright.provenance.run import RunDir, verify_run

    prereg = lock_prereg("E2-mini", require_committed=not smoke)
    cfg = prereg["content"]
    if not smoke and cfg.get("status") != "approved":
        raise WwError(
            "prereg/E2-mini.yaml is not approved",
            fix="set `status: approved` once the operator approves, and commit",
        )
    fin = dict(cfg["final"])
    if smoke:
        fin["seeds"] = {"base_a": [0, 1], "base_b": [4, 5], "finals": [0, 1]}
    paths = find_campaigns(settings, prereg["sha256"], phase="dev" if smoke else "A")
    if not paths:
        raise WwError("no campaign was run under this pre-registration")
    camps = []
    for p in paths:
        rep = verify_run(p)
        if not rep.ok:
            raise WwError(f"campaign {p.name} is not closed or does not verify: {rep.problems[:3]}")
        info = json.loads((p / "campaign.json").read_text(encoding="utf-8"))
        res = json.loads((p / "results.json").read_text(encoding="utf-8"))
        camps.append(
            {"path": p, "run_id": p.name, "fingerprint": rep.fingerprint, "info": info, "results": res}
        )
    counts = defaultdict(int)
    for c in camps:
        counts[c["info"]["arm"]] += 1
    exploratory = [arm for arm, need in fin["min_campaigns"].items() if counts[arm] < need]
    data = CampaignData.load(settings, expected=cfg.get("split_hashes"))
    model = model_section(settings, cfg["model"])
    if smoke:
        test_ids = data.splits["gsm8k-train"].ids("calibration")[:SMOKE_ITEMS]
        items_by_id = data.items["gsm8k-train"]
    else:
        test_ids = data.splits["gsm8k-test"].parts["test"]
        items_by_id = {it["id"]: it for it in load_items(settings, "gsm8k-test")}
    n_evals = 2 + sum(1 for c in camps if c["results"]["final_version"] > 0)
    sections = dict(
        model=model,
        datasets=[
            {
                "name": "gsm8k-train",
                "split": f"calibration (first {SMOKE_ITEMS}; development smoke, the test stays sealed)",
                "n": len(test_ids),
                "splits": data.splits["gsm8k-train"].hashes(),
            }
            if smoke
            else {
                "name": "gsm8k-test",
                "split": "test",
                "n": len(test_ids),
                "splits": data.splits["gsm8k-test"].hashes(),
            }
        ],
        seeds=[
            {
                "base_a": fin["seeds"]["base_a"],
                "base_b": fin["seeds"]["base_b"],
                "finals": fin["seeds"]["finals"],
            }
        ],
        sampling={"gsm8k": GSM8K_NO_THINKING.describe(), "engine": DEFAULT_EVAL_ENGINE},
        budgets={"generations": n_evals * len(test_ids) * len(fin["seeds"]["base_a"])},
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    if smoke:
        settings.ensure()
        run = RunDir.create(settings.runs_dir, kind="e2mini-final-smoke", phase="dev", **sections)
        run.write_text("prereg.yaml", prereg["text"])
    else:
        run = phase_a_run(settings, "e2mini-final", prereg, **sections)
    with run.failure_guard():
        run.write_json(
            "campaigns.json",
            [
                {k: c[k] for k in ("run_id", "fingerprint")}
                | {
                    "arm": c["info"]["arm"],
                    "label": c["info"]["label"],
                    "final_version": c["results"]["final_version"],
                    "final_version_id": c["results"]["final_version_id"],
                }
                for c in camps
            ],
        )
        tok = AutoTokenizer.from_pretrained(model["path"], local_files_only=True)
        sp = data.splits["gsm8k-test"]
        reason = "E2-mini final test (campaigns closed; prereg E2-mini)"

        def ev(name, path, seeds):
            if smoke:
                items = [items_by_id[i] for i in test_ids]
                return evaluate(run, name, GSM8K_NO_THINKING, tok, path, items, seeds)
            return evaluate_sealed(
                run, name, sp, "test", reason, GSM8K_NO_THINKING, tok, path, items_by_id, seeds
            )

        base_a = ev("test_base_a", model["path"], fin["seeds"]["base_a"])
        base_b = ev("test_base_b", model["path"], fin["seeds"]["base_b"])
        finals = {}
        for c in camps:
            label, version = c["info"]["label"], c["results"]["final_version"]
            if version == 0:
                finals[label] = {"arm": c["info"]["arm"], "rows": base_a}
                run.log("final_is_base", campaign=c["run_id"], label=label)
                continue
            out = settings.cache_dir / "e2mini-final" / run.run_id / label
            if out.exists():
                shutil.rmtree(out)
            info = export_version(PatchStack(c["path"] / "patches"), model["path"], version, out)
            run.log(
                "checkpoint_exported", campaign=c["run_id"], label=label, version=version, files=info["files"]
            )
            try:
                rows = ev(f"test_{label}", out, fin["seeds"]["finals"])
            finally:
                shutil.rmtree(out, ignore_errors=True)
                run.log("checkpoint_deleted", path=str(out), files=info["files"])
            finals[label] = {"arm": c["info"]["arm"], "rows": rows}
        analysis = final_analysis(base_a, base_b, finals, float(fin["alpha"]))
        results = {
            "experiment": "E2-mini.final",
            "campaigns": json.loads((run.path / "campaigns.json").read_text(encoding="utf-8")),
            "campaign_counts": dict(counts),
            "exploratory_arms": exploratory,
            "guard_last": {c["info"]["label"]: _last_guard(c["results"]) for c in camps},
            **analysis,
        }
        write_report(
            run,
            f"E2-mini final-test SMOKE (development, not evidence): {SMOKE_ITEMS} GSM8K calibration items, "
            f"{model['repo_id']} thinking off"
            if smoke
            else f"E2-mini final test: GSM8K test split, {model['repo_id']} thinking off",
            results,
            report_lines(results),
        )
        run.finalize()
        return run, results


def _last_guard(res: dict[str, Any]) -> dict[str, Any] | None:
    for r in reversed(res.get("rounds", [])):
        g = ((r.get("validation") or {}).get("guard")) if r.get("outcome") == "committed" else None
        if g:
            return g
    return None


def _pts(x: float) -> str:
    return f"{100 * x:+.2f}"


def report_lines(r: dict[str, Any]) -> list[str]:
    b = r["base"]
    lines = [
        f"**Decision: {r['decision']['decision']}** ({r['decision']['why']}).",
        "",
        f"Base model: accuracy {100 * b['accuracy_a']['mean']:.1f} % (A), {100 * b['accuracy_b']['mean']:.1f} % (B); "
        f"A/A difference {_pts(b['aa']['diff'])} pts (SE {100 * b['aa']['se']:.2f}), CI includes zero: "
        f"{b['aa_ci_includes_zero']}.",
        "",
        "| campaign | arm | accuracy | gain vs base (pts, SE) | 95 % CI | finished answers | cut changed |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, c in r["campaigns"].items():
        p, gb = c["paired"], c["gain_breakdown"]
        lines.append(
            f"| {label} | {c['arm']} | {100 * c['accuracy']['mean']:.1f} % | {_pts(p['diff'])} ({100 * p['se']:.2f}) "
            f"| {_pts(p['ci'][0])} to {_pts(p['ci'][1])} | {_pts(gb['both_finished']['diff'])} "
            f"| {_pts(gb['cut_changed']['diff'])} |"
        )
    lines += [
        "",
        "| arm (pooled) | campaigns | total gain (SE) | finished answers (SE) | cut changed (SE) |",
        "|---|---|---|---|---|",
    ]
    for arm, a in r["arms"].items():
        lines.append(
            f"| {arm} | {a['campaigns']} | {_pts(a['total']['diff'])} ({100 * a['total']['se']:.2f}) | "
            f"{_pts(a['both_finished']['diff'])} ({100 * a['both_finished']['se']:.2f}) | "
            f"{_pts(a['cut_changed']['diff'])} ({100 * a['cut_changed']['se']:.2f}) |"
        )
    if "editor_minus_blind" in r:
        d = r["editor_minus_blind"]
        lines += [
            "",
            f"Editor minus blind (pooled, per item): {_pts(d['diff'])} pts (SE {100 * d['se']:.2f}), "
            f"95 % CI {_pts(d['ci'][0])} to {_pts(d['ci'][1])}.",
        ]
    if r["exploratory_arms"]:
        lines += [
            "",
            f"Arms below the pre-registered campaign count (exploratory, D32): {r['exploratory_arms']}.",
        ]
    return lines
