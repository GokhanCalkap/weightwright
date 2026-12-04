"""Milestone M4 Phase A run: the A/A noise run (D31; pre-registered in ``prereg/M4-AA.yaml``).

The base model answers a held-out GSM8K-train calibration slice twice with different seeds (A and B), and once
more with A's seeds in a fresh engine process (replay). It also answers the fixed MATH guard set twice (A, B).
Nothing about the model changes, so every difference is noise. The run measures:
- the flip rate ``p_d`` and the per-item variance that set the sample sizes of E2-mini (docs/RESEARCH.md §12.3);
- the "gain" that appears with no change (it must be within noise);
- how reproducible one seed is across engine processes (replay);
- the base accuracy, to compare with weightspace's 56.6 % (thinking off, GSM8K).

The analysis functions are pure and unit-tested (``tests/test_m4_aa.py``).
"""

from __future__ import annotations

import math
from typing import Any

from weightwright.config.settings import Settings
from weightwright.domains.pack import GSM8K_NO_THINKING, MATH_GUARD_NO_THINKING, DomainPack
from weightwright.eval import stats
from weightwright.eval.evaluate import DEFAULT_EVAL_ENGINE, evaluate, summarize
from weightwright.experiments.common import (
    BF16,
    NO_AUTH,
    NO_TEACHER,
    dataset_section,
    model_section,
    phase_a_run,
    write_report,
)
from weightwright.experiments.e2mini_data import e2mini_splits
from weightwright.experiments.m2 import early_stop_calibration
from weightwright.protocol.prereg import lock_prereg
from weightwright.provenance.run import RunDir
from weightwright.runtime.generate import read_rows

POWER_NS = [64, 128, 256, 512, 1000, 300, 1319]
POWER_KS = [1, 2, 4, 8]
FORMAT_KEYS = (
    "empty",
    "no_boxed_finished",
    "multi_boxed",
    "boxed_disagree",
    "unparsed",
    "not_plain_number",
    "short_under_50_chars",
)


# ---- pure analysis --------------------------------------------------------------------------------------------
def aa_compare(a: list[dict], b: list[dict], project_to: list[int]) -> dict[str, Any]:
    """A/A comparison of two graded evaluations of the same model with different seeds."""
    pa = stats.paired(stats.item_means(a), stats.item_means(b))
    pq = stats.within_item_variance(a + b)
    return {
        "paired": pa,
        "ci_includes_zero": pa["ci"][0] <= 0 <= pa["ci"][1],
        "flip": stats.flip_rate(a, b),
        "within_item_variance_pooled": pq,
        "measured_mde": {str(n): stats.mde(pa["sd_diff"], n) for n in project_to},
        "power_table": stats.power_table(pq["mean_pq"], POWER_NS, POWER_KS),
        "gain_breakdown": stats.gain_breakdown(a, b),
    }


def determinism(texts_a: dict[tuple, str], texts_r: dict[tuple, str], a: list[dict], r: list[dict]) -> dict:
    """Same seeds, fresh engine process: how many answers come out identical, and how many grades flip."""
    if set(texts_a) != set(texts_r):
        raise ValueError("replay must cover the same (item, slot) pairs")
    same = sum(texts_a[k] == texts_r[k] for k in texts_a)
    return {
        "pairs": len(texts_a),
        "identical_text_share": same / len(texts_a) if texts_a else None,
        "flip": stats.flip_rate(a, r),
        "paired": stats.paired(stats.item_means(a), stats.item_means(r)),
    }


def reference_check(acc: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    """Our base accuracy against a published figure: z with the combined SE (informational, pre-registered)."""
    se = math.sqrt(acc["se"] ** 2 + ref["se"] ** 2)
    z = (acc["mean"] - ref["accuracy"]) / se
    return {
        "ours": acc["mean"],
        "ours_se": acc["se"],
        "reference": ref["accuracy"],
        "reference_se": ref["se"],
        "diff": acc["mean"] - ref["accuracy"],
        "z": z,
        "rule_abs_z_le": ref["consistent_if_abs_z_le"],
        "consistent": abs(z) <= ref["consistent_if_abs_z_le"],
    }


def _texts(rows: list[dict]) -> dict[tuple, str]:
    return {(r["id"], r["sample"]): r["text"] for r in rows}


def _calib_rows(graded: list[dict]) -> list[dict]:
    return [{**g, "sample": g["slot"]} for g in graded]


# ---- run ------------------------------------------------------------------------------------------------------
def _check_pack(pack: DomainPack, cfg: dict) -> None:
    if dict(cfg["sampling"]) != pack.sampling or int(cfg["max_tokens"]) != pack.max_tokens:
        raise RuntimeError(f"prereg sampling or max_tokens differ from the {pack.name} pack")
    if cfg["thinking"] != pack.thinking or cfg["loop_mode"] != pack.loop_mode:
        raise RuntimeError(f"prereg thinking or loop mode differ from the {pack.name} pack")


def run_aa(settings: Settings) -> tuple[RunDir, dict]:
    from transformers import AutoTokenizer

    prereg = lock_prereg("M4-AA")
    cfg = prereg["content"]
    _check_pack(GSM8K_NO_THINKING, cfg["calibration"])
    _check_pack(MATH_GUARD_NO_THINKING, cfg["guard"])
    splits, pools = e2mini_splits(settings)
    for name, part in (("gsm8k-train", "calibration"), ("math-train", "guard")):
        want = cfg["splits"][name]
        if splits[name].hashes()[part] != want["sha256"] or len(splits[name].parts[part]) != want["n"]:
            raise RuntimeError(f"the {name} {part} split differs from the pre-registered id hash")
    by_id = {n: {it["id"]: it for it in pool} for n, pool in pools.items()}
    calib = [by_id["gsm8k-train"][i] for i in splits["gsm8k-train"].ids("calibration")]
    guard = [by_id["math-train"][i] for i in splits["math-train"].ids("guard")]
    sc, sg = cfg["seeds"]["calibration"], cfg["seeds"]["guard"]
    model = model_section(settings)
    n_answers = len(calib) * (len(sc["a"]) + len(sc["b"]) + len(sc["replay"])) + len(guard) * (
        len(sg["a"]) + len(sg["b"])
    )
    run = phase_a_run(
        settings,
        "m4-aa-noise",
        prereg,
        model=model,
        datasets=[
            dataset_section(settings, "gsm8k-train", [it["id"] for it in calib]),
            dataset_section(settings, "math-train", [it["id"] for it in guard]),
        ],
        seeds=[{"rule": cfg["seeds"]["rule"], "calibration": sc, "guard": sg}],
        sampling={
            "calibration": GSM8K_NO_THINKING.describe(),
            "guard": MATH_GUARD_NO_THINKING.describe(),
            "engine": DEFAULT_EVAL_ENGINE,
        },
        budgets={"generations": n_answers, "max_tokens_per_answer": GSM8K_NO_THINKING.max_tokens},
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    with run.failure_guard():
        for name, s in splits.items():
            run.write_json(f"splits/e2mini_{name}.json", s.to_json())
        tok = AutoTokenizer.from_pretrained(model["path"], local_files_only=True)
        path = model["path"]
        gsm, mg = GSM8K_NO_THINKING, MATH_GUARD_NO_THINKING
        ca = evaluate(run, "calib_a", gsm, tok, path, calib, sc["a"])
        cb = evaluate(run, "calib_b", gsm, tok, path, calib, sc["b"])
        cr = evaluate(run, "calib_replay", gsm, tok, path, calib, sc["replay"])
        ga = evaluate(run, "guard_a", mg, tok, path, guard, sg["a"])
        gb = evaluate(run, "guard_b", mg, tok, path, guard, sg["b"])

        ref = cfg["reference"]
        calib_cmp = aa_compare(ca, cb, [len(calib), 300, 1319])
        guard_cmp = aa_compare(ga, gb, [len(guard)])
        sum_ca, sum_cb, sum_ga, sum_gb = summarize(ca), summarize(cb), summarize(ga), summarize(gb)
        pooled_acc = stats.clustered_mean(ca + cb)
        results = {
            "experiment": "M4.aa_noise",
            "calibration": {
                "summary_a": sum_ca,
                "summary_b": sum_cb,
                "summary_replay": summarize(cr),
                "accuracy_pooled": pooled_acc,
                "aa": calib_cmp,
                "determinism": determinism(
                    _texts(read_rows(run, "calib_a")), _texts(read_rows(run, "calib_replay")), ca, cr
                ),
                "reference_check": reference_check(pooled_acc, ref),
            },
            "guard": {
                "summary_a": sum_ga,
                "summary_b": sum_gb,
                "accuracy_pooled": stats.clustered_mean(ga + gb),
                "aa": guard_cmp,
            },
            "early_stop_shadow": early_stop_calibration(
                _calib_rows(ca + cb + cr + ga + gb), GSM8K_NO_THINKING.max_tokens
            ),
            "harness_checks": {
                "calibration_aa_ci_includes_zero": calib_cmp["ci_includes_zero"],
                "guard_aa_ci_includes_zero": guard_cmp["ci_includes_zero"],
                "consistent_with_weightspace": None,
            },
            "item_ids": {"calibration": [it["id"] for it in calib], "guard": [it["id"] for it in guard]},
        }
        results["harness_checks"]["consistent_with_weightspace"] = results["calibration"]["reference_check"][
            "consistent"
        ]
        write_report(run, "M4 A/A noise run: Qwen3.5-0.8B, thinking off", results, report_lines(results))
        run.finalize()
        return run, results


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f} %"


def report_lines(r: dict[str, Any]) -> list[str]:
    c, g = r["calibration"], r["guard"]
    ca, cb = c["summary_a"], c["summary_b"]
    aa, gaa = c["aa"], g["aa"]
    ref = c["reference_check"]
    det = c["determinism"]
    lines = [
        "## Calibration slice (GSM8K train, thinking off)",
        "",
        "| | A | B | replay (A's seeds) |",
        "|---|---|---|---|",
        f"| items × samples | {ca['accuracy']['n_items']} × {ca['accuracy']['samples_per_item']} "
        f"| {cb['accuracy']['n_items']} × {cb['accuracy']['samples_per_item']} "
        f"| {c['summary_replay']['accuracy']['n_items']} |",
    ]
    for label, key in (
        ("accuracy", "accuracy"),
        ("cut at max tokens", "cut_share"),
        ("loop_end", "loop_end_share"),
    ):
        vals = [s[key] for s in (ca, cb, c["summary_replay"])]
        lines.append(
            f"| {label} | " + " | ".join(f"{_pct(v['mean'])} (SE {_pct(v['se'])})" for v in vals) + " |"
        )
    lines.append(
        "| mean / median / p99 tokens | "
        + " | ".join(
            f"{s['tokens']['mean']:.0f} / {s['tokens']['median']} / {s['tokens']['p99']}"
            for s in (ca, cb, c["summary_replay"])
        )
        + " |"
    )
    p, gb_ = aa["paired"], aa["gain_breakdown"]
    lines += [
        "",
        f"- **A/A difference (B − A):** {_pct(p['diff'])}, SE {_pct(p['se'])}, 95 % CI "
        f"[{_pct(p['ci'][0])}, {_pct(p['ci'][1])}]; includes zero: **{aa['ci_includes_zero']}**",
        f"- **flip rate p_d** (one answer vs one answer, matched by slot): {aa['flip']['p_d']:.3f} "
        f"over {aa['flip']['pairs']} pairs",
        f"- per-item sd of the k-sample difference: {p['sd_diff']:.4f}; mean within-item variance "
        f"E[p(1−p)] (A and B pooled): {aa['within_item_variance_pooled']['mean_pq']:.4f}",
        "- minimum detectable gain (80 % power, α = 0.05, same k, measured sd): "
        + ", ".join(f"n = {n}: {_pct(v)}" for n, v in aa["measured_mde"].items()),
        f"- gain breakdown of the A/A difference: finished answers {_pct(gb_['both_finished']['diff'])}"
        f" (SE {_pct(gb_['both_finished']['se'])}), cut changed {_pct(gb_['cut_changed']['diff'])}",
        f"- **replay with the same seeds** (fresh engine process): identical texts "
        f"{_pct(det['identical_text_share'])}; grade flips {det['flip']['p_d']:.3f}",
        f"- **base accuracy vs weightspace** (A and B pooled): {_pct(ref['ours'])} vs {_pct(ref['reference'])}; "
        f"z = {ref['z']:.2f}; consistent: **{ref['consistent']}** (rule |z| ≤ "
        f"{ref['rule_abs_z_le']}; different items: GSM8K train here, test there)",
        "",
        "### Projected minimum detectable gain (from E[p(1−p)], A/A lower bound)",
        "",
        "| items | k = 1 | k = 2 | k = 4 | k = 8 |",
        "|---|---|---|---|---|",
    ]
    table: dict[int, dict[int, float]] = {}
    for row in aa["power_table"]:
        table.setdefault(row["n_items"], {})[row["k"]] = row["mde"]
    for n in sorted(table):
        lines.append(f"| {n} | " + " | ".join(_pct(table[n][k]) for k in POWER_KS) + " |")
    ga, gb, gp = g["summary_a"], g["summary_b"], gaa["paired"]
    lines += [
        "",
        "## Guard set (200 MATH train items, thinking off)",
        "",
        f"- accuracy A {_pct(ga['accuracy']['mean'])} (SE {_pct(ga['accuracy']['se'])}), "
        f"B {_pct(gb['accuracy']['mean'])}; cut A {_pct(ga['cut_share']['mean'])}, B {_pct(gb['cut_share']['mean'])}",
        f"- A/A difference {_pct(gp['diff'])} (SE {_pct(gp['se'])}); CI includes zero: **{gaa['ci_includes_zero']}**;"
        f" p_d {gaa['flip']['p_d']:.3f}",
        f"- minimum detectable change (n = {ga['accuracy']['n_items']}, {ga['accuracy']['samples_per_item']} "
        "samples, measured sd): " + ", ".join(f"{_pct(v)}" for v in gaa["measured_mde"].values()),
        "",
        "## Answer format (Goodhart statistics, calibration A)",
        "",
        "| empty | no box (finished) | several boxes | boxes disagree | unparsed | not one number | < 50 chars |",
        "|---|---|---|---|---|---|---|",
        "| " + " | ".join(_pct(ca["format"][k]) for k in FORMAT_KEYS) + " |",
        "",
        "## Loop detector, shadow mode (all answers of this run)",
        "",
    ]
    e = r["early_stop_shadow"]
    lines += [
        f"- answers {e['answers']}, finished {e['finished_answers']}; fired {e['fired']}: true stops "
        f"{e['true_stop']}, false stops {e['false_stop']}, missed loops {e['missed_loops']}",
        "",
        "**Harness checks:** " + ", ".join(f"{k} = {v}" for k, v in r["harness_checks"].items()),
    ]
    return lines
