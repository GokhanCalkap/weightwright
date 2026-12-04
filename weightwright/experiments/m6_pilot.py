"""M6 pilot (Phase A, pre-registered in ``prereg/M6-pilot.yaml``): is there damage to repair, and does a simple merge
repair it?

Stage 1: the base (Qwen3.5-4B) and two coding fine-tunes answer the same dev items of the suite with thinking off,
one sample each. A fine-tune qualifies when it shows a coding gain and a general loss, both large and clear (the
gate below). If none qualifies, the run stops and says whether some fine-tune still shows a small but clear trade-off
or none shows a clear one (prereg v2). Stage 2 runs only if one qualifies: three merges of that fine-tune with the
base (WiSE-FT α 0.5 and 0.7,
LiNeS γ 0.5) answer the same items. A merge shows "hope" when it keeps at least half of the gain and recovers at least
half of the loss, and the two shares add up to clearly more than 1 (a straight line between base and fine-tune gives
1). At these sizes stage 2 is a one-sided screen: it can show strong repair ("hope"); a null result usually reads
"undetermined" (operating characteristics: ``scripts/m6_pilot_oc.py``, ``RESEARCH.md`` §19). All rules, sizes and
seeds are fixed in the prereg and checked against these constants before the run.

Statistics: paired bootstrap over items (the same resampled items for every model, drawn per task), 10,000 draws,
fixed seed. Sealed split parts are never read: every item comes from a ``dev`` part.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from weightwright.bench import splits as suite_splits
from weightwright.bench import tasks as suite
from weightwright.config.settings import Settings
from weightwright.data.splits import hash_order
from weightwright.experiments.common import (
    BF16,
    NO_AUTH,
    NO_TEACHER,
    model_section,
    phase_a_run,
    write_report,
)
from weightwright.provenance.hashing import sha256_file, sha256_ids
from weightwright.provenance.run import RunDir

PREREG = "M6-pilot"
BASE = "qwen3.5-4b"
FINE_TUNES = ["aztec-coder-4b", "smirki-terminal-v1"]
CODING = ["humanevalplus", "mbppplus", "lcb"]
GENERAL = ["ifeval", "mmlu-pro", "gsm8k"]
ORDER = ["gsm8k", "ifeval", "mmlu-pro", "humanevalplus", "mbppplus", "lcb"]
MODE = "nothink"
ITEM_SEED = "m6-pilot-v1"
N_ITEMS: dict[str, int | None] = {  # None = the whole dev part
    "humanevalplus": None,
    "mbppplus": None,
    "lcb": 200,
    "ifeval": None,
    "mmlu-pro": 300,
    "gsm8k": None,
}
SEED_INDICES = [0]
GATE = {"domain_min": 0.08, "domain_ci": 0.95, "task_min": 0.15, "task_ci": 0.99}
MERGES = [  # (key, method name, params)
    ("wise-ft-0.5", "wise-ft", {"alpha": 0.5}),
    ("wise-ft-0.7", "wise-ft", {"alpha": 0.7}),
    ("lines-0.5", "lines", {"gamma": 0.5}),
]
HOPE = {"share_min": 0.5, "sum_lower_level": 1 - 0.05 / 3, "no_repair_upper_below": 1.25}
BOOT = {"draws": 10000, "seed": 20261108}
VERSION = 2
OUTCOMES = [
    "stop_no_clear_tradeoff",
    "stop_small_tradeoff",
    "hope",
    "no_repair_by_simple_merges",
    "undetermined",
]


# ---- items ------------------------------------------------------------------------------------------------------
def pilot_items(settings: Settings) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for t in ORDER:
        items = suite.load_task_items(settings, suite.get_task(t))
        by_id = {it["id"]: it for it in items}
        dev = suite_splits.load(t).ids("dev")
        n = N_ITEMS[t]
        ids = sorted(dev) if n is None else hash_order(dev, f"{ITEM_SEED}:{t}")[:n]
        out[t] = [by_id[i] for i in ids]
    return out


# ---- statistics -------------------------------------------------------------------------------------------------
def score_arrays(graded: dict[str, dict[str, list[dict]]], items: dict[str, list[dict]]) -> dict:
    """{model: {task: np.array of correctness in the item order of ``items``}} (one sample per item)."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for m, by_task in graded.items():
        out[m] = {}
        for t, rows in by_task.items():
            c = {r["id"]: float(r["correct"]) for r in rows}
            out[m][t] = np.array([c[it["id"]] for it in items[t]], dtype=float)
    return out


def boot_means(scores: dict, draws: int, seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Per model and task: the observed mean (key ``obs``) and ``draws`` bootstrap means. Items are resampled per task
    with the same indices for every model (paired)."""
    rng = np.random.default_rng(seed)
    models = sorted(scores)
    tasks = sorted(next(iter(scores.values())))
    out: dict[str, dict[str, np.ndarray]] = {m: {} for m in models}
    for t in tasks:
        n = len(scores[models[0]][t])
        idx = rng.integers(0, n, size=(draws, n))
        for m in models:
            out[m][t] = scores[m][t][idx].mean(axis=1)
            out[m][t + ":obs"] = np.array(scores[m][t].mean())
    return out


def metric(bm: dict, model: str, tasks: list[str], obs: bool = False) -> np.ndarray:
    key = ":obs" if obs else ""
    return np.mean([bm[model][t + key] for t in tasks], axis=0)


def interval(dist: np.ndarray, level: float) -> list[float]:
    a = (1 - level) / 2
    return [float(np.quantile(dist, a)), float(np.quantile(dist, 1 - a))]


def side(bm: dict, base: str, ft: str, tasks: list[str], sign: int) -> dict[str, Any]:
    """One side of the gate. ``sign`` +1: gain = ft − base (coding); −1: loss = base − ft (general)."""
    d = sign * (metric(bm, ft, tasks) - metric(bm, base, tasks))
    d_obs = float(sign * (metric(bm, ft, tasks, True) - metric(bm, base, tasks, True)))
    dom = {"value": d_obs, "ci": interval(d, GATE["domain_ci"])}
    per_task = {}
    for t in tasks:
        dt = sign * (bm[ft][t] - bm[base][t])
        per_task[t] = {
            "value": float(sign * (bm[ft][t + ":obs"] - bm[base][t + ":obs"])),
            "ci": interval(dt, GATE["task_ci"]),
        }
    if dom["value"] >= GATE["domain_min"] and dom["ci"][0] > 0:
        passed, via = list(tasks), "domain"
    else:
        passed = [t for t, r in per_task.items() if r["value"] >= GATE["task_min"] and r["ci"][0] > 0]
        via = "tasks" if passed else None
    value = float(np.mean([per_task[t]["value"] for t in passed])) if passed else None
    if via == "domain":
        value = dom["value"]
    # "clear" = the effect is above zero at the gate's interval levels, whatever its size (used to tell a small
    # trade-off from no detectable one when the gate is not passed)
    clear = dom["ci"][0] > 0 or any(r["ci"][0] > 0 for r in per_task.values())
    return {"domain": dom, "tasks": per_task, "passed_via": via, "metric_tasks": passed, "value": value,
            "clear": bool(clear)}  # fmt: skip


def gate(bm: dict, base: str, fine_tunes: list[str]) -> dict[str, Any]:
    """Stage 1. Per fine-tune class: ``qualifies`` (both sides pass the gate), ``small_tradeoff`` (both sides clearly
    above zero, but not both large enough), ``no_clear_tradeoff`` (at least one side not clearly above zero)."""
    res = {
        ft: {"gain": side(bm, base, ft, CODING, +1), "loss": side(bm, base, ft, GENERAL, -1)}
        for ft in fine_tunes
    }
    for r in res.values():
        if r["gain"]["passed_via"] and r["loss"]["passed_via"]:
            r["class"] = "qualifies"
        elif r["gain"]["clear"] and r["loss"]["clear"]:
            r["class"] = "small_tradeoff"
        else:
            r["class"] = "no_clear_tradeoff"
    qualified = [ft for ft, r in res.items() if r["class"] == "qualifies"]
    chosen = max(
        qualified, key=lambda ft: min(res[ft]["gain"]["value"], res[ft]["loss"]["value"]), default=None
    )
    if chosen is not None:
        outcome = None  # decided by stage 2
    elif any(r["class"] == "small_tradeoff" for r in res.values()):
        outcome = "stop_small_tradeoff"
    else:
        outcome = "stop_no_clear_tradeoff"
    return {"per_fine_tune": res, "qualified": qualified, "chosen": chosen, "outcome": outcome}


def repair(
    bm: dict, base: str, ft: str, merges: list[str], gain_tasks: list[str], loss_tasks: list[str]
) -> dict:
    """Shares kept/recovered by each merge on the gate metrics, with bootstrap bounds of their sum.

    A bootstrap draw in which the fine-tune's gap (gain or loss) is zero or negative has no meaningful share. Such
    draws count against both decisions: they sit below every value for the lower bound and above every value for
    the upper bound (conservative; they never produce NaN). Their number is reported."""
    lo_q = 1 - HOPE["sum_lower_level"]
    out: dict[str, Any] = {}

    def shares(obs: bool):
        g_b, g_f = metric(bm, base, gain_tasks, obs), metric(bm, ft, gain_tasks, obs)
        l_b, l_f = metric(bm, base, loss_tasks, obs), metric(bm, ft, loss_tasks, obs)
        return g_b, g_f, l_b, l_f

    g_b, g_f, l_b, l_f = shares(False)
    og_b, og_f, ol_b, ol_f = shares(True)
    g_gap, l_gap = g_f - g_b, l_b - l_f
    ok = (g_gap > 0) & (l_gap > 0)
    g_den, l_den = np.where(ok, g_gap, 1.0), np.where(ok, l_gap, 1.0)
    for m in merges:
        kept = np.where(ok, (metric(bm, m, gain_tasks) - g_b) / g_den, np.nan)
        rec = np.where(ok, (metric(bm, m, loss_tasks) - l_f) / l_den, np.nan)
        s = kept + rec
        # a large finite stand-in, not inf: linear interpolation between two infinities gives NaN
        lower = float(np.quantile(np.where(ok, s, -_BIG), lo_q))
        upper = float(np.quantile(np.where(ok, s, _BIG), 1 - lo_q))
        o_kept = float((metric(bm, m, gain_tasks, True) - og_b) / (og_f - og_b))
        o_rec = float((metric(bm, m, loss_tasks, True) - ol_f) / (ol_b - ol_f))
        r = {
            "gain_kept": o_kept,
            "loss_recovered": o_rec,
            "sum": o_kept + o_rec,
            "sum_lower": _finite(lower),  # None = minus infinity (too many draws without a gap)
            "sum_upper": _finite(upper),  # None = plus infinity
            "gain_kept_ci95": _nan_interval(kept, 0.95),
            "loss_recovered_ci95": _nan_interval(rec, 0.95),
            "draws_without_gap": int((~ok).sum()),
        }
        r["hope"] = bool(o_kept >= HOPE["share_min"] and o_rec >= HOPE["share_min"] and lower > 1.0)
        r["_upper"] = upper
        out[m] = r
    if any(r["hope"] for r in out.values()):
        verdict = "hope"
    elif all(r["_upper"] < HOPE["no_repair_upper_below"] for r in out.values()):
        verdict = "no_repair_by_simple_merges"
    else:
        verdict = "undetermined"
    for r in out.values():
        r.pop("_upper")
    return {"merges": out, "verdict": verdict}


_BIG = 1e9  # stands for infinity in the share bounds (a share sum is never near this)


def _finite(x: float) -> float | None:
    """None for a bound touched by the infinity stand-in. A real share sum stays far below 1e4: the smallest
    positive gap in a draw is one item of 500 in a three-task mean (1/1500), so each share is at most 1500."""
    return float(x) if np.isfinite(x) and abs(x) < 1e4 else None


def _nan_interval(dist: np.ndarray, level: float) -> list[float | None]:
    d = dist[np.isfinite(dist)]
    return interval(d, level) if d.size else [None, None]


# ---- prereg check -----------------------------------------------------------------------------------------------
def check_prereg(cfg: dict[str, Any]) -> None:
    if set(cfg.get("outcomes") or {}) != set(OUTCOMES):
        raise RuntimeError(
            f"prereg {PREREG}: outcomes {sorted(cfg.get('outcomes') or {})} differ from {OUTCOMES}"
        )
    want = {
        "version": VERSION,
        "base": BASE,
        "fine_tunes": FINE_TUNES,
        "coding": CODING,
        "general": GENERAL,
        "mode": MODE,
        "item_seed": ITEM_SEED,
        "n_items": N_ITEMS,
        "seed_indices": SEED_INDICES,
        "gate": GATE,
        "merges": [{"key": k, "method": m, "params": p} for k, m, p in MERGES],
        "hope": HOPE,
        "bootstrap": BOOT,
    }
    for k, v in want.items():
        got = cfg.get(k)
        if isinstance(v, dict) and isinstance(got, dict) and k in ("gate", "hope"):
            got = {kk: got.get(kk) for kk in v}  # the prereg adds prose keys (rule, why_these_numbers)
        if got != v:
            raise RuntimeError(f"prereg {PREREG}: {k} = {got!r} differs from the code ({v!r})")


# ---- run --------------------------------------------------------------------------------------------------------
def _engine() -> dict[str, Any]:
    from weightwright.experiments.m6 import _gpu_memory, gpu_util_from_free

    used, total = _gpu_memory()
    return {"gpu_memory_utilization": gpu_util_from_free(used, total), "_gpu_used_by_others_mib": used}


def _make_merge(settings: Settings, run: RunDir, ft: str, key: str, method: str, params: dict) -> dict:
    from weightwright.merge.methods import LiNeS, WiseFT
    from weightwright.merge.writer import RECORD, merge_checkpoints
    from weightwright.models.fetch import load_model_record

    m = WiseFT(alpha=params["alpha"]) if method == "wise-ft" else LiNeS.single_task(params["gamma"])
    base_dir = Path(load_model_record(settings, BASE)["path"])
    ft_dir = Path(load_model_record(settings, ft)["path"])
    out = settings.sub("merges") / run.run_id / f"{ft}--{key}"
    run.log("merge_started", key=key, method=method, params=params, fine_tune=ft, path=str(out))
    rec = merge_checkpoints(base_dir, ft_dir, out, m)
    run.write_json(f"merges/{key}.json", rec)
    run.log("merge_finished", key=key, seconds=rec["seconds"], record_sha256=sha256_file(out / RECORD))
    return {"id": f"merge:{key}", "path": str(out), "method": method, "params": params, "fine_tune": ft,
            "record_sha256": sha256_file(out / RECORD)}  # fmt: skip


def _evaluate_model(run, settings, sampler, key: str, path: str, items: dict) -> dict[str, list[dict]]:
    from transformers import AutoTokenizer

    from weightwright.sysinfo import memory_snapshot

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    mode = suite.get_mode(MODE)
    out = {}
    for t in ORDER:
        name = f"{key}__{t}"
        sampler.mark(name)
        eng = _engine()
        used = eng.pop("_gpu_used_by_others_mib")
        run.log("evaluation_started", name=name, gpu_used_by_others_mib=used, **eng)
        t0 = time.monotonic()
        graded, _ = suite.evaluate_task(
            run, name, suite.get_task(t), mode, tok, path, items[t], SEED_INDICES, settings, eng
        )
        run.log("evaluation_finished", name=name, wall_s=round(time.monotonic() - t0, 1),
                telemetry=sampler.summary(name), resources=memory_snapshot())  # fmt: skip
        out[t] = graded
    return out


def run_pilot(settings: Settings) -> tuple[RunDir, dict]:
    from weightwright.campaign.state import gpu_lock
    from weightwright.protocol.prereg import lock_prereg
    from weightwright.sysinfo import GpuSampler

    prereg = lock_prereg(PREREG)
    check_prereg(prereg["content"])
    items = pilot_items(settings)
    for t, want in prereg["content"]["item_ids_sha256"].items():
        got = sha256_ids([it["id"] for it in items[t]])
        if got != want:
            raise RuntimeError(f"prereg {PREREG}: {t} item ids hash {got} differs from {want}")
    models = {BASE: model_section(settings, BASE), **{ft: model_section(settings, ft) for ft in FINE_TUNES}}
    run = phase_a_run(
        settings,
        "m6-pilot",
        prereg,
        model={"base": models[BASE], "fine_tunes": [models[ft] for ft in FINE_TUNES]},
        datasets=[
            {
                "task": t,
                "source": suite.get_task(t).source,
                "split": "dev",
                "split_sha256": suite_splits.load(t).hashes()["dev"],
                "selected_ids": [it["id"] for it in its],
                "selected_ids_sha256": sha256_ids([it["id"] for it in its]),
            }
            for t, its in items.items()
        ],
        seeds=[{"rule": "seed_of(item_id, 0)", "seed_indices": SEED_INDICES, "bootstrap": BOOT}],
        sampling={MODE: suite.get_mode(MODE).sampling, "max_tokens": suite.get_mode(MODE).max_tokens},
        budgets={"engine": suite.SUITE_ENGINE, "answers_per_model": sum(len(v) for v in items.values())},
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    with gpu_lock(settings, f"m6-pilot {run.run_id}"), run.failure_guard():
        with GpuSampler(run.path / "telemetry" / "gpu.jsonl") as sampler:
            results = _run_stages(run, settings, sampler, models, items)
            results["telemetry"] = {"all": sampler.summary()}
        results["outcome_meaning"] = prereg["content"]["outcomes"][results["conclusion"]]
        run.record_file("telemetry/gpu.jsonl")
        write_report(run, "M6 pilot: is there damage to repair, and does a simple merge repair it?", results,
                     report_lines(results))  # fmt: skip
        run.finalize()
        return run, results


def _run_stages(run, settings, sampler, models, items) -> dict[str, Any]:
    graded = {}
    for key in [BASE, *FINE_TUNES]:
        graded[key] = _evaluate_model(run, settings, sampler, key, models[key]["path"], items)
    scores = score_arrays(graded, items)
    bm = boot_means(scores, BOOT["draws"], BOOT["seed"])
    g = gate(bm, BASE, FINE_TUNES)
    run.log("gate_decided", qualified=g["qualified"], chosen=g["chosen"], outcome=g["outcome"],
            classes={ft: r["class"] for ft, r in g["per_fine_tune"].items()})  # fmt: skip
    results: dict[str, Any] = {
        "experiment": "M6 pilot v2 (Phase A, dev items)",
        "accuracy": _accuracies(scores),
        "diagnostics": diagnostics(graded),
        "stage1": g,
        "stage2": None,
    }
    if g["chosen"] is None:
        results["conclusion"] = g["outcome"]
        return results
    ft = g["chosen"]
    merge_models = {}
    for key, method, params in MERGES:
        merge_models[key] = _make_merge(settings, run, ft, key, method, params)
    run.update_manifest(model={**run.manifest["model"], "merges": list(merge_models.values())})
    for key, mm in merge_models.items():
        graded[key] = _evaluate_model(run, settings, sampler, key, mm["path"], items)
    scores = score_arrays(graded, items)
    bm = boot_means(scores, BOOT["draws"], BOOT["seed"])
    gain_tasks = g["per_fine_tune"][ft]["gain"]["metric_tasks"]
    loss_tasks = g["per_fine_tune"][ft]["loss"]["metric_tasks"]
    r = repair(bm, BASE, ft, list(merge_models), gain_tasks, loss_tasks)
    run.log("repair_decided", verdict=r["verdict"])
    results["accuracy"] = _accuracies(scores)
    results["diagnostics"] = diagnostics(graded)
    results["stage2"] = {"fine_tune": ft, "gain_tasks": gain_tasks, "loss_tasks": loss_tasks, **r}
    results["conclusion"] = r["verdict"]
    return results


def diagnostics(graded: dict[str, dict[str, list[dict]]]) -> dict[str, dict[str, dict[str, float]]]:
    """Not part of any decision: per model and task, the share of answers cut at max_tokens, the share where the
    loop detector (shadow mode) fired, and the mean answer length. Merges can degenerate into repetition
    (arXiv 2510.17776), so these are reported next to the accuracies."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for m, by_task in graded.items():
        out[m] = {}
        for t, rows in by_task.items():
            out[m][t] = {
                "cut_share": float(np.mean([bool(r["cut"]) for r in rows])),
                "loop_share": float(np.mean([r.get("loop_fired_at_tokens") is not None for r in rows])),
                "mean_tokens": float(np.mean([r["n_tokens"] for r in rows])),
            }
    return out


def _accuracies(scores: dict) -> dict[str, dict[str, float]]:
    out = {}
    for m, by_task in scores.items():
        out[m] = {t: float(v.mean()) for t, v in by_task.items()}
        out[m]["coding_mean"] = float(np.mean([out[m][t] for t in CODING]))
        out[m]["general_mean"] = float(np.mean([out[m][t] for t in GENERAL]))
    return out


def report_lines(r: dict) -> list[str]:
    acc = r["accuracy"]
    cols = [*CODING, "coding_mean", *GENERAL, "general_mean"]
    lines = ["## Accuracy (dev items, thinking off, one sample)", ""]
    lines += ["| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for m, a in acc.items():
        lines.append(f"| {m} | " + " | ".join(f"{a[c]:.3f}" for c in cols) + " |")
    lines += ["", "## Stage 1 gate", ""]
    for ft, s in r["stage1"]["per_fine_tune"].items():
        for name in ("gain", "loss"):
            d = s[name]
            lines.append(
                f"- {ft} {name}: domain {d['domain']['value']:+.3f} (95 % CI {d['domain']['ci'][0]:+.3f} … "
                f"{d['domain']['ci'][1]:+.3f}); passed via {d['passed_via']} {d['metric_tasks']}; "
                f"clearly above zero: {d['clear']}"
            )
        lines.append(f"- {ft} class: {s['class']}")
    lines.append(f"- qualified: {r['stage1']['qualified']}; chosen: {r['stage1']['chosen']}")
    if r["stage2"]:
        lines += ["", f"## Stage 2: merges of {r['stage2']['fine_tune']}", ""]
        lines += [
            "| merge | gain kept | loss recovered | sum | sum bounds | draws without gap | hope |",
            "|---|---|---|---|---|---|---|",
        ]

        def b(v: float | None, inf: str) -> str:
            return inf if v is None else f"{v:.2f}"

        for m, x in r["stage2"]["merges"].items():
            lines.append(
                f"| {m} | {x['gain_kept']:.2f} | {x['loss_recovered']:.2f} | {x['sum']:.2f} "
                f"| {b(x['sum_lower'], '-inf')} … {b(x['sum_upper'], '+inf')} | {x['draws_without_gap']} "
                f"| {x['hope']} |"
            )
    diag = r.get("diagnostics") or {}
    if diag:
        tasks = [*CODING, *GENERAL]
        lines += ["", "## Diagnostics (not used in decisions): cut share / loop share / mean tokens", ""]
        lines += ["| model | " + " | ".join(tasks) + " |", "|---|" + "---|" * len(tasks)]
        for m, by_task in diag.items():
            cells = [
                f"{by_task[t]['cut_share']:.3f} / {by_task[t]['loop_share']:.3f} / {by_task[t]['mean_tokens']:.0f}"
                for t in tasks
            ]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", f"**Conclusion:** {r['conclusion']}", ""]
    if r.get("outcome_meaning"):
        lines += [f"Meaning and next step (from the prereg): {r['outcome_meaning']}", ""]
    t = r.get("telemetry", {}).get("all", {})
    if t:
        lines.append(
            f"GPU: max {t['temp_c_max']} °C (mean {t['temp_c_mean']}), power max {t['power_w_max']} W "
            f"(mean {t['power_w_mean']}), thermal slowdown share hw {t['hw_thermal_slowdown_share']} / sw "
            f"{t['sw_thermal_slowdown_share']}, {t['samples']} samples"
        )
    return lines
