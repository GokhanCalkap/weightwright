"""M6 Llama pilot (Phase A, pre-registered in ``prereg/M6-llama.yaml``): does a simple weight merge repair a
fine-tune's damage while keeping its gain, on ready-made material with a published trade-off?

Material (chosen 2026-11-09): base Llama-3.2-3B-Instruct and the MergeBench math expert (SFT on DART-Math).
A third-party measurement (FeatCal, arXiv 2605.13030, Table 14) reports GSM8K 72.6 -> 80.6 and IFEval 67.3 -> 53.0.

Stage 1: base and fine-tune answer the same items, eight samples each (Meta's sampling, no thinking mode). The
fine-tune qualifies when its GSM8K gain and its IFEval loss are both large enough and clearly above zero (the gate
below). Otherwise the run stops and says whether a small but clear trade-off or none was seen.
Stage 2 (only if it qualifies): five merges of the fine-tune with the base (WiSE-FT alpha 0.3/0.5/0.7, LiNeS gamma
0.3/0.5) answer the same items. A merge shows "hope" when it keeps at least half of the GSM8K gain, recovers at least
half of the IFEval loss, and the two shares add up to clearly more than 1 (the straight line between base and
fine-tune gives 1).

GSM8K items come from the test split, because the fine-tune's training data (DART-Math) was generated from the GSM8K
train questions, which our dev part uses. Half of the test split (660, hash order) is opened and logged
(``sealed_split_opened``); the other half (659) stays unused, kept as the final test of later work on this material.
MMLU-Pro and HumanEval+ are reported, never used in a decision.

Statistics: an item's score is the mean over its eight samples; paired bootstrap over items (the same resampled
items for every model), 10,000 draws, fixed seed.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from weightwright.bench import splits as suite_splits
from weightwright.bench import tasks as suite
from weightwright.config.settings import Settings
from weightwright.data.splits import hash_order
from weightwright.errors import WwError
from weightwright.experiments.common import (
    BF16,
    NO_AUTH,
    NO_TEACHER,
    model_section,
    phase_a_run,
    write_report,
)
from weightwright.experiments.m6_pilot import (
    _BIG,
    _finite,
    _nan_interval,
    interval,
)
from weightwright.provenance.hashing import sha256_file, sha256_ids
from weightwright.provenance.run import RunDir

PREREG = "M6-llama"
VERSION = 2
BASE = "llama-3.2-3b-instruct"
FINE_TUNE = "mergebench-llama-3.2-3b-math"
TARGET = "gsm8k"  # the fine-tune's domain: the gain is measured here
GUARD = "ifeval"  # the damage is measured here
SECONDARY = ["mmlu-pro", "humanevalplus"]  # reported only
ORDER = ["gsm8k", "ifeval", "mmlu-pro", "humanevalplus"]
MODE = "llama32-instruct"
ITEM_SEED = "m6-llama-v1"
GSM8K_TEST_HALF = 660  # first 660 of the 1,319 test items in hash order (seed m6-llama-v1:gsm8k)
N_ITEMS: dict[str, int | None] = {  # None = the whole dev part; gsm8k: from the test split (see above)
    "gsm8k": GSM8K_TEST_HALF,
    "ifeval": None,
    "mmlu-pro": 300,
    "humanevalplus": None,
}
SEED_INDICES = [0, 1, 2, 3, 4, 5, 6, 7]
GATE = {"gain_min": 0.04, "loss_min": 0.05, "ci": 0.95}
MERGES = [  # (key, method name, params)
    ("wise-ft-0.3", "wise-ft", {"alpha": 0.3}),
    ("wise-ft-0.5", "wise-ft", {"alpha": 0.5}),
    ("wise-ft-0.7", "wise-ft", {"alpha": 0.7}),
    ("lines-0.3", "lines", {"gamma": 0.3}),
    ("lines-0.5", "lines", {"gamma": 0.5}),
]
HOPE = {"share_min": 0.5, "sum_lower_level": 1 - 0.05 / 5, "no_repair_upper_below": 1.25}
BOOT = {"draws": 10000, "seed": 20261109}
OUTCOMES = [
    "stop_no_clear_tradeoff",
    "stop_small_tradeoff",
    "hope",
    "no_repair_by_simple_merges",
    "undetermined",
]
UNSEAL_REASON = (
    "M6-llama: GSM8K dev items come from the train split, which the fine-tune's training data (DART-Math) was "
    "generated from; half A of the test split (660, hash order m6-llama-v1:gsm8k) is used, half B stays unused"
)


# ---- items ------------------------------------------------------------------------------------------------------
def gsm8k_half_a() -> list[str]:
    """Ids of half A of the GSM8K test split. Reads the split file's id list only (no item is evaluated here);
    the run logs the opening with ``SplitSet.unseal``."""
    test = suite_splits.load("gsm8k").parts["sealed"]
    return sorted(hash_order(test, f"{ITEM_SEED}:gsm8k")[:GSM8K_TEST_HALF])


def selected_ids() -> dict[str, list[str]]:
    out = {}
    for t in ORDER:
        if t == "gsm8k":
            out[t] = gsm8k_half_a()
            continue
        dev = suite_splits.load(t).ids("dev")
        n = N_ITEMS[t]
        out[t] = sorted(dev) if n is None else hash_order(dev, f"{ITEM_SEED}:{t}")[:n]
    return out


def pilot_items(settings: Settings) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for t, ids in selected_ids().items():
        by_id = {it["id"]: it for it in suite.load_task_items(settings, suite.get_task(t))}
        out[t] = [by_id[i] for i in ids]
    return out


# ---- statistics -------------------------------------------------------------------------------------------------
def score_arrays(graded: dict[str, dict[str, list[dict]]], items: dict[str, list[dict]]) -> dict:
    """{model: {task: array of per-item mean correctness over the samples}} in the item order of ``items``."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for m, by_task in graded.items():
        out[m] = {}
        for t, rows in by_task.items():
            per: dict[str, list[float]] = {}
            for r in rows:
                per.setdefault(r["id"], []).append(float(r["correct"]))
            n = {len(v) for v in per.values()}
            if n != {len(SEED_INDICES)}:
                raise WwError(f"{m} {t}: samples per item {sorted(n)}, expected {len(SEED_INDICES)}")
            out[m][t] = np.array([np.mean(per[it["id"]]) for it in items[t]], dtype=float)
    return out


def boot_means(scores: dict, draws: int, seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Per model and task: ``draws`` bootstrap means and the observed mean (key ``task:obs``). Items are resampled
    per task with the same indices for every model (paired)."""
    rng = np.random.default_rng(seed)
    models = sorted(scores)
    out: dict[str, dict[str, np.ndarray]] = {m: {} for m in models}
    for t in sorted(next(iter(scores.values()))):
        n = len(scores[models[0]][t])
        idx = rng.integers(0, n, size=(draws, n))
        for m in models:
            out[m][t] = scores[m][t][idx].mean(axis=1)
            out[m][t + ":obs"] = np.array(scores[m][t].mean())
    return out


def _diff(bm: dict, a: str, b: str, task: str) -> tuple[float, np.ndarray]:
    """a − b on ``task``: observed value and bootstrap draws."""
    return float(bm[a][task + ":obs"] - bm[b][task + ":obs"]), bm[a][task] - bm[b][task]


def gate(bm: dict, base: str, ft: str) -> dict[str, Any]:
    """Stage 1. ``qualifies``: gain and loss both >= their minimum with the lower end of the 95 % interval > 0;
    ``small_tradeoff``: both lower ends > 0 but a size below its minimum; else ``no_clear_tradeoff``."""
    g_obs, g = _diff(bm, ft, base, TARGET)
    l_obs, ll = _diff(bm, base, ft, GUARD)
    gain = {"task": TARGET, "value": g_obs, "ci": interval(g, GATE["ci"])}
    loss = {"task": GUARD, "value": l_obs, "ci": interval(ll, GATE["ci"])}
    gain["clear"] = gain["ci"][0] > 0
    loss["clear"] = loss["ci"][0] > 0
    gain["passed"] = gain["clear"] and g_obs >= GATE["gain_min"]
    loss["passed"] = loss["clear"] and l_obs >= GATE["loss_min"]
    if gain["passed"] and loss["passed"]:
        cls, outcome = "qualifies", None
    elif gain["clear"] and loss["clear"]:
        cls, outcome = "small_tradeoff", "stop_small_tradeoff"
    else:
        cls, outcome = "no_clear_tradeoff", "stop_no_clear_tradeoff"
    return {"fine_tune": ft, "gain": gain, "loss": loss, "class": cls, "outcome": outcome}


def repair(bm: dict, base: str, ft: str, merges: list[str]) -> dict:
    """Shares kept/recovered by each merge: kept = (M − base)/(FT − base) on GSM8K, recovered = (M − FT)/(base − FT)
    on IFEval. A bootstrap draw where the fine-tune's gain or loss is <= 0 has no share; such draws count against
    both decisions (below every value for the lower bound, above every value for the upper one)."""
    lo_q = 1 - HOPE["sum_lower_level"]
    g_b, g_f = bm[base][TARGET], bm[ft][TARGET]
    l_b, l_f = bm[base][GUARD], bm[ft][GUARD]
    ok = (g_f - g_b > 0) & (l_b - l_f > 0)
    g_den, l_den = np.where(ok, g_f - g_b, 1.0), np.where(ok, l_b - l_f, 1.0)
    og_b, og_f = float(bm[base][TARGET + ":obs"]), float(bm[ft][TARGET + ":obs"])
    ol_b, ol_f = float(bm[base][GUARD + ":obs"]), float(bm[ft][GUARD + ":obs"])
    out: dict[str, Any] = {}
    for m in merges:
        kept = np.where(ok, (bm[m][TARGET] - g_b) / g_den, np.nan)
        rec = np.where(ok, (bm[m][GUARD] - l_f) / l_den, np.nan)
        s = kept + rec
        lower = float(np.quantile(np.where(ok, s, -_BIG), lo_q))
        upper = float(np.quantile(np.where(ok, s, _BIG), 1 - lo_q))
        o_kept = _share(float(bm[m][TARGET + ":obs"]) - og_b, og_f - og_b)
        o_rec = _share(float(bm[m][GUARD + ":obs"]) - ol_f, ol_b - ol_f)
        out[m] = {
            "gain_kept": o_kept,
            "loss_recovered": o_rec,
            "sum": None if o_kept is None or o_rec is None else o_kept + o_rec,
            "sum_lower": _finite(lower),
            "sum_upper": _finite(upper),
            "gain_kept_ci95": _nan_interval(kept, 0.95),
            "loss_recovered_ci95": _nan_interval(rec, 0.95),
            "draws_without_gap": int((~ok).sum()),
            "hope": bool(
                o_kept is not None
                and o_rec is not None
                and o_kept >= HOPE["share_min"]
                and o_rec >= HOPE["share_min"]
                and lower > 1.0
            ),
            "_upper": upper,
        }
    if any(r["hope"] for r in out.values()):
        verdict = "hope"
    elif all(r["_upper"] < HOPE["no_repair_upper_below"] for r in out.values()):
        verdict = "no_repair_by_simple_merges"
    else:
        verdict = "undetermined"
    for r in out.values():
        r.pop("_upper")
    return {"merges": out, "verdict": verdict}


def _share(num: float, gap: float) -> float | None:
    """Observed share; None when the fine-tune shows no gap (stage 2 runs only after the gate, so not expected)."""
    return num / gap if gap > 0 else None


# ---- prereg check -----------------------------------------------------------------------------------------------
def check_prereg(cfg: dict[str, Any]) -> None:
    if set(cfg.get("outcomes") or {}) != set(OUTCOMES):
        raise RuntimeError(
            f"prereg {PREREG}: outcomes {sorted(cfg.get('outcomes') or {})} differ from {OUTCOMES}"
        )
    want = {
        "version": VERSION,
        "base": BASE,
        "fine_tune": FINE_TUNE,
        "target": TARGET,
        "guard": GUARD,
        "secondary": SECONDARY,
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
            got = {kk: got.get(kk) for kk in v}  # the prereg adds prose keys
        if got != v:
            raise RuntimeError(f"prereg {PREREG}: {k} = {got!r} differs from the code ({v!r})")


# ---- run --------------------------------------------------------------------------------------------------------
def _engine() -> dict[str, Any]:
    from weightwright.experiments.m6 import _gpu_memory, gpu_util_from_free

    used, total = _gpu_memory()
    return {"gpu_memory_utilization": gpu_util_from_free(used, total), "_gpu_used_by_others_mib": used}


def _tokenizer(path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def check_prompts(paths: dict[str, str], items: dict[str, list[dict]]) -> dict[str, str]:
    """Every model must build byte-identical prompts (same chat template and fixed date); returns their sha256."""
    mode = suite.get_mode(MODE)
    digests: dict[str, str] = {}
    for key, path in paths.items():
        tok = _tokenizer(path)
        prompts = [
            suite.chat_prompt(tok, suite.get_task(t), it, mode)
            for t in ORDER
            if t in items
            for it in items[t]
        ]
        digests[key] = hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode("utf-8")).hexdigest()
    if len(set(digests.values())) != 1:
        raise WwError(f"models build different prompts: {digests}", fix="compare their chat templates")
    return digests


def _make_merge(settings: Settings, run: RunDir, key: str, method: str, params: dict) -> dict:
    from weightwright.merge.methods import LiNeS, WiseFT
    from weightwright.merge.writer import RECORD, merge_checkpoints
    from weightwright.models.fetch import load_model_record

    m = WiseFT(alpha=params["alpha"]) if method == "wise-ft" else LiNeS.single_task(params["gamma"])
    base_dir = Path(load_model_record(settings, BASE)["path"])
    ft_dir = Path(load_model_record(settings, FINE_TUNE)["path"])
    out = settings.sub("merges") / run.run_id / f"{FINE_TUNE}--{key}"
    run.log("merge_started", key=key, method=method, params=params, fine_tune=FINE_TUNE, path=str(out))
    rec = merge_checkpoints(base_dir, ft_dir, out, m, allow_extra_vocab_rows=True)
    run.write_json(f"merges/{key}.json", rec)
    run.log("merge_finished", key=key, seconds=rec["seconds"], record_sha256=sha256_file(out / RECORD))
    return {
        "id": f"merge:{key}",
        "path": str(out),
        "method": method,
        "params": params,
        "fine_tune": FINE_TUNE,
        "record_sha256": sha256_file(out / RECORD),
    }


def _evaluate_model(
    run, settings, sampler, key: str, path: str, items: dict, tasks: list[str] | None = None
) -> dict[str, list[dict]]:
    from weightwright.sysinfo import memory_snapshot

    tok = _tokenizer(path)
    mode = suite.get_mode(MODE)
    out = {}
    for t in tasks or ORDER:
        name = f"{key}__{t}"
        sampler.mark(name)
        eng = _engine()
        used = eng.pop("_gpu_used_by_others_mib")
        run.log("evaluation_started", name=name, gpu_used_by_others_mib=used, **eng)
        t0 = time.monotonic()
        graded, _ = suite.evaluate_task(
            run, name, suite.get_task(t), mode, tok, path, items[t], SEED_INDICES, settings, eng
        )
        run.log(
            "evaluation_finished",
            name=name,
            wall_s=round(time.monotonic() - t0, 1),
            telemetry=sampler.summary(name),
            resources=memory_snapshot(),
        )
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
    models = {BASE: model_section(settings, BASE), FINE_TUNE: model_section(settings, FINE_TUNE)}
    digests = check_prompts({k: m["path"] for k, m in models.items()}, items)
    run = phase_a_run(
        settings,
        "m6-llama",
        prereg,
        model={"base": models[BASE], "fine_tunes": [models[FINE_TUNE]], "prompt_sha256": digests},
        datasets=[
            {
                "task": t,
                "source": suite.get_task(t).source,
                "split": "sealed (test), half A" if t == "gsm8k" else "dev",
                "selected_ids": [it["id"] for it in its],
                "selected_ids_sha256": sha256_ids([it["id"] for it in its]),
            }
            for t, its in items.items()
        ],
        seeds=[{"rule": "seed_of(item_id, i)", "seed_indices": SEED_INDICES, "bootstrap": BOOT}],
        sampling={
            MODE: suite.get_mode(MODE).sampling,
            "max_tokens": suite.get_mode(MODE).max_tokens,
            "template_kwargs": suite.get_mode(MODE).template_kwargs,
        },
        budgets={
            "engine": suite.SUITE_ENGINE,
            "answers_per_model": sum(len(v) for v in items.values()) * len(SEED_INDICES),
        },
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    opened = suite_splits.load("gsm8k").unseal("sealed", run.events, UNSEAL_REASON)
    if not set(it["id"] for it in items["gsm8k"]) <= set(opened):
        raise WwError("GSM8K half A is not part of the test split")
    with gpu_lock(settings, f"m6-llama {run.run_id}"), run.failure_guard():
        with GpuSampler(run.path / "telemetry" / "gpu.jsonl") as sampler:
            results = _run_stages(run, settings, sampler, models, items)
            results["telemetry"] = {"all": sampler.summary()}
        results["outcome_meaning"] = prereg["content"]["outcomes"][results["conclusion"]]
        run.record_file("telemetry/gpu.jsonl")
        write_report(
            run,
            "M6 Llama pilot: does a simple merge repair the math expert's damage?",
            results,
            report_lines(results),
        )
        run.finalize()
        return run, results


def _run_stages(run, settings, sampler, models, items) -> dict[str, Any]:
    graded = {
        key: _evaluate_model(run, settings, sampler, key, models[key]["path"], items)
        for key in (BASE, FINE_TUNE)
    }
    scores = score_arrays(graded, items)
    bm = boot_means(scores, BOOT["draws"], BOOT["seed"])
    g = gate(bm, BASE, FINE_TUNE)
    run.log("gate_decided", fine_tune_class=g["class"], outcome=g["outcome"])
    results: dict[str, Any] = {
        "experiment": "M6 Llama pilot v2 (Phase A)",
        "accuracy": _accuracies(scores),
        "diagnostics": diagnostics(graded),
        "stage1": g,
        "stage2": None,
    }
    if g["class"] != "qualifies":
        results["conclusion"] = g["outcome"]
        return results
    merge_models = {key: _make_merge(settings, run, key, method, params) for key, method, params in MERGES}
    run.update_manifest(model={**run.manifest["model"], "merges": list(merge_models.values())})
    for key, mm in merge_models.items():
        graded[key] = _evaluate_model(run, settings, sampler, key, mm["path"], items)
    scores = score_arrays(graded, items)
    bm = boot_means(scores, BOOT["draws"], BOOT["seed"])
    r = repair(bm, BASE, FINE_TUNE, list(merge_models))
    run.log("repair_decided", verdict=r["verdict"])
    results["accuracy"] = _accuracies(scores)
    results["diagnostics"] = diagnostics(graded)
    results["stage2"] = r
    results["conclusion"] = r["verdict"]
    return results


def diagnostics(graded: dict[str, dict[str, list[dict]]]) -> dict[str, dict[str, dict[str, float]]]:
    """Not part of any decision: per model and task, the share of answers cut at max_tokens, the share where the loop
    detector (shadow mode) fired, the mean answer length, and for GSM8K the share without a ``\\boxed{}`` answer (a
    format failure is graded wrong; the fine-tune was trained on another answer format)."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for m, by_task in graded.items():
        out[m] = {}
        for t, rows in by_task.items():
            d = {
                "cut_share": float(np.mean([bool(r["cut"]) for r in rows])),
                "loop_share": float(np.mean([r.get("loop_fired_at_tokens") is not None for r in rows])),
                "mean_tokens": float(np.mean([r["n_tokens"] for r in rows])),
            }
            if t == "gsm8k":
                d["no_answer_share"] = float(np.mean([r.get("pred") is None for r in rows]))
            out[m][t] = d
    return out


def _accuracies(scores: dict) -> dict[str, dict[str, float]]:
    return {m: {t: float(v.mean()) for t, v in by_task.items()} for m, by_task in scores.items()}


def report_lines(r: dict) -> list[str]:
    acc = r["accuracy"]
    lines = [f"## Accuracy (mean over items of the per-item mean of {len(SEED_INDICES)} samples)", ""]
    lines += ["| model | " + " | ".join(ORDER) + " |", "|---|" + "---|" * len(ORDER)]
    for m, a in acc.items():
        lines.append(f"| {m} | " + " | ".join(f"{a[t]:.3f}" for t in ORDER) + " |")
    s1 = r.get("stage1")
    if s1:  # the dev smoke has no gate
        lines += ["", "## Stage 1 gate", ""]
        for name in ("gain", "loss"):
            d = s1[name]
            lines.append(
                f"- {name} ({d['task']}): {d['value']:+.3f} (95 % CI {d['ci'][0]:+.3f} … {d['ci'][1]:+.3f}); "
                f"clearly above zero: {d['clear']}; passed: {d['passed']}"
            )
        lines.append(f"- class: {s1['class']}")
    secs = r.get("evaluation_seconds") or {}
    if secs:
        lines += ["", "## Evaluation seconds", "", "| evaluation | seconds |", "|---|---|"]
        lines += [f"| {k} | {v:.0f} |" for k, v in secs.items()]
    if r["stage2"]:
        lines += ["", "## Stage 2: merges", ""]
        lines += [
            "| merge | gain kept | loss recovered | sum | sum bounds | draws without gap | hope |",
            "|---|---|---|---|---|---|---|",
        ]

        def b(v: float | None, inf: str) -> str:
            return inf if v is None else f"{v:.2f}"

        for m, x in r["stage2"]["merges"].items():
            lines.append(
                f"| {m} | {b(x['gain_kept'], '-')} | {b(x['loss_recovered'], '-')} | {b(x['sum'], '-')} "
                f"| {b(x['sum_lower'], '-inf')} … {b(x['sum_upper'], '+inf')} | {x['draws_without_gap']} "
                f"| {x['hope']} |"
            )
    diag = r.get("diagnostics") or {}
    if diag:
        lines += ["", "## Diagnostics (not used in decisions): cut share / loop share / mean tokens", ""]
        lines += [
            "| model | " + " | ".join(ORDER) + " | gsm8k no answer |",
            "|---|" + "---|" * (len(ORDER) + 1),
        ]
        for m, by_task in diag.items():
            cells = [
                f"{by_task[t]['cut_share']:.3f} / {by_task[t]['loop_share']:.3f} / "
                f"{by_task[t]['mean_tokens']:.0f}"
                for t in ORDER
            ]
            lines.append(f"| {m} | " + " | ".join(cells) + f" | {by_task['gsm8k']['no_answer_share']:.3f} |")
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


# ---- development smoke (not evidence) ---------------------------------------------------------------------------
SMOKE_ITEMS = 40


def smoke_items(settings: Settings) -> dict[str, list[dict[str, Any]]]:
    """40 dev items per task (GSM8K from its dev part, the train split: the test split stays closed in a smoke)."""
    out = {}
    for t in ORDER:
        by_id = {it["id"]: it for it in suite.load_task_items(settings, suite.get_task(t))}
        ids = hash_order(suite_splits.load(t).ids("dev"), f"{ITEM_SEED}:smoke:{t}")[:SMOKE_ITEMS]
        out[t] = [by_id[i] for i in ids]
    return out


def run_smoke(settings: Settings) -> tuple[RunDir, dict]:
    """Dev run before the prereg run: base, fine-tune and one merge (WiSE-FT 0.5) on 40 dev items per task with the
    pilot's mode and samples. Checks that both models and a merge load and answer, that prompts are identical,
    the GSM8K answer format, and measures time per evaluation for the run estimate."""
    from weightwright.campaign.state import gpu_lock
    from weightwright.sysinfo import GpuSampler

    items = smoke_items(settings)
    models = {BASE: model_section(settings, BASE), FINE_TUNE: model_section(settings, FINE_TUNE)}
    settings.ensure()
    digests = check_prompts({k: m["path"] for k, m in models.items()}, items)
    run = RunDir.create(
        settings.runs_dir,
        kind="m6-llama-smoke",
        phase="dev",
        model={"base": models[BASE], "fine_tunes": [models[FINE_TUNE]], "prompt_sha256": digests},
        datasets=[
            {
                "task": t,
                "source": suite.get_task(t).source,
                "split": "dev",
                "selected_ids": [it["id"] for it in its],
                "selected_ids_sha256": sha256_ids([it["id"] for it in its]),
            }
            for t, its in items.items()
        ],
        seeds=[{"rule": "seed_of(item_id, i)", "seed_indices": SEED_INDICES}],
        sampling={
            MODE: suite.get_mode(MODE).sampling,
            "max_tokens": suite.get_mode(MODE).max_tokens,
            "template_kwargs": suite.get_mode(MODE).template_kwargs,
        },
        budgets={"smoke_items": SMOKE_ITEMS, "engine": suite.SUITE_ENGINE},
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    with gpu_lock(settings, f"m6-llama-smoke {run.run_id}"), run.failure_guard():
        with GpuSampler(run.path / "telemetry" / "gpu.jsonl") as sampler:
            t0 = time.monotonic()
            graded = {
                key: _evaluate_model(run, settings, sampler, key, models[key]["path"], items)
                for key in (BASE, FINE_TUNE)
            }
            mm = _make_merge(settings, run, "wise-ft-0.5", "wise-ft", {"alpha": 0.5})
            graded["wise-ft-0.5"] = _evaluate_model(run, settings, sampler, "wise-ft-0.5", mm["path"], items)
            wall = time.monotonic() - t0
            results = {
                "experiment": "M6 Llama smoke (dev, not evidence)",
                "accuracy": _accuracies(score_arrays(graded, items)),
                "diagnostics": diagnostics(graded),
                "wall_seconds": round(wall, 1),
                "evaluation_seconds": _evaluation_seconds(run),
                "telemetry": {"all": sampler.summary()},
            }
        run.record_file("telemetry/gpu.jsonl")
        lines = report_lines({**results, "stage1": None, "stage2": None, "conclusion": "dev smoke"})
        write_report(run, "M6 Llama smoke (dev)", results, lines)
        run.finalize()
        return run, results


def _evaluation_seconds(run: RunDir) -> dict[str, float]:
    return {
        e["data"]["name"]: e["data"]["wall_s"]
        for e in run.events.entries()
        if e["event"] == "evaluation_finished"
    }
