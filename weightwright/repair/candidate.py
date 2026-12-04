"""Evaluate one repaired model of the M6 Llama material on the pilot's dev items (development, not evidence).

The candidate answers GSM8K test half A (660 items) and IFEval dev (270) — the pilot's items, prompts, sampling and
seeds, eight samples per item — so every comparison with the pilot's seven models (base, fine-tune, WiSE-FT
0.3/0.5/0.7, LiNeS 0.3/0.5) is paired item by item and seed by seed. The pilot run is verified before its outputs are
used. GSM8K half B and the IFEval sealed half are never touched here; they are the final test of later work.

Reported for the candidate: accuracy (strict GSM8K grader: the last ``\\boxed{}``; lenient grader for information:
the boxed answer if present, else the last number), differences to each pilot model with paired 95 % bootstrap
intervals, the share of the fine-tune's GSM8K gain it keeps and of its IFEval loss it recovers, and diagnostics.
These items have now been used for selection, so a dev result is never a claim; the claim needs the sealed final.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from weightwright.bench import splits as suite_splits
from weightwright.bench import tasks as suite
from weightwright.config.settings import Settings
from weightwright.domains import math as mathd
from weightwright.errors import WwError
from weightwright.experiments import m6_llama as ml
from weightwright.experiments.common import BF16, NO_AUTH, NO_TEACHER, model_section, write_report
from weightwright.experiments.m6_pilot import _nan_interval, interval
from weightwright.provenance.hashing import sha256_file, sha256_ids
from weightwright.provenance.run import RunDir

PILOT_RUN = "20261109T143739Z-m6-llama-ffca5d"
MERGE_KEYS = [k for k, _, _ in ml.MERGES]
REFERENCES = [ml.BASE, ml.FINE_TUNE, *MERGE_KEYS]
DEFAULT_TASKS = ["gsm8k", "ifeval"]
SIDE_TASKS = ["mmlu-pro", "humanevalplus"]  # the pilot's secondary tasks: side effects of a candidate
SIDE_LIMIT = -0.02  # flag "side effect" when the whole interval of candidate minus base is below this
SIDE_KIND = "m6-llama-side-effects"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
WORKSPACE_FILE = ".ww-workspace.json"
DEV_REASON = (
    "M6 repair exploration (dev): GSM8K test half A only, the items the pilot run opened; half B stays closed for "
    "the final test"
)
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


# ---- grading ----------------------------------------------------------------------------------------------------
def lenient_pred(text: str) -> str | None:
    """The last ``\\boxed{}`` if there is one, else the last number in the text (commas removed)."""
    boxed = mathd.extract_answer(text)
    if boxed is not None:
        return boxed
    nums = _NUM.findall(text)
    return nums[-1].replace(",", "") if nums else None


def lenient_scores(raw_rows: list[dict], items: list[dict]) -> np.ndarray:
    """Per-item mean of the lenient grade over the samples, in the order of ``items``."""
    gold = {it["id"]: it["answer"] for it in items}
    per: dict[str, list[float]] = {}
    for r in raw_rows:
        if r["id"] not in gold:
            raise WwError(f"answer for unknown item {r['id']}")
        pred = lenient_pred(r["text"])
        per.setdefault(r["id"], []).append(float(mathd.is_correct(pred, gold[r["id"]])))
    n = {len(v) for v in per.values()}
    if n != {len(ml.SEED_INDICES)} or len(per) != len(items):
        raise WwError(f"lenient grading: samples per item {sorted(n)}, items {len(per)} of {len(items)}")
    return np.array([np.mean(per[it["id"]]) for it in items], dtype=float)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---- references -------------------------------------------------------------------------------------------------
def pilot_dir(settings: Settings) -> Path:
    return Path(settings.runs_dir) / PILOT_RUN


def load_references(
    settings: Settings, tasks: list[str], items: dict[str, list[dict]]
) -> tuple[dict[str, dict[str, list[dict]]], dict[str, np.ndarray]]:
    """Graded rows of the pilot's seven models for ``tasks`` and their lenient GSM8K scores. Verifies the pilot run
    first (hashes of every file), so a changed reference file stops the evaluation."""
    from weightwright.provenance.run import verify_run

    p = pilot_dir(settings)
    rep = verify_run(p)
    if not rep.ok:
        raise WwError(f"pilot run {PILOT_RUN} does not verify: {rep.problems[:3]}")
    graded: dict[str, dict[str, list[dict]]] = {}
    lenient: dict[str, np.ndarray] = {}
    for key in REFERENCES:
        graded[key] = {t: read_jsonl(p / "outputs" / f"{key}__{t}_graded.jsonl") for t in tasks}
        if "gsm8k" in tasks:
            lenient[key] = lenient_scores(read_jsonl(p / "outputs" / f"{key}__gsm8k.jsonl"), items["gsm8k"])
    return graded, lenient


# ---- statistics -------------------------------------------------------------------------------------------------
def _boot(
    arrays: dict[str, np.ndarray], draws: int, seed: int
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Bootstrap means with the same resampled items for every model (one task)."""
    rng = np.random.default_rng(seed)
    n = len(next(iter(arrays.values())))
    idx = rng.integers(0, n, size=(draws, n))
    return {m: a[idx].mean(axis=1) for m, a in arrays.items()}, {
        m: float(a.mean()) for m, a in arrays.items()
    }


def compare(
    scores: dict[str, dict[str, np.ndarray]], lenient: dict[str, np.ndarray], cand: str
) -> dict[str, Any]:
    """Candidate minus each reference, per task (strict) and on lenient GSM8K: observed value and paired 95 %
    bootstrap interval; and the shares kept / recovered (when both GSM8K and IFEval were evaluated)."""
    tasks = list(scores[cand])
    out: dict[str, Any] = {"diffs": {}, "lenient_diffs": {}, "shares": None}
    for t in tasks:
        draws, obs = _boot({m: scores[m][t] for m in scores}, ml.BOOT["draws"], ml.BOOT["seed"])
        out["diffs"][t] = {
            ref: {"value": obs[cand] - obs[ref], "ci95": interval(draws[cand] - draws[ref], 0.95)}
            for ref in REFERENCES
        }
    if lenient:
        draws, obs = _boot(lenient, ml.BOOT["draws"], ml.BOOT["seed"])
        out["lenient_diffs"] = {
            ref: {"value": obs[cand] - obs[ref], "ci95": interval(draws[cand] - draws[ref], 0.95)}
            for ref in REFERENCES
        }
    if ml.TARGET in tasks and ml.GUARD in tasks:
        bm = ml.boot_means(
            {m: {t: scores[m][t] for t in (ml.TARGET, ml.GUARD)} for m in scores},
            ml.BOOT["draws"],
            ml.BOOT["seed"],
        )
        r = ml.repair(bm, ml.BASE, ml.FINE_TUNE, [cand])["merges"][cand]
        keep = ("gain_kept", "loss_recovered", "sum", "gain_kept_ci95", "loss_recovered_ci95")
        out["shares"] = {k: r[k] for k in keep}
        g_b, g_f = bm[ml.BASE][ml.TARGET], bm[ml.FINE_TUNE][ml.TARGET]
        l_b, l_f = bm[ml.BASE][ml.GUARD], bm[ml.FINE_TUNE][ml.GUARD]
        ok = (g_f - g_b > 0) & (l_b - l_f > 0)
        kept = (bm[cand][ml.TARGET] - g_b) / np.where(ok, g_f - g_b, 1.0)
        rec = (bm[cand][ml.GUARD] - l_f) / np.where(ok, l_b - l_f, 1.0)
        out["shares"]["sum_ci95"] = _nan_interval(np.where(ok, kept + rec, np.nan), 0.95)
    return out


def target_check(acc: dict[str, dict[str, float]], cand: str) -> dict[str, Any] | None:
    """The operator's stated aim, observed on dev only: GSM8K at least WiSE-FT 0.5's, IFEval at least the
    base's. Information, not a decision."""
    a = acc[cand]
    if "gsm8k" not in a or "ifeval" not in a:
        return None
    g_ref, i_ref = acc["wise-ft-0.5"]["gsm8k"], acc[ml.BASE]["ifeval"]
    return {
        "gsm8k": a["gsm8k"],
        "gsm8k_reference_wise_ft_0.5": g_ref,
        "ifeval": a["ifeval"],
        "ifeval_reference_base": i_ref,
        "both_reached": bool(a["gsm8k"] >= g_ref and a["ifeval"] >= i_ref),
    }


def side_effect_guard(comparison: dict[str, Any], tasks: list[str], limit: float = SIDE_LIMIT) -> dict:
    """Per task: candidate minus base with its paired 95 % interval; ``flag`` when the whole interval is below
    ``limit`` (the editor's closing plan, written before the measurement)."""
    out = {}
    for t in tasks:
        d = comparison["diffs"][t][ml.BASE]
        out[t] = {
            "value": d["value"],
            "ci95": list(d["ci95"]),
            "limit": limit,
            "flag": bool(d["ci95"][1] < limit),
        }
    return out


# ---- workspace budget -------------------------------------------------------------------------------------------
def read_workspace(path: str | Path) -> dict:
    f = Path(path) / WORKSPACE_FILE
    if not f.is_file():
        raise WwError(f"{path} is not a repair workspace (no {WORKSPACE_FILE})")
    return json.loads(f.read_text(encoding="utf-8"))


def used_candidates(settings: Settings, workspace_id: str) -> list[str]:
    """Finished, non-failed candidate runs of a workspace (a run that failed for an outside reason does not count)."""
    out = []
    for p in sorted(Path(settings.runs_dir).glob("*-m6-llama-candidate-*")):
        mf, res = p / "manifest.json", p / "results.json"
        if not (mf.is_file() and res.is_file() and (p / "checksums.sha256").is_file()):
            continue
        m = json.loads(mf.read_text(encoding="utf-8"))
        if (m.get("model") or {}).get("workspace", {}).get("id") != workspace_id:
            continue
        if json.loads(res.read_text(encoding="utf-8")).get("status") == "failed":
            continue
        out.append(p.name)
    return out


# ---- candidate model --------------------------------------------------------------------------------------------
def candidate_section(path: Path, name: str) -> dict[str, Any]:
    from weightwright.merge.writer import RECORD

    if not (path / "config.json").is_file():
        raise WwError(f"{path} is not a model folder (no config.json)")
    rec_path = path / RECORD
    sec: dict[str, Any] = {"name": name, "path": str(path)}
    if rec_path.is_file():
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        sec["merge_record_sha256"] = sha256_file(rec_path)
        sec["method"] = rec.get("method")
        sec["params"] = rec.get("params")
        sec["files"] = rec.get("files")
        sec["inputs"] = {"base": rec.get("base"), "fine_tune": rec.get("fine_tune")}
    else:
        sec["method"] = "unrecorded"
        weights = sorted(path.glob("*.safetensors"))
        sec["files"] = {p.name: {"sha256": sha256_file(p), "size": p.stat().st_size} for p in weights}
    return sec


def run_candidate(
    settings: Settings,
    model_path: str | Path,
    name: str,
    *,
    editor: str | None = None,
    rationale: str | Path | None = None,
    tasks: list[str] | None = None,
    workspace: str | Path | None = None,
    side_effects: bool = False,
) -> tuple[RunDir, dict[str, Any]]:
    """``side_effects``: measure an already evaluated candidate on the pilot's secondary tasks (MMLU-Pro dev,
    HumanEval+). Such a run has its own kind, does not use the workspace's candidate budget (nothing is selected
    with it) and reports the side-effect guard."""
    from weightwright.campaign.state import gpu_lock
    from weightwright.sysinfo import GpuSampler

    if side_effects and tasks is not None:
        raise WwError("a side-effect run has fixed tasks", fix=f"it evaluates {SIDE_TASKS}")
    tasks = SIDE_TASKS if side_effects else (tasks or DEFAULT_TASKS)
    bad = [t for t in tasks if t not in ml.ORDER]
    if bad:
        raise WwError(f"unknown tasks {bad}", fix=f"choose from {ml.ORDER}")
    tasks = [t for t in ml.ORDER if t in tasks]
    if not NAME_RE.match(name):
        raise WwError(f"bad candidate name {name!r}", fix="lowercase letters, digits and dashes, at most 41")
    model_path = Path(model_path)
    ws = None
    if workspace is not None:
        ws = read_workspace(workspace)
        used = used_candidates(settings, ws["id"])
        if not side_effects and len(used) >= ws["budget"]:
            raise WwError(
                f"workspace {ws['id']}: candidate budget {ws['budget']} used ({', '.join(used)})",
                fix="the operator decides whether to raise it (`ww repair budget`)",
            )
        ws = {
            "id": ws["id"],
            "path": str(workspace),
            "budget": ws["budget"],
            "used_before": used,
            "counts_against_budget": not side_effects,
        }
    cand = f"cand-{name}"
    kind = SIDE_KIND if side_effects else "m6-llama-candidate"
    all_items = ml.pilot_items(settings)
    items = {t: all_items[t] for t in tasks}
    sec = candidate_section(model_path, name)
    base = model_section(settings, ml.BASE)
    digests = ml.check_prompts({ml.BASE: base["path"], cand: str(model_path)}, items)
    settings.ensure()
    run = RunDir.create(
        settings.runs_dir,
        kind=kind,
        phase="dev",
        model={
            "candidate": sec,
            "base": base,
            "fine_tune": model_section(settings, ml.FINE_TUNE),
            "editor": editor,
            "workspace": ws,
            "references": {"run": PILOT_RUN, "models": REFERENCES},
            "prompt_sha256": digests,
        },
        datasets=[
            {
                "task": t,
                "source": suite.get_task(t).source,
                "split": "sealed (test), half A, opened by the pilot" if t == "gsm8k" else "dev",
                "selected_ids": [it["id"] for it in its],
                "selected_ids_sha256": sha256_ids([it["id"] for it in its]),
            }
            for t, its in items.items()
        ],
        seeds=[{"rule": "seed_of(item_id, i)", "seed_indices": ml.SEED_INDICES, "bootstrap": ml.BOOT}],
        sampling={
            ml.MODE: suite.get_mode(ml.MODE).sampling,
            "max_tokens": suite.get_mode(ml.MODE).max_tokens,
            "template_kwargs": suite.get_mode(ml.MODE).template_kwargs,
        },
        budgets={
            "engine": suite.SUITE_ENGINE,
            "answers": sum(len(v) for v in items.values()) * len(ml.SEED_INDICES),
        },
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    if rationale is not None:
        run.write_text("inputs/rationale.md", Path(rationale).read_text(encoding="utf-8"))
    from weightwright.merge.writer import RECORD

    if (model_path / RECORD).is_file():
        run.write_text("inputs/merge_record.json", (model_path / RECORD).read_text(encoding="utf-8"))
    if "gsm8k" in tasks:
        opened = suite_splits.load("gsm8k").unseal("sealed", run.events, DEV_REASON)
        if not {it["id"] for it in items["gsm8k"]} <= set(opened):
            raise WwError("GSM8K half A is not part of the test split")
    with gpu_lock(settings, f"{kind} {run.run_id}"), run.failure_guard():
        ref_graded, ref_lenient = load_references(settings, tasks, items)
        with GpuSampler(run.path / "telemetry" / "gpu.jsonl") as sampler:
            t0 = time.monotonic()
            graded = ml._evaluate_model(run, settings, sampler, cand, str(model_path), items, tasks)
            wall = time.monotonic() - t0
            telemetry = sampler.summary()
        run.record_file("telemetry/gpu.jsonl")
        all_graded = {**ref_graded, cand: graded}
        scores = ml.score_arrays(all_graded, items)
        lenient = dict(ref_lenient)
        if "gsm8k" in tasks:
            lenient[cand] = lenient_scores(suite.read_rows(run, f"{cand}__gsm8k"), items["gsm8k"])
        acc = {m: {t: float(v.mean()) for t, v in by.items()} for m, by in scores.items()}
        comparison = compare(scores, lenient, cand)
        results = {
            "experiment": (
                "M6 Llama repair candidate: side effects on the secondary tasks (dev, not evidence)"
                if side_effects
                else "M6 Llama repair candidate (dev, not evidence)"
            ),
            "candidate": name,
            "candidate_key": cand,
            "editor": editor,
            "tasks": tasks,
            "accuracy": acc,
            "lenient_gsm8k": {m: float(v.mean()) for m, v in lenient.items()},
            "comparison": comparison,
            "side_effect_guard": side_effect_guard(comparison, tasks) if side_effects else None,
            "target_check": target_check(acc, cand),
            "diagnostics": ml.diagnostics({cand: graded}),
            "wall_seconds": round(wall, 1),
            "evaluation_seconds": ml._evaluation_seconds(run),
            "telemetry": {"all": telemetry},
            "workspace": ws,
        }
        title = f"M6 Llama repair candidate `{name}`" + (": side effects (dev)" if side_effects else " (dev)")
        write_report(run, title, results, report_lines(results, sec))
        run.finalize()
        return run, results


# ---- report -----------------------------------------------------------------------------------------------------
def _ci(d: dict) -> str:
    lo, hi = d["ci95"]
    return f"{100 * d['value']:+.1f} ({100 * lo:+.1f} … {100 * hi:+.1f})"


def report_lines(r: dict, sec: dict | None = None) -> list[str]:
    cand, tasks = r["candidate_key"], r["tasks"]
    guard = r.get("side_effect_guard")
    lines = []
    if guard:
        flagged = [t for t, g in guard.items() if g["flag"]]
        lines += [
            f"**Side-effect guard: {'SIDE EFFECT on ' + ', '.join(flagged) if flagged else 'no flag'}** (flag when "
            "the whole 95 % interval of candidate minus base is below the limit):",
        ]
        lines += [
            f"- {t}: candidate minus base {_ci(g)} points, limit {100 * g['limit']:+.1f}; flag: {g['flag']}"
            for t, g in guard.items()
        ]
        lines += [
            "",
            "**Development run, not evidence.** The pilot's secondary tasks (dev items), measured for a candidate "
            "that was",
            "already chosen; nothing is selected with this run.",
        ]
    else:
        lines += [
            "**Development run, not evidence.** These items were used by the pilot and are now used for selection; "
            "a",
            "claim needs the sealed final (GSM8K test half B, IFEval sealed half).",
        ]
    lines += ["", f"- candidate: `{r['candidate']}`; editor: {r.get('editor') or 'not given'}"]
    if sec:
        p = sec.get("params") or {}
        rules = p.get("rules")
        if rules is not None:
            desc = f"{sec.get('method')}, default {p.get('default')}, {len(rules)} rules"
        else:
            desc = f"{sec.get('method')} {p}"
        lines.append(f"- model: {desc}")
    if r.get("workspace"):
        w = r["workspace"]
        if w.get("counts_against_budget", True):
            lines.append(f"- workspace {w['id']}: candidate {len(w['used_before']) + 1} of {w['budget']}")
        else:
            lines.append(f"- workspace {w['id']}: outside the candidate budget (no selection)")
    has_g = "gsm8k" in tasks
    cols = tasks + (["gsm8k lenient"] if has_g else [])
    lines += ["", "## Accuracy (per-item mean of 8 samples, then mean over items; %)", ""]
    lines += ["| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for m in [*REFERENCES, cand]:
        cells = [f"{100 * r['accuracy'][m][t]:.1f}" for t in tasks]
        if has_g:
            cells.append(f"{100 * r['lenient_gsm8k'][m]:.1f}")
        name = f"**{m}**" if m == cand else m
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Candidate minus each model (points, paired 95 % bootstrap interval)", ""]
    lines += ["| reference | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    c = r["comparison"]
    for ref in REFERENCES:
        cells = [_ci(c["diffs"][t][ref]) for t in tasks]
        if has_g:
            cells.append(_ci(c["lenient_diffs"][ref]))
        lines.append(f"| {ref} | " + " | ".join(cells) + " |")
    s = c.get("shares")
    if s:

        def f(v):
            return "-" if v is None else f"{v:.2f}"

        def iv(x):
            return f"({f(x[0])} … {f(x[1])})"

        lines += [
            "",
            "## Shares (straight line between base and fine-tune: kept + recovered = 1)",
            "",
            f"- GSM8K gain kept: {f(s['gain_kept'])} {iv(s['gain_kept_ci95'])}",
            f"- IFEval loss recovered: {f(s['loss_recovered'])} {iv(s['loss_recovered_ci95'])}",
            f"- sum: {f(s['sum'])} {iv(s['sum_ci95'])}",
        ]
    tc = r.get("target_check")
    if tc:
        lines += [
            "",
            f"Operator's aim (dev, information): GSM8K {100 * tc['gsm8k']:.1f} vs WiSE-FT 0.5 "
            f"{100 * tc['gsm8k_reference_wise_ft_0.5']:.1f}; IFEval {100 * tc['ifeval']:.1f} vs base "
            f"{100 * tc['ifeval_reference_base']:.1f}; both reached: {tc['both_reached']}",
        ]
    d = r["diagnostics"][cand]
    lines += ["", "## Diagnostics (candidate)", ""]
    for t in tasks:
        extra = f", no `\\boxed{{}}` {d[t]['no_answer_share']:.3f}" if t == "gsm8k" else ""
        lines.append(
            f"- {t}: cut {d[t]['cut_share']:.3f}, loop {d[t]['loop_share']:.3f}, mean tokens "
            f"{d[t]['mean_tokens']:.0f}{extra}"
        )
    secs = r.get("evaluation_seconds") or {}
    if secs:
        lines.append("- seconds: " + ", ".join(f"{k} {v:.0f}" for k, v in secs.items()))
    t = (r.get("telemetry") or {}).get("all") or {}
    if t:
        lines.append(
            f"- GPU: max {t.get('temp_c_max')} °C, mean {t.get('temp_c_mean')} °C; hw slowdown "
            f"{t.get('hw_thermal_slowdown_share')}"
        )
    return lines
