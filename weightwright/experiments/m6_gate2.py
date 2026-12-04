"""Gate 2, block 1 (Phase A): is there a gain and a damage to repair in a MergeBench expert, on our graders?

The second material of M6 (the gate-2 proposal, section 9, and the decisions of 2026-11-11, written in the
prereg). One pre-registration per material: ``prereg/M6-gate2-<material>.yaml``.

Stage 1: the base and each expert answer the same items, sixteen samples each. An expert *qualifies* when its gain
(expert − base on its gain tasks, pooled over their items) and its damage (base − expert on IFEval) both have a
95 % paired bootstrap interval above zero and the damage is at least 3 points. The first qualifying expert in the
material's order of preference is selected. With none the outcome is ``not_measurable`` and the run ends.
Stage 2 (only for the selected expert; reported, no decision depends on it): WiSE-FT 0.3 and 0.5 of that expert
answer the same items.

Items: HumanEval+ and MBPP+ are cut in halves by hash order (seed ``m6-gate2-v1``); half A is used here, half B is
not read by this experiment and is kept for a final. IFEval: the dev half (the sealed half was used once, in the
final of the first material). GSM8K (math experts only): test half A of the first material.

Statistics: an item's score is the mean over its samples; paired bootstrap over items (the same resampled items for
every model, drawn per task), 10,000 draws, fixed seed, percentile intervals. A pooled value weights each task by
its number of items.

A stopped run is not finalized: starting the command again continues it (finished evaluations are reused,
generation resumes inside an evaluation). A finished run cannot be started again.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from weightwright.bench import splits as suite_splits
from weightwright.bench import tasks as suite
from weightwright.config.settings import Settings
from weightwright.data.splits import hash_order
from weightwright.errors import WwError
from weightwright.experiments import m6_llama as ml
from weightwright.experiments import m6_llama_final as mf
from weightwright.experiments.common import (
    BF16,
    NO_AUTH,
    NO_TEACHER,
    model_section,
    phase_a_run,
    write_report,
)
from weightwright.experiments.m6_pilot import _nan_interval, interval
from weightwright.provenance.hashing import sha256_file, sha256_ids
from weightwright.provenance.run import CHECKSUMS, RunDir

GUARD = "ifeval"  # the damage is measured here
TASK_ORDER = ["ifeval", "humanevalplus", "mbppplus", "gsm8k"]
CODING = ("humanevalplus", "mbppplus")
LENIENT = "gsm8k-lenient"  # reported next to the strict grader for math experts, never used in a decision
ITEM_SEED = "m6-gate2-v1"
HALF_A = {"humanevalplus": 82, "mbppplus": 189}  # of 164 and 378, first in hash order
SEED_INDICES = list(range(16))
GATE = {"ci": 0.95, "loss_min": 0.03}
MERGES = [  # (key, method name, params); stage 2
    ("wise-ft-0.3", "wise-ft", {"alpha": 0.3}),
    ("wise-ft-0.5", "wise-ft", {"alpha": 0.5}),
]
BOOT = {"draws": 10000, "seed": 20261111}
OUTCOMES = ["measurable", "not_measurable"]
GSM8K_REASON = (
    "M6 gate 2: GSM8K test half A (660 items, hash order m6-llama-v1:gsm8k), the items the first material's pilot "
    "used; the math expert's training data (DART-Math) was generated from the GSM8K train questions"
)


@dataclass(frozen=True)
class Expert:
    key: str  # "coding" | "math"
    model_id: str
    gain_tasks: tuple[str, ...]


@dataclass(frozen=True)
class Material:
    name: str
    prereg: str
    version: int
    base: str
    experts: tuple[Expert, ...]  # in the order of preference
    mode: str
    allow_extra_vocab_rows: bool = False

    @property
    def kind(self) -> str:
        return f"m6-gate2-{self.name}"

    @property
    def tasks(self) -> list[str]:
        gain = {t for e in self.experts for t in e.gain_tasks}
        return [t for t in TASK_ORDER if t == GUARD or t in gain]

    def tasks_of(self, expert: Expert) -> list[str]:
        """An expert (and its merges) answers the guard and its own gain tasks; the base answers everything."""
        return [t for t in TASK_ORDER if t == GUARD or t in expert.gain_tasks]


MATERIALS = {
    m.name: m
    for m in (
        Material(
            name="llama-coding",
            prereg="M6-gate2-llama-coding",
            version=1,
            base="llama-3.2-3b-instruct",
            experts=(Expert("coding", "mergebench-llama-3.2-3b-coding", CODING),),
            mode="llama32-instruct",
        ),
        Material(
            name="gemma",
            prereg="M6-gate2-gemma",
            version=1,
            base="gemma-2-2b-it",
            experts=(  # the coding expert is preferred: its gain is graded by running tests
                Expert("coding", "mergebench-gemma-2-2b-it-coding", CODING),
                Expert("math", "mergebench-gemma-2-2b-it-math", ("gsm8k",)),
            ),
            mode="gemma2-it",
        ),
    )
}


def get_material(name: str) -> Material:
    if name not in MATERIALS:
        raise WwError(f"unknown material {name!r}", fix=f"use one of: {', '.join(sorted(MATERIALS))}")
    return MATERIALS[name]


# ---- items ------------------------------------------------------------------------------------------------------
def halves(task: str) -> tuple[list[str], list[str]]:
    """(half A, half B) of a coding task's ids. Half B is only listed (its hash goes into the prereg)."""
    order = hash_order(suite_splits.load(task).ids("dev"), f"{ITEM_SEED}:{task}")
    return sorted(order[: HALF_A[task]]), sorted(order[HALF_A[task] :])


def selected_ids(mat: Material) -> dict[str, list[str]]:
    out = {}
    for t in mat.tasks:
        if t == "gsm8k":
            out[t] = ml.gsm8k_half_a()
        elif t in HALF_A:
            out[t] = halves(t)[0]
        else:
            out[t] = sorted(suite_splits.load(t).ids("dev"))
    return out


def load_items(settings: Settings, ids: dict[str, list[str]]) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for t, want in ids.items():
        by_id = {it["id"]: it for it in suite.load_task_items(settings, suite.get_task(t))}
        out[t] = [by_id[i] for i in want]
    return out


# ---- statistics -------------------------------------------------------------------------------------------------
def score_arrays(
    graded: dict[str, dict[str, list[dict]]], items: dict[str, list[dict]], n_samples: int
) -> dict[str, dict[str, np.ndarray]]:
    """{model: {task: per-item mean correctness over the samples}} in the item order of ``items``."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for m, by_task in graded.items():
        out[m] = {}
        for t, rows in by_task.items():
            per: dict[str, list[float]] = {}
            for r in rows:
                per.setdefault(r["id"], []).append(float(r["correct"]))
            n = {len(v) for v in per.values()}
            if n != {n_samples} or set(per) != {it["id"] for it in items[t]}:
                raise WwError(
                    f"{m} {t}: samples per item {sorted(n)} (expected {n_samples}), "
                    f"{len(per)} of {len(items[t])} items"
                )
            out[m][t] = np.array([np.mean(per[it["id"]]) for it in items[t]], dtype=float)
    return out


def boot_means(scores: dict[str, dict[str, np.ndarray]], draws: int, seed: int) -> dict:
    """Per model and task: ``draws`` bootstrap means and the observed mean (key ``task:obs``). Items are resampled
    per task (tasks in sorted order) with the same indices for every model that answered the task, so the draws
    of a task do not depend on which other models are in ``scores``."""
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, np.ndarray]] = {m: {} for m in scores}
    for t in sorted({t for by_task in scores.values() for t in by_task}):
        models = [m for m in sorted(scores) if t in scores[m]]
        n = len(scores[models[0]][t])
        idx = rng.integers(0, n, size=(draws, n))
        for m in models:
            out[m][t] = scores[m][t][idx].mean(axis=1)
            out[m][t + ":obs"] = np.array(scores[m][t].mean())
    return out


def pooled(bm: dict, model: str, tasks: tuple[str, ...] | list[str], n_items: dict[str, int]):
    """Item-weighted mean over ``tasks``: (observed value, bootstrap draws)."""
    w = np.array([n_items[t] for t in tasks], dtype=float)
    w /= w.sum()
    obs = float(sum(w[i] * float(bm[model][t + ":obs"]) for i, t in enumerate(tasks)))
    draws = sum(w[i] * bm[model][t] for i, t in enumerate(tasks))
    return obs, draws


def _delta(bm: dict, a: str, b: str, tasks, n_items: dict[str, int]) -> dict[str, Any]:
    """a − b on the pooled ``tasks``: value and 95 % interval."""
    ao, ad = pooled(bm, a, tasks, n_items)
    bo, bd = pooled(bm, b, tasks, n_items)
    return {"value": ao - bo, "ci95": interval(ad - bd, GATE["ci"])}


def gate(bm: dict, base: str, expert: Expert, n_items: dict[str, int]) -> dict[str, Any]:
    """Stage 1 for one expert. ``qualifies``: the gain's and the damage's 95 % intervals are above zero and the
    damage is at least ``loss_min``."""
    ft = expert.model_id
    gain = {"tasks": list(expert.gain_tasks), **_delta(bm, ft, base, expert.gain_tasks, n_items)}
    gain["clear"] = gain["ci95"][0] > 0
    loss = {"task": GUARD, **_delta(bm, base, ft, [GUARD], n_items)}
    loss["clear"] = loss["ci95"][0] > 0
    loss["at_least_min"] = loss["value"] >= GATE["loss_min"]
    reasons = []
    if not gain["clear"]:
        reasons.append("gain_not_clear")
    if not loss["clear"]:
        reasons.append("damage_not_clear")
    elif not loss["at_least_min"]:
        reasons.append("damage_below_min")
    return {
        "expert": expert.key,
        "model": ft,
        "gain": gain,
        "loss": loss,
        "gain_per_task": {t: _delta(bm, ft, base, [t], n_items) for t in expert.gain_tasks},
        "qualifies": not reasons,
        "reasons": reasons,
    }


def select(gates: list[dict[str, Any]]) -> str | None:
    """Key of the first qualifying expert (the gates are in the material's order of preference)."""
    return next((g["expert"] for g in gates if g["qualifies"]), None)


def merge_table(bm: dict, base: str, expert: Expert, merges: list[str], n_items: dict[str, int]) -> dict:
    """Stage 2, descriptive. Per merge: its distance to the base and to the expert on the gain tasks (pooled) and
    on the guard, and the shares kept = (M − base)/(FT − base) on the gain, recovered = (M − FT)/(base − FT) on
    the guard. A bootstrap draw in which the expert shows no gain or no damage has no share (counted)."""
    ft, gt = expert.model_id, expert.gain_tasks
    g_b, g_f = pooled(bm, base, gt, n_items), pooled(bm, ft, gt, n_items)
    l_b, l_f = pooled(bm, base, [GUARD], n_items), pooled(bm, ft, [GUARD], n_items)
    ok = (g_f[1] - g_b[1] > 0) & (l_b[1] - l_f[1] > 0)
    g_den, l_den = np.where(ok, g_f[1] - g_b[1], 1.0), np.where(ok, l_b[1] - l_f[1], 1.0)
    out: dict[str, Any] = {}
    for m in merges:
        g_m, l_m = pooled(bm, m, gt, n_items), pooled(bm, m, [GUARD], n_items)
        kept = np.where(ok, (g_m[1] - g_b[1]) / g_den, np.nan)
        rec = np.where(ok, (l_m[1] - l_f[1]) / l_den, np.nan)
        out[m] = {
            "gain_minus_base": _delta(bm, m, base, gt, n_items),
            "gain_minus_expert": _delta(bm, m, ft, gt, n_items),
            "guard_minus_base": _delta(bm, m, base, [GUARD], n_items),
            "guard_minus_expert": _delta(bm, m, ft, [GUARD], n_items),
            "gain_kept": ml._share(g_m[0] - g_b[0], g_f[0] - g_b[0]),
            "loss_recovered": ml._share(l_m[0] - l_f[0], l_b[0] - l_f[0]),
            "gain_kept_ci95": _nan_interval(kept, 0.95),
            "loss_recovered_ci95": _nan_interval(rec, 0.95),
            "draws_without_gap": int((~ok).sum()),
        }
    return out


def lenient_array(raw_rows: list[dict], items: list[dict], n_samples: int) -> np.ndarray:
    """GSM8K lenient grade (the box if present, else the last number): per-item mean over the samples."""
    from weightwright.domains import math as mathd
    from weightwright.repair.candidate import lenient_pred

    gold = {it["id"]: it["answer"] for it in items}
    per: dict[str, list[float]] = {}
    for r in raw_rows:
        per.setdefault(r["id"], []).append(float(mathd.is_correct(lenient_pred(r["text"]), gold[r["id"]])))
    if {len(v) for v in per.values()} != {n_samples} or set(per) != set(gold):
        raise WwError("lenient grading: wrong number of samples or items")
    return np.array([np.mean(per[it["id"]]) for it in items], dtype=float)


def diagnostics(graded: dict[str, list[dict]], raw: dict[str, list[dict]]) -> dict[str, dict[str, float]]:
    """Not part of any decision. Per task: share of answers cut at max_tokens, share where the loop detector
    (shadow mode) fired, mean answer length; coding tasks: share of answers without a code fence and accuracy on
    the base tests only; GSM8K: share without a boxed answer."""
    out: dict[str, dict[str, float]] = {}
    for t, rows in graded.items():
        d = {
            "cut_share": float(np.mean([bool(r["cut"]) for r in rows])),
            "loop_share": float(np.mean([r.get("loop_fired_at_tokens") is not None for r in rows])),
            "mean_tokens": float(np.mean([r["n_tokens"] for r in rows])),
        }
        if t in CODING:
            d["no_code_fence_share"] = float(np.mean(["```" not in r["text"] for r in raw[t]]))
            d["base_tests_accuracy"] = float(np.mean([bool(r["base_pass"]) for r in rows]))
        if t == "gsm8k":
            d["no_answer_share"] = float(np.mean([r.get("pred") is None for r in rows]))
        out[t] = d
    return out


# ---- prereg check -----------------------------------------------------------------------------------------------
def check_prereg(mat: Material, cfg: dict[str, Any]) -> None:
    if set(cfg.get("outcomes") or {}) != set(OUTCOMES):
        raise RuntimeError(
            f"prereg {mat.prereg}: outcomes {sorted(cfg.get('outcomes') or {})} differ from {OUTCOMES}"
        )
    want = {
        "version": mat.version,
        "material": mat.name,
        "base": mat.base,
        "experts": [
            {"key": e.key, "model": e.model_id, "gain_tasks": list(e.gain_tasks)} for e in mat.experts
        ],
        "guard": GUARD,
        "mode": mat.mode,
        "item_seed": ITEM_SEED,
        "half_a": {t: HALF_A[t] for t in mat.tasks if t in HALF_A},
        "seed_indices": SEED_INDICES,
        "gate": GATE,
        "merges": [{"key": k, "method": m, "params": p} for k, m, p in MERGES],
        "bootstrap": BOOT,
    }
    for k, v in want.items():
        got = cfg.get(k)
        if isinstance(v, dict) and isinstance(got, dict) and k == "gate":
            got = {kk: got.get(kk) for kk in v}  # the prereg adds prose keys
        if got != v:
            raise RuntimeError(f"prereg {mat.prereg}: {k} = {got!r} differs from the code ({v!r})")


# ---- run --------------------------------------------------------------------------------------------------------
def check_prompts(mat: Material, paths: dict[str, str], items: dict[str, list[dict]]) -> dict[str, str]:
    """Every model must build byte-identical prompts for every task of the material; returns their sha256."""
    mode = suite.get_mode(mat.mode)
    digests: dict[str, str] = {}
    for key, path in paths.items():
        tok = ml._tokenizer(path)
        prompts = [suite.chat_prompt(tok, suite.get_task(t), it, mode) for t in mat.tasks for it in items[t]]
        digests[key] = hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode("utf-8")).hexdigest()
    if len(set(digests.values())) != 1:
        raise WwError(f"models build different prompts: {digests}", fix="compare their chat templates")
    return digests


def check_token_ids(mat: Material, paths: dict[str, str], items: dict[str, list[dict]]) -> str:
    """Every model's tokenizer must encode every prompt to the same ids (the Gemma experts ship a tokenizer.json
    that is serialized differently from the base's). Returns the sha256 of the ids."""
    mode = suite.get_mode(mat.mode)
    digests: dict[str, str] = {}
    for key, path in paths.items():
        tok = ml._tokenizer(path)
        ids = [
            tok(suite.chat_prompt(tok, suite.get_task(t), it, mode)).input_ids
            for t in mat.tasks
            for it in items[t]
        ]
        digests[key] = hashlib.sha256(json.dumps(ids).encode("utf-8")).hexdigest()
    if len(set(digests.values())) != 1:
        raise WwError(f"models tokenize the prompts differently: {digests}", fix="compare their tokenizers")
    return next(iter(digests.values()))


def prepare_models(settings: Settings, mat: Material) -> dict[str, dict[str, Any]]:
    """Manifest sections of the base and the experts; every file is re-hashed against its fetch record."""
    from weightwright.models.fetch import load_model_record

    out = {}
    for mid in (mat.base, *(e.model_id for e in mat.experts)):
        load_model_record(settings, mid, verify=True)
        out[mid] = model_section(settings, mid)
    return out


def evaluate_model(
    run: RunDir,
    settings: Settings,
    sampler: Any,
    mat: Material,
    key: str,
    path: str,
    items: dict[str, list[dict]],
    tasks: list[str],
) -> dict[str, list[dict]]:
    """Generate and grade one model's answers for ``tasks``. An evaluation that already finished in this run is
    read back; one that stopped half-way continues (the generation worker skips the answers it already wrote)."""
    from weightwright.sysinfo import memory_snapshot

    tok = ml._tokenizer(path)
    mode = suite.get_mode(mat.mode)
    out = {}
    for t in tasks:
        name = f"{key}__{t}"
        rel = f"outputs/{name}_graded.jsonl"
        if name in mf._finished(run):
            out[t] = mf.read_graded(run, name)
            run.log("evaluation_reused", name=name, rows=len(out[t]))
            continue
        if (
            run.path / rel
        ).exists():  # stopped inside grading: the raw answers are complete, grade them again
            run.log("partial_grading_removed", path=rel, sha256=sha256_file(run.path / rel))
            (run.path / rel).unlink()
        job_file = run.path / f"prompts/{name}.job.json"
        resumed = job_file.exists()
        if resumed:  # the job file must stay byte-identical, so keep the memory share it was written with
            job = json.loads(job_file.read_text(encoding="utf-8"))
            eng, used = {"gpu_memory_utilization": job["engine"]["gpu_memory_utilization"]}, None
        else:
            eng = ml._engine()
            used = eng.pop("_gpu_used_by_others_mib")
        sampler.mark(name)
        run.log("evaluation_started", name=name, resumed=resumed, gpu_used_by_others_mib=used, **eng)
        t0 = time.monotonic()
        suite.evaluate_task(
            run, name, suite.get_task(t), mode, tok, path, items[t], SEED_INDICES, settings, eng
        )
        run.log(
            "evaluation_finished",
            name=name,
            resumed=resumed,
            wall_s=round(time.monotonic() - t0, 1),
            telemetry=sampler.summary(name),
            resources=memory_snapshot(),
        )
        out[t] = mf.read_graded(run, name)
    return out


def make_merge(
    settings: Settings, run: RunDir, mat: Material, expert: Expert, key: str, params: dict
) -> dict:
    """Build one WiSE-FT merge of ``expert`` for this run, or take the folder a stopped attempt already finished
    (its files are re-hashed against its record)."""
    from weightwright.merge.methods import WiseFT
    from weightwright.merge.writer import RECORD, merge_checkpoints
    from weightwright.models.fetch import load_model_record

    out = settings.sub("merges") / run.run_id / f"{expert.model_id}--{key}"
    if (out / RECORD).is_file():
        rec = json.loads((out / RECORD).read_text(encoding="utf-8"))
        for name, meta in rec["files"].items():
            if sha256_file(out / name) != meta["sha256"]:
                raise WwError(f"merge {out}: {name} differs from its record")
        run.log("merge_reused", key=key, path=str(out), record_sha256=sha256_file(out / RECORD))
    else:
        run.log(
            "merge_started", key=key, method="wise-ft", params=params, expert=expert.model_id, path=str(out)
        )
        rec = merge_checkpoints(
            Path(load_model_record(settings, mat.base)["path"]),
            Path(load_model_record(settings, expert.model_id)["path"]),
            out,
            WiseFT(alpha=params["alpha"]),
            allow_extra_vocab_rows=mat.allow_extra_vocab_rows,
        )
        run.log("merge_finished", key=key, seconds=rec["seconds"], record_sha256=sha256_file(out / RECORD))
    if not (run.path / f"merges/{key}.json").exists():
        run.write_json(f"merges/{key}.json", rec)
    return {
        "id": f"merge:{key}",
        "path": str(out),
        "method": "wise-ft",
        "params": params,
        "expert": expert.model_id,
        "record_sha256": sha256_file(out / RECORD),
    }


def find_open_run(settings: Settings, mat: Material, prereg_sha256: str) -> RunDir | None:
    """The unfinished run of this material to continue, if any. Refuses when the experiment has finished."""
    open_runs = []
    for p in sorted(Path(settings.runs_dir).glob(f"*-{mat.kind}-*")):
        man = p / "manifest.json"
        if not man.is_file() or json.loads(man.read_text(encoding="utf-8")).get("kind") != mat.kind:
            continue
        if (p / CHECKSUMS).exists():
            res = p / "results.json"
            if res.is_file() and json.loads(res.read_text(encoding="utf-8")).get("status") == "failed":
                continue  # a closed failed attempt stays in the record and does not block a new run
            raise WwError(
                f"{mat.prereg} has already been run: {p.name}",
                fix="a new question needs a new pre-registration",
            )
        open_runs.append(p)
    if not open_runs:
        return None
    if len(open_runs) > 1:
        raise WwError(f"more than one unfinished {mat.kind} run: {[p.name for p in open_runs]}")
    p = open_runs[0]
    got = json.loads((p / "prereg.json").read_text(encoding="utf-8"))["sha256"]
    if got != prereg_sha256:
        raise WwError(f"unfinished run {p.name} was started from another prereg version ({got[:12]})")
    return RunDir(p)


def _split_name(t: str) -> str:
    if t == "gsm8k":
        return "sealed (test), half A"
    return "dev, half A" if t in HALF_A else "dev"


def _sections(mat: Material, models: dict, digests: dict, items: dict, smoke: bool = False) -> dict[str, Any]:
    mode = suite.get_mode(mat.mode)
    return {
        "model": {
            "base": models[mat.base],
            "fine_tunes": [models[e.model_id] for e in mat.experts],
            "files_digest": mf._models_digest(models),
            "prompt_sha256": digests,
        },
        "datasets": [
            {
                "task": t,
                "source": suite.get_task(t).source,
                "split": "dev (smoke subset)" if smoke else _split_name(t),
                "samples_per_item": len(SEED_INDICES),
                "selected_ids": [it["id"] for it in its],
                "selected_ids_sha256": sha256_ids([it["id"] for it in its]),
            }
            for t, its in items.items()
        ],
        "seeds": [{"rule": "seed_of(item_id, i)", "seed_indices": SEED_INDICES, "bootstrap": BOOT}],
        "sampling": {
            mat.mode: mode.sampling,
            "max_tokens": mode.max_tokens,
            "template_kwargs": mode.template_kwargs,
        },
        "budgets": {"engine": suite.SUITE_ENGINE},
        "teachers": NO_TEACHER,
        "authorizations": NO_AUTH,
        "quantization": BF16,
    }


def _scores_and_diag(
    run: RunDir, graded: dict[str, dict[str, list[dict]]], items: dict[str, list[dict]]
) -> tuple[dict, dict]:
    """Per-item score arrays (with the lenient GSM8K metric where GSM8K was answered) and the diagnostics."""
    scores = score_arrays(graded, items, len(SEED_INDICES))
    diag = {}
    for key, by_task in graded.items():
        raw = {t: suite.read_rows(run, f"{key}__{t}") for t in by_task if t in CODING or t == "gsm8k"}
        diag[key] = diagnostics(by_task, raw)
        if "gsm8k" in by_task:
            scores[key][LENIENT] = lenient_array(raw["gsm8k"], items["gsm8k"], len(SEED_INDICES))
    return scores, diag


def analyze(mat: Material, scores: dict, merges: list[str]) -> dict[str, Any]:
    """Accuracy, the gate of every expert, the selection and (when ``merges`` were evaluated) the merge table."""
    n_items = {t: len(v) for by_task in scores.values() for t, v in by_task.items()}
    bm = boot_means(scores, BOOT["draws"], BOOT["seed"])
    gates = [gate(bm, mat.base, e, n_items) for e in mat.experts]
    for g, e in zip(gates, mat.experts, strict=True):
        if "gsm8k" in e.gain_tasks:  # how much of a math gain is the answer format (reported only)
            g["gain_lenient"] = _delta(bm, e.model_id, mat.base, [LENIENT], n_items)
    selected = select(gates)
    res: dict[str, Any] = {
        "accuracy": {m: {t: float(v.mean()) for t, v in by_task.items()} for m, by_task in scores.items()},
        "n_items": n_items,
        "stage1": {"gates": gates, "selected": selected},
        "stage2": None,
        "outcome": "measurable" if selected else "not_measurable",
    }
    if selected and merges:
        expert = next(e for e in mat.experts if e.key == selected)
        res["stage2"] = {"expert": selected, "merges": merge_table(bm, mat.base, expert, merges, n_items)}
    return res


def _run_stages(run, settings, sampler, mat: Material, models: dict, items: dict) -> dict[str, Any]:
    graded = {
        mat.base: evaluate_model(
            run, settings, sampler, mat, mat.base, models[mat.base]["path"], items, mat.tasks
        )
    }
    for e in mat.experts:
        graded[e.model_id] = evaluate_model(
            run, settings, sampler, mat, e.model_id, models[e.model_id]["path"], items, mat.tasks_of(e)
        )
    scores, diag = _scores_and_diag(run, graded, items)
    res = analyze(mat, scores, [])
    if not any(e["event"] == "gate_decided" for e in run.events.entries()):
        run.log("gate_decided", selected=res["stage1"]["selected"], outcome=res["outcome"])
    if res["stage1"]["selected"]:
        expert = next(e for e in mat.experts if e.key == res["stage1"]["selected"])
        merge_models = {k: make_merge(settings, run, mat, expert, k, p) for k, _, p in MERGES}
        if "merges" not in run.manifest["model"]:
            run.update_manifest(model={**run.manifest["model"], "merges": list(merge_models.values())})
        for k, mm in merge_models.items():
            graded[k] = evaluate_model(
                run, settings, sampler, mat, k, mm["path"], items, mat.tasks_of(expert)
            )
        scores, diag = _scores_and_diag(run, graded, items)
        res = analyze(mat, scores, list(merge_models))
    res["diagnostics"] = diag
    return res


def run_block1(settings: Settings, material: str) -> tuple[RunDir, dict]:
    from weightwright.campaign.state import gpu_lock
    from weightwright.protocol.prereg import lock_prereg
    from weightwright.provenance.environment import tool_info
    from weightwright.sysinfo import GpuSampler

    mat = get_material(material)
    prereg = lock_prereg(mat.prereg)
    check_prereg(mat, prereg["content"])
    ids = selected_ids(mat)
    for t, want in prereg["content"]["item_ids_sha256"].items():
        if sha256_ids(ids[t]) != want:
            raise RuntimeError(
                f"prereg {mat.prereg}: {t} item ids hash {sha256_ids(ids[t])} differs from {want}"
            )
    items = load_items(settings, ids)
    settings.ensure()
    with gpu_lock(settings, mat.kind):
        run = find_open_run(settings, mat, prereg["sha256"])
        models = prepare_models(settings, mat)
        paths = {k: m["path"] for k, m in models.items()}
        digests = check_prompts(mat, paths, items)
        token_ids = check_token_ids(mat, paths, items)
        if run is None:
            run = phase_a_run(settings, mat.kind, prereg, **_sections(mat, models, digests, items))
        else:
            m = run.manifest["model"]
            if m["files_digest"] != mf._models_digest(models) or m["prompt_sha256"] != digests:
                raise WwError(f"run {run.run_id}: the models or prompts differ from the ones it started with")
            run.log("run_resumed", tool=tool_info(), finished=sorted(mf._finished(run)))
        run.log("prompt_token_ids_identical", models=sorted(paths), sha256=token_ids)
        if "gsm8k" in items and not any(e["event"] == "sealed_split_opened" for e in run.events.entries()):
            opened = suite_splits.load("gsm8k").unseal("sealed", run.events, GSM8K_REASON)
            if not {it["id"] for it in items["gsm8k"]} <= set(opened):
                raise WwError("GSM8K half A is not part of the test split")
        with mf._keep_open(run):
            with GpuSampler(run.path / "telemetry" / "gpu.jsonl") as sampler:
                results = _run_stages(run, settings, sampler, mat, models, items)
            results = {
                "experiment": f"M6 gate 2, block 1: {mat.name} (Phase A)",
                "material": mat.name,
                **results,
            }
            results["outcome_meaning"] = prereg["content"]["outcomes"][results["outcome"]]
            results["evaluation_seconds"] = ml._evaluation_seconds(run)
            results["attempts"] = 1 + sum(e["event"] == "run_resumed" for e in run.events.entries())
            results["telemetry"] = {"all": mf._telemetry(run)}
            run.record_file("telemetry/gpu.jsonl")
            write_report(
                run,
                f"M6 gate 2, block 1 ({mat.name}): is there a gain and a damage to repair?",
                results,
                report_lines(mat, results),
            )
            run.finalize()
    return run, results


# ---- report -----------------------------------------------------------------------------------------------------
def _pts(d: dict) -> str:
    lo, hi = d["ci95"]
    return f"{100 * d['value']:+.1f} ({100 * lo:+.1f} … {100 * hi:+.1f})"


def report_lines(mat: Material, r: dict) -> list[str]:
    lines = []
    if r.get("outcome"):
        lines += [
            f"**Outcome: {r['outcome']}** (rule fixed in the prereg before this run; points, paired 95 % bootstrap "
            "intervals over items)",
            "",
        ]
    s1 = r.get("stage1")
    if s1:
        lines += ["## Stage 1: gate", ""]
        for g in s1["gates"]:
            gain, loss = g["gain"], g["loss"]
            lines.append(
                f"- **{g['expert']}** (`{g['model']}`): gain on {' + '.join(gain['tasks'])} {_pts(gain)}, clear: "
                f"{gain['clear']}; damage on {loss['task']} {_pts(loss)}, clear: {loss['clear']}, at least "
                f"{100 * GATE['loss_min']:.0f} points: {loss['at_least_min']}; **qualifies: {g['qualifies']}**"
                + (f" ({', '.join(g['reasons'])})" if g["reasons"] else "")
            )
            if len(g["gain_per_task"]) > 1:
                per = "; ".join(f"{t} {_pts(d)}" for t, d in g["gain_per_task"].items())
                lines.append(f"  - gain per task (reported): {per}")
            if g.get("gain_lenient"):
                lines.append(f"  - GSM8K gain with the lenient grader (reported): {_pts(g['gain_lenient'])}")
        lines += [f"- selected expert: {s1['selected'] or 'none'}", ""]
    acc = r["accuracy"]
    cols = [t for t in [*TASK_ORDER, LENIENT] if any(t in a for a in acc.values())]
    lines += [f"## Accuracy (mean over items of the per-item mean of {len(SEED_INDICES)} samples)", ""]
    lines += ["| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for m, a in acc.items():
        lines.append(f"| {m} | " + " | ".join(f"{a[t]:.3f}" if t in a else "-" for t in cols) + " |")
    if r.get("n_items"):
        lines += ["", "Items: " + ", ".join(f"{t} {n}" for t, n in r["n_items"].items() if t != LENIENT)]
    s2 = r.get("stage2")
    if s2:
        lines += ["", f"## Stage 2: merges of the {s2['expert']} expert (reported, no decision)", ""]
        lines += [
            "| merge | gain − base | gain − expert | guard − base | guard − expert | gain kept | loss recovered |",
            "|---|---|---|---|---|---|---|",
        ]
        for m, x in s2["merges"].items():
            lines.append(
                f"| {m} | {_pts(x['gain_minus_base'])} | {_pts(x['gain_minus_expert'])} "
                f"| {_pts(x['guard_minus_base'])} | {_pts(x['guard_minus_expert'])} "
                f"| {mf._f(x['gain_kept'])} {mf.iv(x['gain_kept_ci95'])} "
                f"| {mf._f(x['loss_recovered'])} {mf.iv(x['loss_recovered_ci95'])} |"
            )
    diag = r.get("diagnostics") or {}
    if diag:
        lines += ["", "## Diagnostics (not used in decisions)", ""]
        lines += [
            "| model | task | cut share | loop share | mean tokens | no code fence | base tests | no boxed answer |",
            "|---|---|---|---|---|---|---|---|",
        ]

        def cell(d: dict, k: str) -> str:
            return f"{d[k]:.3f}" if k in d else "-"

        for m, by_task in diag.items():
            for t, d in by_task.items():
                lines.append(
                    f"| {m} | {t} | {d['cut_share']:.3f} | {d['loop_share']:.3f} | {d['mean_tokens']:.0f} "
                    f"| {cell(d, 'no_code_fence_share')} | {cell(d, 'base_tests_accuracy')} "
                    f"| {cell(d, 'no_answer_share')} |"
                )
    secs = r.get("evaluation_seconds") or {}
    if secs:
        lines += ["", "## Evaluation seconds", "", "| evaluation | seconds |", "|---|---|"]
        lines += [f"| {k} | {v:.0f} |" for k, v in secs.items()]
        lines += [f"| total | {sum(secs.values()):.0f} |"]
    if r.get("outcome_meaning"):
        lines += ["", f"Meaning and next step (from the prereg): {r['outcome_meaning']}"]
    if r.get("attempts", 1) > 1:
        lines += [
            "",
            f"The run was continued after a stop: {r['attempts']} attempts (events.log `run_resumed`).",
        ]
    t = r.get("telemetry", {}).get("all", {})
    if t:
        lines += [
            "",
            f"GPU: max {t['temp_c_max']} °C (mean {t['temp_c_mean']}), power max {t['power_w_max']} W "
            f"(mean {t['power_w_mean']}), thermal slowdown share hw {t['hw_thermal_slowdown_share']} / sw "
            f"{t['sw_thermal_slowdown_share']}, {t['samples']} samples",
        ]
    return lines


# ---- development smoke (not evidence) ---------------------------------------------------------------------------
SMOKE_ITEMS = 24


def smoke_ids(mat: Material) -> dict[str, list[str]]:
    """24 of the run's own dev items per task; GSM8K from its dev part (train split), so the test stays closed."""
    out = {}
    for t, ids in selected_ids(mat).items():
        pool = suite_splits.load(t).ids("dev") if t == "gsm8k" else ids
        out[t] = sorted(hash_order(pool, f"{ITEM_SEED}:smoke:{t}")[:SMOKE_ITEMS])
    return out


def run_smoke(settings: Settings, material: str) -> tuple[RunDir, dict]:
    """Dev run before the prereg run: the base and every expert answer 24 dev items per task with the run's mode
    and sixteen samples; one WiSE-FT 0.5 merge of the first expert is built and answers its first gain task.
    Checks that everything loads, builds identical prompts and is graded, and measures time per evaluation."""
    from weightwright.campaign.state import gpu_lock
    from weightwright.sysinfo import GpuSampler

    mat = get_material(material)
    items = load_items(settings, smoke_ids(mat))
    settings.ensure()
    with gpu_lock(settings, f"{mat.kind}-smoke"):
        models = prepare_models(settings, mat)
        paths = {k: m["path"] for k, m in models.items()}
        digests = check_prompts(mat, paths, items)
        token_ids = check_token_ids(mat, paths, items)
        run = RunDir.create(
            settings.runs_dir,
            kind=f"{mat.kind}-smoke",
            phase="dev",
            **_sections(mat, models, digests, items, smoke=True),
        )
        run.log("prompt_token_ids_identical", models=sorted(paths), sha256=token_ids)
        with run.failure_guard():
            with GpuSampler(run.path / "telemetry" / "gpu.jsonl") as sampler:
                t0 = time.monotonic()
                graded = {
                    mat.base: evaluate_model(
                        run, settings, sampler, mat, mat.base, models[mat.base]["path"], items, mat.tasks
                    )
                }
                for e in mat.experts:
                    graded[e.model_id] = evaluate_model(
                        run,
                        settings,
                        sampler,
                        mat,
                        e.model_id,
                        models[e.model_id]["path"],
                        items,
                        mat.tasks_of(e),
                    )
                first = mat.experts[0]
                mm = make_merge(settings, run, mat, first, "wise-ft-0.5", {"alpha": 0.5})
                graded["wise-ft-0.5"] = evaluate_model(
                    run, settings, sampler, mat, "wise-ft-0.5", mm["path"], items, [first.gain_tasks[0]]
                )
                wall = time.monotonic() - t0
                scores, diag = _scores_and_diag(run, graded, items)
                results = {
                    "experiment": f"M6 gate 2 smoke: {mat.name} (dev, not evidence)",
                    "material": mat.name,
                    "accuracy": {
                        m: {t: float(v.mean()) for t, v in by_task.items()} for m, by_task in scores.items()
                    },
                    "n_items": {t: len(v) for t, v in items.items()},
                    "diagnostics": diag,
                    "wall_seconds": round(wall, 1),
                    "evaluation_seconds": ml._evaluation_seconds(run),
                    "generation": _generation_stats(run),
                    "telemetry": {"all": sampler.summary()},
                }
            run.record_file("telemetry/gpu.jsonl")
            lines = report_lines(mat, results)
            lines += ["", "## Generation (for the time estimate)", ""]
            lines += ["| evaluation | answers | tokens | worker summary |", "|---|---|---|---|"]
            for k, g in results["generation"].items():
                lines.append(f"| {k} | {g['answers']} | {g['tokens']} | `{json.dumps(g['summary'])[:300]}` |")
            write_report(run, f"M6 gate 2 smoke ({mat.name}, dev)", results, lines)
            run.finalize()
    return run, results


def _generation_stats(run: RunDir) -> dict[str, Any]:
    out = {}
    for e in run.events.entries():
        if e["event"] != "worker_finished":
            continue
        name = e["data"]["name"]
        rows = suite.read_rows(run, name)
        out[name] = {
            "answers": len(rows),
            "tokens": int(sum(r["n_tokens"] for r in rows)),
            "summary": e["data"]["summary"],
        }
    return out


def run_llama_coding(settings: Settings) -> tuple[RunDir, dict]:
    return run_block1(settings, "llama-coding")


def run_llama_coding_smoke(settings: Settings) -> tuple[RunDir, dict]:
    return run_smoke(settings, "llama-coding")


def run_gemma(settings: Settings) -> tuple[RunDir, dict]:
    return run_block1(settings, "gemma")


def run_gemma_smoke(settings: Settings) -> tuple[RunDir, dict]:
    return run_smoke(settings, "gemma")
