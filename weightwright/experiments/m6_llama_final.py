"""M6 Llama final (Phase A, pre-registered in ``prereg/M6-llama-final.yaml``): the closing of the Llama-3.2-3B math
material after editor round 1.

Six models answer the held-out items once: GSM8K test half B (659 items, never selected by any run) with eight
samples per item and the IFEval sealed half (271 prompts, never opened) with sixteen. The models are the base, the
fine-tune, the pilot's WiSE-FT 0.3 and 0.5 merges, the editor's candidate 1 (``mlp12-23-full``, chosen on the dev
items) and a control recipe the editor fixed before this run (``wise05-blocks12-27``, never evaluated before). The
criteria P1–P3 and the outcome classes come from the editor's closing plan, written before any held-out run, and
are fixed in the prereg.

Statistics as in the pilot: an item's score is the mean over its samples; paired bootstrap over items (the same
resampled items for every model), 10,000 draws, fixed seed, percentile intervals.

A stopped run is not finalized: starting the command again continues it (finished evaluations are reused,
generation resumes inside an evaluation). The final refuses to start a second time once it has finished.
"""

from __future__ import annotations

import contextlib
import json
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from weightwright.bench import splits as suite_splits
from weightwright.bench import tasks as suite
from weightwright.config.settings import Settings
from weightwright.data.splits import hash_order
from weightwright.errors import WwError
from weightwright.experiments import m6_llama as ml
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

PREREG = "M6-llama-final"
VERSION = 1
KIND = "m6-llama-final"
SMOKE_KIND = "m6-llama-final-smoke"
WORKSPACE = "m6-llama-repair-1"
PILOT_RUN = "20261109T143739Z-m6-llama-ffca5d"
BASE, FINE_TUNE = ml.BASE, ml.FINE_TUNE
W03, W05 = "wise-ft-0.3", "wise-ft-0.5"
CANDIDATE = {
    "name": "mlp12-23-full",
    "dev_run": "20261110T073602Z-m6-llama-candidate-99c4a0",
    "merge_record_sha256": "a3534a5380c9e4bbd2fc39e6a15cea62ffd4fcf7bbca6342b81cc9bb02d7f189",
    "weights_sha256": {
        "model-00001-of-00004.safetensors": "0398628d4ea1a46ab013995a3239041f65242bbc3c4e9d095fcdf21d5028eded",
        "model-00002-of-00004.safetensors": "c627cc3bdfb9e403c18a28a468499d0457e7c8e34ef13e39066f33465cdd9796",
        "model-00003-of-00004.safetensors": "b05fb3e716278c409ebe696963421afc161a0a6db2b540f9eeed3f9ffe3b0b64",
        "model-00004-of-00004.safetensors": "b58c15e7fa84dc1496f9c82e9d7e071865e5fd1d5a8c172f08b99a884246a01c",
    },
}
CONTROL_NAME = "wise05-blocks12-27"
CONTROL_SPEC = {
    "default": 0.5,
    "rules": [
        {
            "layers": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            "alpha": 0.0,
            "note": "map1: instruction-following damage, no boxing",
        },
        {
            "match": r"mlp\.",
            "layers": [24, 25, 26, 27],
            "alpha": 0.0,
            "note": "map1: instruction-following cost, less boxing",
        },
    ],
}
CAND = f"cand-{CANDIDATE['name']}"
CONTROL = f"ctrl-{CONTROL_NAME}"
MODEL_ORDER = [CAND, BASE, W05, W03, CONTROL, FINE_TUNE]  # the primary comparison exists first
TASKS = ["gsm8k", "ifeval"]
SAMPLES = {"gsm8k": 8, "ifeval": 16}
LENIENT = "gsm8k-lenient"  # reported next to the strict grader, never used in a criterion
METRICS = ["gsm8k", LENIENT, "ifeval"]
BOOT = {"draws": 10000, "seed": 20261110}
CRITERIA = {"ci": 0.95, "p2_lower_min": -0.03, "p3_wise03_lower_min": -0.02}
OUTCOMES = ["positive", "negative", "mixed"]
UNSEAL_REASON = {
    "gsm8k": (
        "M6-llama-final: GSM8K test half B (659 items, hash order m6-llama-v1:gsm8k after the first 660), the "
        "held-out final test of the Llama math material; half A was the pilot's and the editor round's dev set"
    ),
    "ifeval": (
        "M6-llama-final: the IFEval sealed half (271 prompts), the held-out final test of the Llama math material; "
        "the dev half (270) was the pilot's and the editor round's dev set"
    ),
}


# ---- items ------------------------------------------------------------------------------------------------------
def gsm8k_half_b() -> list[str]:
    """Ids of half B of the GSM8K test split (the items after the pilot's half A in the same hash order). Reads the
    split file's id list only; the run logs the opening with ``SplitSet.unseal``."""
    test = suite_splits.load("gsm8k").parts["sealed"]
    return sorted(hash_order(test, f"{ml.ITEM_SEED}:gsm8k")[ml.GSM8K_TEST_HALF :])


def selected_ids() -> dict[str, list[str]]:
    return {"gsm8k": gsm8k_half_b(), "ifeval": sorted(suite_splits.load("ifeval").parts["sealed"])}


def _items_for(settings: Settings, ids: dict[str, list[str]]) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for t in TASKS:
        by_id = {it["id"]: it for it in suite.load_task_items(settings, suite.get_task(t))}
        out[t] = [by_id[i] for i in ids[t]]
    return out


def final_items(settings: Settings) -> dict[str, list[dict[str, Any]]]:
    return _items_for(settings, selected_ids())


def seed_indices() -> dict[str, list[int]]:
    return {t: list(range(n)) for t, n in SAMPLES.items()}


# ---- models -----------------------------------------------------------------------------------------------------
def _verify_files(path: Path, files: dict[str, dict], what: str) -> None:
    """Every recorded file of a model folder must have its recorded SHA-256."""
    for name, meta in sorted(files.items()):
        f = path / name
        if not f.is_file():
            raise WwError(f"{what}: {f} is missing")
        got = sha256_file(f)
        if got != meta["sha256"]:
            raise WwError(f"{what}: {name} has sha256 {got}, its record says {meta['sha256']}")


def control_dir(settings: Settings) -> Path:
    return settings.sub("merges") / "final" / PREREG / CONTROL_NAME


def _control_method():
    from weightwright.merge.methods import Scales

    return Scales.from_spec(CONTROL_SPEC)


def _merge_section(path: Path, key: str, role: str) -> dict[str, Any]:
    from weightwright.merge.writer import RECORD

    rec = json.loads((path / RECORD).read_text(encoding="utf-8"))
    _verify_files(path, rec["files"], key)
    return {
        "id": key,
        "role": role,
        "path": str(path),
        "method": rec["method"],
        "params": rec["params"],
        "merge_record_sha256": sha256_file(path / RECORD),
        "files": rec["files"],
        "inputs": {"base": rec.get("base"), "fine_tune": rec.get("fine_tune")},
        "built_by": rec.get("tool"),
        "verified": "every recorded file re-hashed before this run",
    }


def prepare_models(settings: Settings, log=None) -> dict[str, dict[str, Any]]:
    """Find, verify and (for the control recipe) build the six models. Every model's files are re-hashed against
    their record; the candidate must be the one of the dev run; the WiSE-FT merges must be the pilot's."""
    from weightwright.merge.writer import RECORD, merge_checkpoints
    from weightwright.models.fetch import load_model_record
    from weightwright.provenance.run import verify_run

    out: dict[str, dict[str, Any]] = {}
    for mid, role in ((BASE, "base"), (FINE_TUNE, "fine-tune")):
        load_model_record(settings, mid, verify=True)
        out[mid] = {
            **model_section(settings, mid),
            "role": role,
            "verified": "every recorded file re-hashed before this run",
        }

    pilot = Path(settings.runs_dir) / PILOT_RUN
    rep = verify_run(pilot)
    if not rep.ok:
        raise WwError(f"pilot run {PILOT_RUN} does not verify: {rep.problems[:3]}")
    pilot_merges = {m["id"]: m for m in json.loads((pilot / "manifest.json").read_text())["model"]["merges"]}
    for key in (W03, W05):
        rec = json.loads((pilot / "merges" / f"{key}.json").read_text(encoding="utf-8"))
        path = Path(rec["path"])
        if not (path / RECORD).is_file():
            raise WwError(
                f"the pilot's merge {key} is not on disk ({path})",
                fix="it must be the pilot's own model; rebuilding it needs a new prereg version",
            )
        sec = _merge_section(path, key, "pilot merge")
        if (
            sec["files"] != rec["files"]
            or sec["merge_record_sha256"] != pilot_merges[f"merge:{key}"]["record_sha256"]
        ):
            raise WwError(f"{path} is not the merge the pilot run recorded")
        sec["source"] = {"run": PILOT_RUN, "record": f"merges/{key}.json"}
        out[key] = sec

    cand_path = settings.sub("merges") / "repair" / WORKSPACE / CANDIDATE["name"]
    if not (cand_path / RECORD).is_file():
        raise WwError(f"candidate {CANDIDATE['name']} is not on disk ({cand_path})")
    sec = _merge_section(cand_path, CAND, "editor candidate")
    weights = {n: f["sha256"] for n, f in sec["files"].items() if n.endswith(".safetensors")}
    if (
        sec["merge_record_sha256"] != CANDIDATE["merge_record_sha256"]
        or weights != CANDIDATE["weights_sha256"]
    ):
        raise WwError(f"{cand_path} is not the candidate of dev run {CANDIDATE['dev_run']}")
    sec["source"] = {"workspace": WORKSPACE, "dev_run": CANDIDATE["dev_run"]}
    out[CAND] = sec

    ctrl = control_dir(settings)
    method = _control_method()
    built = False
    if not (ctrl / RECORD).is_file():
        ctrl.parent.mkdir(parents=True, exist_ok=True)
        if log:
            log("control_build_started", path=str(ctrl), spec=CONTROL_SPEC)
        merge_checkpoints(
            Path(out[BASE]["path"]), Path(out[FINE_TUNE]["path"]), ctrl, method, allow_extra_vocab_rows=True
        )
        built = True
    sec = _merge_section(ctrl, CONTROL, "control recipe")
    want = json.loads(json.dumps(method.params()))
    if sec["method"] != "scales" or sec["params"] != want:
        raise WwError(f"{ctrl} was not built from the pre-registered control spec")
    for side, mid in (("base", BASE), ("fine_tune", FINE_TUNE)):
        if Path(sec["inputs"][side]["path"]) != Path(out[mid]["path"]):
            raise WwError(f"{ctrl}: {side} is {sec['inputs'][side]['path']}, expected {out[mid]['path']}")
    rec = json.loads((ctrl / RECORD).read_text(encoding="utf-8"))
    sec["coverage"] = rec.get("coverage")
    sec["counts"] = rec.get("counts")
    sec["built_in_this_call"] = built
    out[CONTROL] = sec
    return {k: out[k] for k in MODEL_ORDER}


def _models_digest(models: dict[str, dict]) -> dict[str, str]:
    """One hash per model over its recorded file hashes (what a resumed run compares)."""
    return {
        k: sha256_ids([f"{n}:{f['sha256']}" for n, f in sorted(m["files"].items())])
        for k, m in models.items()
    }


# ---- statistics -------------------------------------------------------------------------------------------------
def score_arrays(graded: dict[str, dict[str, list[dict]]], items: dict[str, list[dict]]) -> dict:
    """{model: {task: per-item mean correctness over the samples}} in the item order of ``items``."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for m, by_task in graded.items():
        out[m] = {}
        for t, rows in by_task.items():
            per: dict[str, list[float]] = {}
            for r in rows:
                per.setdefault(r["id"], []).append(float(r["correct"]))
            n = {len(v) for v in per.values()}
            if n != {SAMPLES[t]} or set(per) != {it["id"] for it in items[t]}:
                raise WwError(
                    f"{m} {t}: samples per item {sorted(n)} (expected {SAMPLES[t]}), items {len(per)} of "
                    f"{len(items[t])}"
                )
            out[m][t] = np.array([np.mean(per[it["id"]]) for it in items[t]], dtype=float)
    return out


def _d(bm: dict, a: str, b: str, metric: str) -> dict[str, Any]:
    obs, draws = ml._diff(bm, a, b, metric)
    return {"a": a, "b": b, "metric": metric, "value": obs, "ci95": interval(draws, CRITERIA["ci"])}


def criteria(bm: dict) -> dict[str, Any]:
    """P1–P3 and the outcome class, exactly as fixed in the prereg."""
    p1 = _d(bm, CAND, W05, "ifeval")
    p1["holds"] = bool(p1["value"] > 0 and p1["ci95"][0] > 0)
    p2 = _d(bm, CAND, BASE, "ifeval")
    p2["holds"] = bool(p2["ci95"][0] >= CRITERIA["p2_lower_min"])
    p3a = _d(bm, CAND, BASE, "gsm8k")
    p3a["holds"] = bool(p3a["value"] > 0 and p3a["ci95"][0] > 0)
    p3b = _d(bm, CAND, W03, "gsm8k")
    p3b["holds"] = bool(p3b["ci95"][0] >= CRITERIA["p3_wise03_lower_min"])
    p3 = bool(p3a["holds"] and p3b["holds"])
    if p1["holds"] and p2["holds"] and p3:
        outcome = "positive"
    elif not p1["holds"] or not p3a["holds"]:
        outcome = "negative"
    else:
        outcome = "mixed"
    return {
        "P1": p1,
        "P2": p2,
        "P3": {"holds": p3, "vs_base": p3a, "vs_wise_ft_0.3": p3b},
        "outcome": outcome,
    }


def shares(bm: dict, m: str) -> dict[str, Any]:
    """Share of the fine-tune's GSM8K gain kept and of its IFEval loss recovered by ``m`` (straight line between
    base and fine-tune: the two add up to 1). Draws without a gap have no share and are counted."""
    g_b, g_f = bm[BASE]["gsm8k"], bm[FINE_TUNE]["gsm8k"]
    l_b, l_f = bm[BASE]["ifeval"], bm[FINE_TUNE]["ifeval"]
    ok = (g_f - g_b > 0) & (l_b - l_f > 0)
    kept = np.where(ok, (bm[m]["gsm8k"] - g_b) / np.where(ok, g_f - g_b, 1.0), np.nan)
    rec = np.where(ok, (bm[m]["ifeval"] - l_f) / np.where(ok, l_b - l_f, 1.0), np.nan)

    def obs(model: str, metric: str) -> float:
        return float(bm[model][metric + ":obs"])

    o_kept = ml._share(obs(m, "gsm8k") - obs(BASE, "gsm8k"), obs(FINE_TUNE, "gsm8k") - obs(BASE, "gsm8k"))
    o_rec = ml._share(
        obs(m, "ifeval") - obs(FINE_TUNE, "ifeval"), obs(BASE, "ifeval") - obs(FINE_TUNE, "ifeval")
    )
    return {
        "gain_kept": o_kept,
        "loss_recovered": o_rec,
        "sum": None if o_kept is None or o_rec is None else o_kept + o_rec,
        "gain_kept_ci95": _nan_interval(kept, 0.95),
        "loss_recovered_ci95": _nan_interval(rec, 0.95),
        "sum_ci95": _nan_interval(kept + rec, 0.95),
        "draws_without_gap": int((~ok).sum()),
    }


def model_metrics(graded: dict[str, list[dict]]) -> dict[str, Any]:
    """Diagnostics of one model, sample level: cut and loop shares and mean answer length per task; for GSM8K the
    share of answers with a ``\\boxed{}`` and the accuracy among those."""
    out: dict[str, Any] = {}
    for t, rows in graded.items():
        d: dict[str, Any] = {
            "answers": len(rows),
            "cut_share": float(np.mean([bool(r["cut"]) for r in rows])),
            "loop_share": float(np.mean([r.get("loop_fired_at_tokens") is not None for r in rows])),
            "mean_tokens": float(np.mean([r["n_tokens"] for r in rows])),
        }
        if t == "gsm8k":
            boxed = [r for r in rows if r.get("pred") is not None]
            d["boxed_share"] = len(boxed) / len(rows)
            d["accuracy_when_boxed"] = float(np.mean([bool(r["correct"]) for r in boxed])) if boxed else None
        out[t] = d
    return out


def instruction_table(graded: dict[str, dict[str, list[dict]]]) -> dict[str, Any]:
    """IFEval by instruction type, instruction level, strict: for each type the share of followed instructions
    over all answers whose prompt carries it, per model; ``n`` counts instruction instances per sample."""
    acc: dict[str, dict[str, list[int]]] = {}
    for m, by_task in graded.items():
        for r in by_task["ifeval"]:
            for inst, ok in zip(r["instruction_ids"], r["inst_strict"], strict=True):
                acc.setdefault(inst, {}).setdefault(m, []).append(int(bool(ok)))
    models = list(graded)
    return {
        inst: {
            "n": len(per[models[0]]) // SAMPLES["ifeval"],
            **{m: float(np.mean(per[m])) for m in models},
        }
        for inst, per in sorted(acc.items())
    }


def analyze(
    graded: dict[str, dict[str, list[dict]]],
    raw_gsm8k: dict[str, list[dict]],
    items: dict[str, list[dict]],
) -> dict[str, Any]:
    """Everything the report holds, from the graded rows of the six models and their raw GSM8K answers."""
    from weightwright.repair.candidate import lenient_scores

    if list(graded) != MODEL_ORDER:
        raise WwError(f"models {list(graded)}, expected {MODEL_ORDER}")
    if SAMPLES["gsm8k"] != len(ml.SEED_INDICES):
        raise WwError("the lenient grader expects the pilot's sample count on GSM8K")
    scores = score_arrays(graded, items)
    for m in MODEL_ORDER:
        scores[m][LENIENT] = lenient_scores(raw_gsm8k[m], items["gsm8k"])
    bm = ml.boot_means(scores, BOOT["draws"], BOOT["seed"])
    acc = {m: {k: float(scores[m][k].mean()) for k in METRICS} for m in MODEL_ORDER}
    crit = criteria(bm)
    aim = {
        "gsm8k": acc[CAND]["gsm8k"],
        "gsm8k_reference_wise_ft_0.5": acc[W05]["gsm8k"],
        "ifeval": acc[CAND]["ifeval"],
        "ifeval_reference_base": acc[BASE]["ifeval"],
    }
    aim["both_reached"] = bool(
        aim["gsm8k"] >= aim["gsm8k_reference_wise_ft_0.5"] and aim["ifeval"] >= aim["ifeval_reference_base"]
    )
    return {
        "outcome": crit["outcome"],
        "criteria": crit,
        "owner_aim": aim,
        "accuracy": acc,
        "n_items": {t: len(items[t]) for t in TASKS},
        "samples": dict(SAMPLES),
        "candidate_minus": {
            ref: {k: _d(bm, CAND, ref, k) for k in METRICS} for ref in MODEL_ORDER if ref != CAND
        },
        "shares": {m: shares(bm, m) for m in (CAND, W03, W05)},
        "diagnostics": {m: model_metrics(graded[m]) for m in MODEL_ORDER},
        "ifeval_by_instruction": instruction_table(graded),
    }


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
        "pilot_run": PILOT_RUN,
        "merges": [W03, W05],
        "candidate": CANDIDATE,
        "control": {"name": CONTROL_NAME, "spec": CONTROL_SPEC},
        "model_order": MODEL_ORDER,
        "tasks": TASKS,
        "samples": SAMPLES,
        "mode": ml.MODE,
        "item_seed": ml.ITEM_SEED,
        "bootstrap": BOOT,
        "criteria": CRITERIA,
    }
    for k, v in want.items():
        got = cfg.get(k)
        if isinstance(v, dict) and isinstance(got, dict) and k in ("criteria", "candidate", "control"):
            got = {kk: got.get(kk) for kk in v}  # the prereg adds prose keys
        if got != v:
            raise RuntimeError(f"prereg {PREREG}: {k} = {got!r} differs from the code ({v!r})")


# ---- run --------------------------------------------------------------------------------------------------------
def _finished(run: RunDir) -> set[str]:
    return {e["data"]["name"] for e in run.events.entries() if e["event"] == "grading_finished"}


def read_graded(run: RunDir, name: str) -> list[dict]:
    with open(run.path / f"outputs/{name}_graded.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_model(
    run: RunDir,
    settings: Settings,
    sampler: Any,
    key: str,
    path: str,
    items: dict,
    seeds: dict[str, list[int]],
) -> dict[str, list[dict]]:
    """Generate and grade one model's answers for both tasks. An evaluation that already finished in this run is
    read back; one that stopped half-way continues (the generation worker skips the answers it already wrote)."""
    from weightwright.sysinfo import memory_snapshot

    tok = ml._tokenizer(path)
    mode = suite.get_mode(ml.MODE)
    out = {}
    for t in TASKS:
        name = f"{key}__{t}"
        rel = f"outputs/{name}_graded.jsonl"
        if name in _finished(run):
            out[t] = read_graded(run, name)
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
        suite.evaluate_task(run, name, suite.get_task(t), mode, tok, path, items[t], seeds[t], settings, eng)
        run.log(
            "evaluation_finished",
            name=name,
            resumed=resumed,
            wall_s=round(time.monotonic() - t0, 1),
            telemetry=sampler.summary(name),
            resources=memory_snapshot(),
        )
        out[t] = read_graded(run, name)
    return out


@contextlib.contextmanager
def _keep_open(run: RunDir):
    """On an exception: log it and leave the run open, so the same command continues it. (A Phase A run that can
    not be continued is closed as failed by hand; it is never deleted.)"""
    try:
        yield
    except BaseException as exc:
        if not run.finalized:
            run.log(
                "run_interrupted",
                error=f"{type(exc).__name__}: {exc}"[:2000],
                traceback=traceback.format_exc()[-4000:],
            )
        raise


def find_open_run(settings: Settings, prereg_sha256: str) -> RunDir | None:
    """The unfinished final run to continue, if any. Refuses when the final has already finished."""
    open_runs = []
    for p in sorted(Path(settings.runs_dir).glob(f"*-{KIND}-*")):
        mf = p / "manifest.json"
        if not mf.is_file() or json.loads(mf.read_text(encoding="utf-8")).get("kind") != KIND:
            continue
        if (p / CHECKSUMS).exists():
            res = p / "results.json"
            if res.is_file() and json.loads(res.read_text(encoding="utf-8")).get("status") == "failed":
                continue  # a closed failed attempt stays in the record and does not block a new run
            raise WwError(
                f"the final has already been run: {p.name}",
                fix="the held-out items are used once; a new question needs a new pre-registration",
            )
        open_runs.append(p)
    if not open_runs:
        return None
    if len(open_runs) > 1:
        raise WwError(f"more than one unfinished final run: {[p.name for p in open_runs]}")
    p = open_runs[0]
    got = json.loads((p / "prereg.json").read_text(encoding="utf-8"))["sha256"]
    if got != prereg_sha256:
        raise WwError(f"unfinished final run {p.name} was started from another prereg version ({got[:12]})")
    return RunDir(p)


def _datasets(items: dict[str, list[dict]], split: dict[str, str]) -> list[dict]:
    return [
        {
            "task": t,
            "source": suite.get_task(t).source,
            "split": split[t],
            "samples_per_item": SAMPLES[t],
            "selected_ids": [it["id"] for it in its],
            "selected_ids_sha256": sha256_ids([it["id"] for it in its]),
        }
        for t, its in items.items()
    ]


def _sections(models: dict, digests: dict, items: dict, split: dict[str, str]) -> dict[str, Any]:
    mode = suite.get_mode(ml.MODE)
    return {
        "model": {
            "base": models[BASE],
            "fine_tunes": [models[FINE_TUNE]],
            "merges": [models[W03], models[W05]],
            "candidate": models[CAND],
            "control": models[CONTROL],
            "evaluation_order": MODEL_ORDER,
            "files_digest": _models_digest(models),
            "prompt_sha256": digests,
        },
        "datasets": _datasets(items, split),
        "seeds": [{"rule": "seed_of(item_id, i)", "seed_indices": seed_indices(), "bootstrap": BOOT}],
        "sampling": {
            ml.MODE: mode.sampling,
            "max_tokens": mode.max_tokens,
            "template_kwargs": mode.template_kwargs,
        },
        "budgets": {
            "engine": suite.SUITE_ENGINE,
            "answers_per_model": sum(len(items[t]) * SAMPLES[t] for t in TASKS),
        },
        "teachers": NO_TEACHER,
        "authorizations": NO_AUTH,
        "quantization": BF16,
    }


def _telemetry(run: RunDir) -> dict[str, Any]:
    from weightwright.sysinfo import summarize_telemetry

    f = run.path / "telemetry" / "gpu.jsonl"
    if not f.is_file():
        return {}
    with open(f, encoding="utf-8") as fh:
        return summarize_telemetry([json.loads(line) for line in fh if line.strip()])


def _log_openings(run: RunDir, items: dict[str, list[dict]]) -> None:
    """Log the opening of the two held-out sets once per run (a continued run does not log them again)."""
    logged = {e["data"]["sha256"] for e in run.events.entries() if e["event"] == "sealed_split_opened"}
    for t in TASKS:
        split = suite_splits.load(t)
        if sha256_ids(split.parts["sealed"]) in logged:
            continue
        opened = split.unseal("sealed", run.events, UNSEAL_REASON[t])
        if not {it["id"] for it in items[t]} <= set(opened):
            raise WwError(f"{t}: the selected items are not part of the sealed split")


def run_final(settings: Settings) -> tuple[RunDir, dict]:
    from weightwright.campaign.state import gpu_lock
    from weightwright.protocol.prereg import lock_prereg
    from weightwright.provenance.environment import tool_info
    from weightwright.sysinfo import GpuSampler

    prereg = lock_prereg(PREREG)
    check_prereg(prereg["content"])
    items = final_items(settings)
    for t, want in prereg["content"]["item_ids_sha256"].items():
        got = sha256_ids([it["id"] for it in items[t]])
        if got != want:
            raise RuntimeError(f"prereg {PREREG}: {t} item ids hash {got} differs from {want}")
    settings.ensure()
    with gpu_lock(settings, KIND):
        run = find_open_run(settings, prereg["sha256"])
        models = prepare_models(settings)
        digests = ml.check_prompts({k: m["path"] for k, m in models.items()}, items)
        if run is None:
            split = {"gsm8k": "sealed (test), half B", "ifeval": "sealed"}
            run = phase_a_run(settings, KIND, prereg, **_sections(models, digests, items, split))
        else:
            m = run.manifest["model"]
            if m["files_digest"] != _models_digest(models) or m["prompt_sha256"] != digests:
                raise WwError(f"run {run.run_id}: the models or prompts differ from the ones it started with")
            run.log("run_resumed", tool=tool_info(), finished=sorted(_finished(run)))
        _log_openings(run, items)
        with _keep_open(run):
            with GpuSampler(run.path / "telemetry" / "gpu.jsonl") as sampler:
                graded = {
                    key: evaluate_model(
                        run, settings, sampler, key, models[key]["path"], items, seed_indices()
                    )
                    for key in MODEL_ORDER
                }
            raw = {key: suite.read_rows(run, f"{key}__gsm8k") for key in MODEL_ORDER}
            results = {"experiment": "M6 Llama final v1 (Phase A)", **analyze(graded, raw, items)}
            results["outcome_meaning"] = prereg["content"]["outcomes"][results["outcome"]]
            results["evaluation_seconds"] = ml._evaluation_seconds(run)
            results["attempts"] = 1 + sum(e["event"] == "run_resumed" for e in run.events.entries())
            results["telemetry"] = {"all": _telemetry(run)}
            run.record_file("telemetry/gpu.jsonl")
            write_report(
                run,
                "M6 Llama final: candidate 1 against the base and the merges on the held-out items",
                results,
                report_lines(results),
            )
            run.finalize()
    return run, results


# ---- report -----------------------------------------------------------------------------------------------------
def _pts(d: dict) -> str:
    lo, hi = d["ci95"]
    return f"{100 * d['value']:+.1f} ({100 * lo:+.1f} … {100 * hi:+.1f})"


def _f(v: float | None) -> str:
    return "-" if v is None else f"{v:.2f}"


def iv(x: list) -> str:
    return f"({_f(x[0])} … {_f(x[1])})"


def report_lines(r: dict) -> list[str]:
    c = r["criteria"]
    p3 = c["P3"]
    lines = [
        f"**Outcome: {r['outcome']}** (criteria fixed in the prereg before this run; points, paired 95 % bootstrap "
        "interval over items)",
        "",
        f"- P1, damage repaired: IFEval, candidate 1 minus WiSE-FT 0.5 = {_pts(c['P1'])}; above zero with an "
        f"interval that excludes zero: **{c['P1']['holds']}**",
        f"- P2, at the base's level: IFEval, candidate 1 minus base = {_pts(c['P2'])}; lower end at or above "
        f"{100 * CRITERIA['p2_lower_min']:+.1f}: **{c['P2']['holds']}**",
        f"- P3, gain kept: GSM8K strict, candidate 1 minus base = {_pts(p3['vs_base'])}; above zero with an "
        f"interval that excludes zero: {p3['vs_base']['holds']}; candidate 1 minus WiSE-FT 0.3 = "
        f"{_pts(p3['vs_wise_ft_0.3'])}; lower end at or above {100 * CRITERIA['p3_wise03_lower_min']:+.1f}: "
        f"{p3['vs_wise_ft_0.3']['holds']}; both: **{p3['holds']}**",
    ]
    if r.get("outcome_meaning"):
        lines += ["", f"Meaning (from the prereg): {r['outcome_meaning']}"]
    a = r["owner_aim"]
    lines += [
        "",
        f"Operator's aim (information, point values): GSM8K {100 * a['gsm8k']:.1f} vs WiSE-FT 0.5 "
        f"{100 * a['gsm8k_reference_wise_ft_0.5']:.1f}; IFEval {100 * a['ifeval']:.1f} vs base "
        f"{100 * a['ifeval_reference_base']:.1f}; both reached: {a['both_reached']}",
        "",
        f"## Accuracy (%; GSM8K half B, {r['n_items']['gsm8k']} items × {r['samples']['gsm8k']} samples; IFEval "
        f"sealed half, {r['n_items']['ifeval']} prompts × {r['samples']['ifeval']} samples)",
        "",
        "| model | GSM8K strict | GSM8K lenient | IFEval |",
        "|---|---|---|---|",
    ]
    for m, acc in r["accuracy"].items():
        name = f"**{m}**" if m == CAND else m
        lines.append(f"| {name} | " + " | ".join(f"{100 * acc[k]:.1f}" for k in METRICS) + " |")
    lines += [
        "",
        "## Candidate 1 minus each model (points, paired 95 % interval)",
        "",
        "| reference | GSM8K strict | GSM8K lenient | IFEval |",
        "|---|---|---|---|",
    ]
    for ref, d in r["candidate_minus"].items():
        lines.append(f"| {ref} | " + " | ".join(_pts(d[k]) for k in METRICS) + " |")
    lines += [
        "",
        "## Shares (straight line between base and fine-tune: kept + recovered = 1)",
        "",
        "| model | GSM8K gain kept | IFEval loss recovered | sum |",
        "|---|---|---|---|",
    ]
    for m, s in r["shares"].items():
        lines.append(
            f"| {m} | {_f(s['gain_kept'])} {iv(s['gain_kept_ci95'])} | {_f(s['loss_recovered'])} "
            f"{iv(s['loss_recovered_ci95'])} | {_f(s['sum'])} {iv(s['sum_ci95'])} |"
        )
    lines += [
        "",
        "## Diagnostics (sample level, not used in the criteria)",
        "",
        "| model | GSM8K boxed share | accuracy when boxed | GSM8K cut / loop / mean tokens | IFEval cut / loop / "
        "mean tokens |",
        "|---|---|---|---|---|",
    ]
    for m, d in r["diagnostics"].items():
        g, i = d["gsm8k"], d["ifeval"]
        awb = "-" if g["accuracy_when_boxed"] is None else f"{100 * g['accuracy_when_boxed']:.1f}"
        lines.append(
            f"| {m} | {100 * g['boxed_share']:.1f} | {awb} | {100 * g['cut_share']:.1f} / "
            f"{100 * g['loop_share']:.1f} / {g['mean_tokens']:.0f} | {100 * i['cut_share']:.1f} / "
            f"{100 * i['loop_share']:.1f} / {i['mean_tokens']:.0f} |"
        )
    models = list(r["accuracy"])
    lines += [
        "",
        "## IFEval by instruction type (instruction level, strict, %; n = instructions of that type per sample)",
        "",
        "| instruction | n | " + " | ".join(models) + " |",
        "|---|---|" + "---|" * len(models),
    ]
    for inst, row in r["ifeval_by_instruction"].items():
        lines.append(f"| {inst} | {row['n']} | " + " | ".join(f"{100 * row[m]:.0f}" for m in models) + " |")
    secs = r.get("evaluation_seconds") or {}
    if secs:
        lines += ["", "## Evaluation seconds", "", "| evaluation | seconds |", "|---|---|"]
        lines += [f"| {k} | {v:.0f} |" for k, v in secs.items()]
    t = (r.get("telemetry") or {}).get("all") or {}
    if t:
        lines += [
            "",
            f"GPU: max {t.get('temp_c_max')} °C (mean {t.get('temp_c_mean')}), power max {t.get('power_w_max')} W, "
            f"thermal slowdown share hw {t.get('hw_thermal_slowdown_share')} / sw "
            f"{t.get('sw_thermal_slowdown_share')}, {t.get('samples')} samples; attempts: {r.get('attempts', 1)}",
        ]
    return lines


# ---- development smoke (not evidence) ---------------------------------------------------------------------------
SMOKE_ITEMS = 16
SMOKE_MODELS = [CAND, BASE]  # the control recipe is built and verified but answers nothing before the final


def smoke_items(settings: Settings) -> dict[str, list[dict[str, Any]]]:
    """16 dev items per task: GSM8K from half A (opened by the pilot), IFEval from the dev half."""
    ids = {
        "gsm8k": hash_order(ml.gsm8k_half_a(), "m6-llama-final:smoke:gsm8k")[:SMOKE_ITEMS],
        "ifeval": hash_order(suite_splits.load("ifeval").ids("dev"), "m6-llama-final:smoke:ifeval")[
            :SMOKE_ITEMS
        ],
    }
    return _items_for(settings, {t: sorted(v) for t, v in ids.items()})


def run_final_smoke(settings: Settings) -> tuple[RunDir, dict]:
    """Dev check of the final's code path before the Phase A run: all six models are found, verified and (the
    control) built; the prompts are identical; candidate 1 and the base answer 16 dev items per task with the
    final's sample counts; a second pass must reuse the finished evaluations (the resume path)."""
    from weightwright.campaign.state import gpu_lock
    from weightwright.repair.candidate import DEV_REASON
    from weightwright.sysinfo import GpuSampler

    items = smoke_items(settings)
    settings.ensure()
    with gpu_lock(settings, SMOKE_KIND):
        models = prepare_models(settings)
        digests = ml.check_prompts({k: m["path"] for k, m in models.items()}, items)
        split = {"gsm8k": "sealed (test), half A, opened by the pilot", "ifeval": "dev"}
        sections = _sections(models, digests, items, split)
        sections["budgets"]["smoke_items"] = SMOKE_ITEMS
        run = RunDir.create(settings.runs_dir, kind=SMOKE_KIND, phase="dev", **sections)
        opened = suite_splits.load("gsm8k").unseal("sealed", run.events, DEV_REASON)
        if not {it["id"] for it in items["gsm8k"]} <= set(opened):
            raise WwError("GSM8K half A is not part of the test split")
        with run.failure_guard():
            with GpuSampler(run.path / "telemetry" / "gpu.jsonl") as sampler:
                t0 = time.monotonic()
                graded = {
                    k: evaluate_model(run, settings, sampler, k, models[k]["path"], items, seed_indices())
                    for k in SMOKE_MODELS
                }
                wall = time.monotonic() - t0
                again = evaluate_model(
                    run, settings, sampler, CAND, models[CAND]["path"], items, seed_indices()
                )
                if again != graded[CAND]:
                    raise WwError("a second pass did not reuse the finished evaluations unchanged")
            scores = score_arrays(graded, items)
            results = {
                "experiment": "M6 Llama final smoke (dev, not evidence)",
                "models_verified": {k: m["path"] for k, m in models.items()},
                "control": {k: models[CONTROL].get(k) for k in ("coverage", "counts", "built_in_this_call")},
                "accuracy": {m: {t: float(v.mean()) for t, v in by.items()} for m, by in scores.items()},
                "diagnostics": {m: model_metrics(graded[m]) for m in SMOKE_MODELS},
                "instruction_types": len(instruction_table(graded)),
                "resume_check": "finished evaluations were reused unchanged",
                "wall_seconds": round(wall, 1),
                "evaluation_seconds": ml._evaluation_seconds(run),
                "telemetry": {"all": _telemetry(run)},
            }
            run.record_file("telemetry/gpu.jsonl")
            lines = [
                "**Development run, not evidence.** 16 dev items per task; checks the final's code path.",
                "",
                f"- six models found and verified; control built in this call: "
                f"{models[CONTROL]['built_in_this_call']}; coverage: {json.dumps(models[CONTROL]['coverage'])}",
                f"- resume check: {results['resume_check']}",
                "",
                "| model | GSM8K strict | IFEval |",
                "|---|---|---|",
            ]
            lines += [
                f"| {m} | {100 * a['gsm8k']:.1f} | {100 * a['ifeval']:.1f} |"
                for m, a in results["accuracy"].items()
            ]
            lines += ["", "| evaluation | seconds |", "|---|---|"]
            lines += [f"| {k} | {v:.0f} |" for k, v in results["evaluation_seconds"].items()]
            write_report(run, "M6 Llama final smoke (dev)", results, lines)
            run.finalize()
    return run, results
