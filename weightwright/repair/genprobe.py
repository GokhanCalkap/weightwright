"""Generation probe for the M6 Llama pair: answer accuracy of weight variants on problems outside the evaluation
sets (development).

Requested by the editor of round ``m6-llama-repair-1`` after its two candidates (``TOOL_REQUEST_2.md``): the
forward-only probe reads format and style but failed three checks for arithmetic accuracy, so locating the accuracy
part of the fine-tune's gain needs generated answers. Generating on the pilot's dev items is what the candidate
budget controls, and the held-out items are closed; this tool therefore answers a separate problem set and refuses
every evaluation set and every source of the fine-tune's training data by name.

For each variant (a scales spec, as for ``ww merge run``): build the model into a temporary folder, generate
``samples`` answers per problem with the suite engine and the pilot's mode and GSM8K prompt (seeds
``seed_of(item_id, i)``, so variants are paired), grade strict (last ``\\boxed{}``) and lenient (the box, else the
last number) like ``ww repair eval``, delete the temporary model. Everything is recorded in one dev run; a copy of
the results goes to the workspace. No candidate budget is used. Nothing measured here is a claim.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from weightwright.errors import WwError

ITEM_SEED = "m6-genprobe-v1"
DATASETS = {"svamp"}
REFUSED = {
    "gsm8k-test": "the evaluation set (half A is the dev set, half B is held out)",
    "gsm8k": "the evaluation set (half A is the dev set, half B is held out)",
    "ifeval": "the evaluation set",
    "gsm8k-train": "a source of the fine-tune's training data (DART-Math), RESEARCH §20.3",
    "math-train": "a source of the fine-tune's training data (DART-Math), RESEARCH §20.3",
    "math500": "a sealed test pool",
}
MAX_SAMPLES = 16


def read_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    extra = set(cfg) - {"dataset", "n_items", "samples", "note"}
    if extra or "dataset" not in cfg or "samples" not in cfg:
        raise WwError(
            f"{path.name}: needs 'dataset' and 'samples', may have 'n_items', 'note'; got {sorted(cfg)}"
        )
    name = cfg["dataset"]
    if name in REFUSED:
        raise WwError(f"dataset {name!r} is refused: {REFUSED[name]}")
    if name not in DATASETS:
        raise WwError(f"unknown probe dataset {name!r}", fix=f"allowed: {sorted(DATASETS)}")
    s, n = cfg["samples"], cfg.get("n_items")
    if isinstance(s, bool) or not isinstance(s, int) or not 1 <= s <= MAX_SAMPLES:
        raise WwError(f"'samples' must be an integer in 1..{MAX_SAMPLES}")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
        raise WwError("'n_items' must be a positive integer")
    return {"dataset": name, "n_items": n, "samples": s}


def select_items(items: list[dict], n: int | None, dataset: str) -> list[dict]:
    """All items, or a fixed hash-ordered subset of ``n``; always sorted by id. Items without an answer are an
    error (nothing to grade)."""
    from weightwright.data.splits import hash_order

    if any(not it.get("answer") for it in items):
        raise WwError(f"dataset {dataset}: items without an answer")
    by_id = {it["id"]: it for it in items}
    ids = sorted(by_id)
    if n is not None and n < len(ids):
        ids = sorted(hash_order(ids, f"{ITEM_SEED}:{dataset}")[:n])
    elif n is not None and n > len(ids):
        raise WwError(f"dataset {dataset} has {len(ids)} items, asked {n}")
    return [by_id[i] for i in ids]


def slug(i: int, name: str) -> str:
    return f"v{i:02d}-" + (re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-")[:40] or "variant")


def variant_metrics(graded: list[dict], raw: list[dict], items: list[dict], samples: int) -> dict[str, Any]:
    """Accuracy and diagnostics of one variant. ``graded``: suite rows (``correct``, ``pred``, ``cut``, …);
    ``raw``: generation rows with the answer text (for the lenient grade)."""
    from weightwright.domains import math as mathd
    from weightwright.repair.candidate import lenient_pred

    gold = {it["id"]: it["answer"] for it in items}
    strict: dict[str, list[float]] = {}
    lenient: dict[str, list[float]] = {}
    for g in graded:
        strict.setdefault(g["id"], []).append(float(g["correct"]))
    for r in raw:
        lenient.setdefault(r["id"], []).append(
            float(mathd.is_correct(lenient_pred(r["text"]), gold[r["id"]]))
        )
    for name, per in (("strict", strict), ("lenient", lenient)):
        if set(per) != set(gold) or {len(v) for v in per.values()} != {samples}:
            raise WwError(f"{name} grading: answers do not cover {len(gold)} items × {samples} samples")
    boxed = [g for g in graded if g.get("pred") is not None]
    return {
        "strict": float(np.mean([np.mean(strict[it["id"]]) for it in items])),
        "lenient": float(np.mean([np.mean(lenient[it["id"]]) for it in items])),
        "boxed_share": len(boxed) / len(graded),
        "accuracy_when_boxed": float(np.mean([bool(g["correct"]) for g in boxed])) if boxed else None,
        "cut_share": float(np.mean([bool(g["cut"]) for g in graded])),
        "loop_share": float(np.mean([g.get("loop_fired_at_tokens") is not None for g in graded])),
        "mean_tokens": float(np.mean([g["n_tokens"] for g in graded])),
        "answers": len(graded),
        "per_item": {
            "strict": [float(np.mean(strict[it["id"]])) for it in items],
            "lenient": [float(np.mean(lenient[it["id"]])) for it in items],
        },
    }


def pairwise(per_item: dict[str, dict[str, list[float]]], draws: int, seed: int) -> list[dict[str, Any]]:
    """Later variant minus earlier variant for every pair: observed difference and paired 95 % bootstrap interval
    (items resampled with the same indices for both), for the strict and the lenient grade."""
    names = list(per_item)
    if len(names) < 2:
        return []
    n = len(next(iter(per_item.values()))["strict"])
    idx = np.random.default_rng(seed).integers(0, n, size=(draws, n))
    arr = {m: {k: np.asarray(v[k], dtype=float) for k in ("strict", "lenient")} for m, v in per_item.items()}
    out = []
    for j, a in enumerate(names):
        for b in names[:j]:
            row: dict[str, Any] = {"a": a, "b": b}
            for k in ("strict", "lenient"):
                d = arr[a][k] - arr[b][k]
                boot = d[idx].mean(axis=1)
                row[k] = {
                    "value": float(d.mean()),
                    "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                }
            out.append(row)
    return out


def report_lines(r: dict[str, Any]) -> list[str]:
    lines = [
        "**Development measurement, not evidence.** Problems outside the evaluation sets; used to choose edits.",
        "",
        f"- dataset `{r['dataset']['name']}`: {r['dataset']['n_items']} problems × {r['samples']} samples; prompt "
        "and graders as GSM8K in the suite (strict: last `\\boxed{}`; lenient: the box, else the last number)",
        f"- workspace {r['workspace']}; editor: {r.get('editor') or 'not given'}",
        "",
        "| variant | strict | lenient | boxed share | accuracy when boxed | cut | loop | mean tokens | seconds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for v in r["variants"]:
        awb = "-" if v["accuracy_when_boxed"] is None else f"{100 * v['accuracy_when_boxed']:.1f}"
        lines.append(
            f"| {v['name']} | {100 * v['strict']:.1f} | {100 * v['lenient']:.1f} | {100 * v['boxed_share']:.1f} | "
            f"{awb} | {100 * v['cut_share']:.1f} | {100 * v['loop_share']:.1f} | {v['mean_tokens']:.0f} | "
            f"{v['seconds']:.0f} |"
        )
    if r["pairs"]:
        lines += [
            "",
            "## Differences (a − b, points, paired 95 % bootstrap interval)",
            "",
            "| a | b | strict | lenient |",
            "|---|---|---|---|",
        ]

        def cell(d: dict) -> str:
            return f"{100 * d['value']:+.1f} ({100 * d['ci95'][0]:+.1f} … {100 * d['ci95'][1]:+.1f})"

        for p in r["pairs"]:
            lines.append(f"| {p['a']} | {p['b']} | {cell(p['strict'])} | {cell(p['lenient'])} |")
    return lines


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_genprobe(
    settings: Any,
    *,
    workspace: str | Path,
    variants: str | Path,
    config: str | Path,
    out: str | Path,
    editor: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    from weightwright.bench import tasks as suite
    from weightwright.campaign.state import gpu_lock
    from weightwright.data.fetch import load_items, load_record
    from weightwright.domains import math as mathd
    from weightwright.experiments import m6_llama as ml
    from weightwright.experiments.common import BF16, NO_AUTH, NO_TEACHER, model_section, write_report
    from weightwright.merge.methods import Scales
    from weightwright.merge.writer import merge_checkpoints
    from weightwright.provenance.hashing import sha256_file, sha256_ids
    from weightwright.provenance.run import RunDir
    from weightwright.repair.candidate import read_workspace
    from weightwright.repair.probe import read_variants
    from weightwright.sysinfo import GpuSampler, memory_snapshot

    variants, config, out = Path(variants), Path(config), Path(out)
    if out.exists():
        raise WwError(f"{out} already exists", fix="each probe writes a new file (use a new name)")
    ws = read_workspace(workspace)
    cfg = read_config(config)
    var_list = read_variants(variants)
    methods = [Scales.from_spec(v["spec"], base_dir=variants.parent) for v in var_list]
    keys = [slug(i, v["name"]) for i, v in enumerate(var_list)]
    samples = cfg["samples"]
    seed_indices = list(range(samples))
    items = select_items(load_items(settings, cfg["dataset"]), cfg["n_items"], cfg["dataset"])
    ds_record = load_record(settings, cfg["dataset"])
    base, ft = model_section(settings, ml.BASE), model_section(settings, ml.FINE_TUNE)
    mode, task = suite.get_mode(ml.MODE), suite.get_task("gsm8k")
    settings.ensure()
    run = RunDir.create(
        settings.runs_dir,
        kind="m6-llama-genprobe",
        phase="dev",
        model={
            "base": base,
            "fine_tune": ft,
            "editor": editor,
            "workspace": {"id": ws["id"], "path": str(workspace)},
            "variants": [
                {"key": k, "name": v["name"], "spec": m.params()}
                for k, v, m in zip(keys, var_list, methods, strict=True)
            ],
        },
        datasets=[
            {
                "name": cfg["dataset"],
                "source": ds_record["source"],
                "items_sha256": ds_record["items_sha256"],
                "split": "all items (development; outside the evaluation sets)",
                "selected_ids": [it["id"] for it in items],
                "selected_ids_sha256": sha256_ids([it["id"] for it in items]),
            }
        ],
        seeds=[{"rule": "seed_of(item_id, i)", "seed_indices": seed_indices, "bootstrap": ml.BOOT}],
        sampling={
            ml.MODE: mode.sampling,
            "max_tokens": mode.max_tokens,
            "template_kwargs": mode.template_kwargs,
            "prompt": "GSM8K prompt of the suite (domains/math.py INSTRUCTION)",
        },
        budgets={"engine": suite.SUITE_ENGINE, "answers": len(items) * samples * len(var_list)},
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    run.write_text("inputs/variants.json", variants.read_text(encoding="utf-8"))
    run.write_text("inputs/config.json", config.read_text(encoding="utf-8"))
    partial = out.with_name(out.stem + ".partial.json")
    results: dict[str, Any] = {
        "experiment": "M6 Llama generation probe (dev, not evidence)",
        "run_id": run.run_id,
        "complete": False,
        "workspace": ws["id"],
        "editor": editor,
        "dataset": {
            "name": cfg["dataset"],
            "n_items": len(items),
            "source": ds_record["source"],
            "question": "Body + ' ' + Question" if cfg["dataset"] == "svamp" else "question",
        },
        "samples": samples,
        "mode": ml.MODE,
        "inputs": {"variants_sha256": sha256_file(variants), "config_sha256": sha256_file(config)},
        "item_ids": [it["id"] for it in items],
        "variants": [],
        "pairs": [],
    }
    base_dir, ft_dir = Path(base["path"]), Path(ft["path"])
    tmp_root = Path(settings.cache_dir) / "genprobe" / run.run_id
    with gpu_lock(settings, f"m6-llama-genprobe {run.run_id}"), run.failure_guard():
        try:
            with GpuSampler(run.path / "telemetry" / "gpu.jsonl") as sampler:
                for key, v, m in zip(keys, var_list, methods, strict=True):
                    t0 = time.monotonic()
                    model_dir = tmp_root / key
                    run.log("variant_build_started", key=key, name=v["name"], path=str(model_dir))
                    model_dir.parent.mkdir(parents=True, exist_ok=True)
                    rec = merge_checkpoints(base_dir, ft_dir, model_dir, m, allow_extra_vocab_rows=True)
                    run.write_json(f"merges/{key}.json", rec)
                    try:
                        name = f"{key}__{cfg['dataset']}"
                        sampler.mark(name)
                        tok = ml._tokenizer(str(model_dir))
                        eng = ml._engine()
                        used = eng.pop("_gpu_used_by_others_mib")
                        run.log("evaluation_started", name=name, gpu_used_by_others_mib=used, **eng)
                        graded, _ = suite.evaluate_task(
                            run, name, task, mode, tok, str(model_dir), items, seed_indices, settings, eng
                        )
                        raw = suite.read_rows(run, name)
                    finally:
                        shutil.rmtree(model_dir, ignore_errors=True)
                        run.log("variant_model_deleted", key=key, path=str(model_dir))
                    met = variant_metrics(graded, raw, items, samples)
                    secs = round(time.monotonic() - t0, 1)
                    run.log(
                        "evaluation_finished",
                        name=name,
                        wall_s=secs,
                        telemetry=sampler.summary(name),
                        resources=memory_snapshot(),
                    )
                    results["variants"].append(
                        {"name": v["name"], "key": key, "spec": m.params(), "seconds": secs, **met}
                    )
                    _write_json(partial, results)
                results["telemetry"] = sampler.summary()
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
        run.record_file("telemetry/gpu.jsonl")
        results["pairs"] = pairwise(
            {v["name"]: v["per_item"] for v in results["variants"]}, ml.BOOT["draws"], ml.BOOT["seed"]
        )
        results["grader_check"] = {"instruction": mathd.INSTRUCTION}
        results["complete"] = True
        write_report(run, "M6 Llama generation probe (dev)", results, report_lines(results))
        run.finalize()
    _write_json(out, results)
    partial.unlink(missing_ok=True)
    return run, results
