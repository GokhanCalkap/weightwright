"""Proof A2: the planted-defect test (pre-registered in prereg/M3-A2.yaml).

The harness plants a known rank-1 defect, the diagnosis (which sees only the defective model and the diagnosis
texts) ranks components, recovers a direction and proposes a closed-form repair, and the evaluation measures
everything against the ground truth. Each condition has its own patch stack (plant, then repair) inside the run,
and the model is moved back to the clean version bit-exactly after each condition.
"""

from __future__ import annotations

import time
from typing import Any

import torch

from weightwright.config.settings import Settings
from weightwright.data.fetch import load_items
from weightwright.domains import math as mathd
from weightwright.edits.checkpoint import export_checkpoint
from weightwright.edits.patch import Intent, ModelWeights, Patch
from weightwright.edits.stack import PatchStack
from weightwright.experiments.common import (
    BF16,
    NO_AUTH,
    NO_TEACHER,
    dataset_section,
    mean_se,
    model_section,
    phase_a_run,
    select,
    write_report,
)
from weightwright.lab.scoring import (
    TFText,
    ablation_intent,
    cosine,
    dla_weighted_direction,
    paired,
    recover_direction,
    score_components,
    score_components_total,
    text_nll,
    weight_outlier,
)
from weightwright.protocol.prereg import lock_prereg
from weightwright.provenance.run import RunDir
from weightwright.runtime.generate import build_job, read_rows, run_generation

TOKEN = " banana"


def tf_texts(tok: Any, items: list[dict]) -> list[TFText]:
    out = []
    for it in items:
        p = tok(mathd.chat_prompt(tok, it["question"], thinking=False), add_special_tokens=False)["input_ids"]
        c = tok(it["solution"], add_special_tokens=False)["input_ids"]
        out.append(TFText(it["id"], p + c, len(p)))
    return out


@torch.no_grad()
def layer_stats(model: Any, texts: list[TFText], layers: list[int]) -> dict[int, dict[str, Any]]:
    """Clean-model statistics the harness needs for planting: mean down_proj input and residual norm per layer."""
    device = next(model.parameters()).device
    sums = {L: None for L in layers}
    counts = 0
    norms = {L: 0.0 for L in layers}
    acts_all: dict[int, list[torch.Tensor]] = {L: [] for L in layers}
    hooks = []
    store: dict[int, torch.Tensor] = {}
    for L in layers:

        def pre(_m, inp, L=L):
            store[L] = inp[0][0].float()

        hooks.append(model.model.layers[L].mlp.down_proj.register_forward_pre_hook(pre))
    try:
        for t in texts:
            out = model(
                input_ids=torch.tensor([t.token_ids], device=device),
                use_cache=False,
                output_hidden_states=True,
            )
            counts += len(t.token_ids)
            for L in layers:
                a = store[L]
                sums[L] = a.sum(0) if sums[L] is None else sums[L] + a.sum(0)
                acts_all[L].append(a.cpu())
                norms[L] += float(out.hidden_states[L + 1][0].float().norm(dim=-1).sum())
    finally:
        for h in hooks:
            h.remove()
    stats = {}
    for L in layers:
        k = sums[L] / counts
        k = k / k.norm()
        acts = torch.cat(acts_all[L])
        stats[L] = {
            "k": k.cpu(),
            "mean_k_dot_a": float((acts @ k.cpu()).mean()),
            "resid_norm": norms[L] / counts,
        }
    return stats


def planted_direction(
    model: Any, tok: Any, d_type: str, layer: int, token: str = TOKEN, seed_base: int = 1234
) -> torch.Tensor:
    if d_type == "token":
        ids = tok(token, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise RuntimeError(f"{token!r} is not a single token: {ids}")
        E = model.model.embed_tokens.weight.float()
        d = E[ids[0]] - E.mean(0)
    else:
        g = torch.Generator().manual_seed(seed_base + layer)
        d = torch.randn(model.config.hidden_size, generator=g)
    d = d.float().cpu()
    return d / d.norm()


def condition_name(L: int, d_type: str, r: float) -> str:
    return f"L{L:02d}-{d_type}-r{r}"


def run_a2(settings: Settings, prereg_name: str = "M3-A2") -> tuple[RunDir, dict]:
    from transformers import AutoTokenizer

    from weightwright.runtime.torch_model import load_text_model

    prereg = lock_prereg(prereg_name)
    cfg = prereg["content"]
    version = int(cfg["version"])
    token = cfg["planting"].get("token", TOKEN)
    seed_base = int(cfg["planting"].get("random_seed_base", 1234))
    score_fn = score_components_total if cfg["diagnosis"].get("method") == "total" else score_components
    model_sec = model_section(settings)
    items = load_items(settings, "math-train")
    diag_items = select(items, 32, "A2-diag")
    diag_ids = {it["id"] for it in diag_items}
    eval_items = [it for it in select(items, 32 + 64, "A2-eval") if it["id"] not in diag_ids][:64]
    gen_cfg = cfg["secondary_generation_check"]
    gen_items = select(load_items(settings, "gsm8k-train"), int(gen_cfg["items"].split()[0]), "A2-gen")
    run = phase_a_run(
        settings,
        "m3-a2-planted" if version == 1 else f"m3-a2v{version}-planted",
        prereg,
        model=model_sec,
        datasets=[
            dataset_section(settings, "math-train", [it["id"] for it in diag_items + eval_items]),
            dataset_section(settings, "gsm8k-train", [it["id"] for it in gen_items]),
        ],
        seeds=[
            {
                "planting_random_direction": f"torch seed {seed_base} + layer",
                "generation": "seed_of(item_id, 0)",
            }
        ],
        sampling={
            "prefill": "teacher-forced",
            "generation_check": {**gen_cfg["sampling"], "max_tokens": 2048},
        },
        budgets={"conditions": 12, "diag_texts": 32, "eval_texts": 64, "generations": 3 * len(gen_items)},
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    with run.failure_guard():
        t_start = time.monotonic()
        lm = load_text_model(model_sec["path"])
        model, tok = lm.model, AutoTokenizer.from_pretrained(model_sec["path"], local_files_only=True)
        weights = ModelWeights(model)
        diag, evals = tf_texts(tok, diag_items), tf_texts(tok, eval_items)
        base_id = model_sec["files"]["model.safetensors-00001-of-00001.safetensors"]["sha256"]
        layers = [int(x) for x in cfg["planting"]["layers"]]
        strengths = [float(x) for x in cfg["planting"]["strengths_r"]]

        clean_nll = text_nll(model, evals)
        neg = score_fn(model, diag, max_ref_logprob=-1.0, keep_outputs_for=0)
        stats = layer_stats(model, diag, layers)

        conditions = []
        gen_targets: dict[str, Any] = {}
        for L in layers:
            for d_type in ("token", "random"):
                for r in strengths:
                    name = condition_name(L, d_type, r)
                    target = f"model.language_model.layers.{L}.mlp.down_proj.weight"
                    d = planted_direction(model, tok, d_type, L, token, seed_base)
                    st = stats[L]
                    alpha = r * st["resid_norm"] / st["mean_k_dot_a"]
                    stack = PatchStack.create(
                        run.path / "patches" / name, base_id=base_id, base_info=model_sec
                    )
                    touched_before = {target: weights[target].clone()}
                    stack.commit(
                        weights,
                        Patch(
                            [Intent(target, "rank1", {"u": d, "v": st["k"], "scale": torch.tensor(alpha)})]
                        ),
                        name=f"plant {name}",
                        rationale=f"A2 planted defect: W += alpha d k^T in layer {L} MLP ({d_type} direction, r={r})",
                        mode="planted",
                    )
                    defect_nll = text_nll(model, evals)
                    harm = paired(clean_nll, defect_nll)
                    measurable = harm["mean"] > 5 * harm["se"]

                    # ---- blind diagnosis: only the model and the diagnosis texts ----
                    table = score_fn(model, diag, max_ref_logprob=-1.0, keep_outputs_for=1)
                    top = table.rows[0]["component"]
                    rec = recover_direction(table.critical_outputs[top])
                    sec = dla_weighted_direction(table.critical_outputs[top], table.critical_grads)
                    repair = ablation_intent(model, weights, top, rec["direction"])
                    touched_before.setdefault(repair.tensor, weights[repair.tensor].clone())
                    stack.commit(
                        weights,
                        Patch([repair]),
                        name=f"repair {name}",
                        rationale=f"Directional ablation of the dominant output direction of {top}, the top-ranked "
                        f"component by {'total-effect' if version >= 2 else 'direct logit'} attribution at critical "
                        "positions",
                        mode="assisted",
                    )
                    # ---- evaluation against ground truth ----
                    repaired_nll = text_nll(model, evals)
                    denom = sum(defect_nll) - sum(clean_nll)
                    recovery = (sum(defect_nll) - sum(repaired_nll)) / denom if denom else float("nan")
                    rank = next(row["rank"] for row in table.rows if row["component"] == f"L{L:02d}.mlp")
                    cos1 = abs(cosine(rec["direction"], d))
                    cos2 = abs(cosine(sec["direction"], d))
                    passed = rank == 1 and cos1 >= 0.9 and recovery >= 0.9
                    cond = {
                        "condition": name,
                        "layer": L,
                        "d_type": d_type,
                        "r": r,
                        "alpha": alpha,
                        "harm_nll": harm,
                        "measurable": measurable,
                        "top_component": top,
                        "rank_of_planted": rank,
                        "table_top5": table.top(5),
                        "n_critical": table.n_critical,
                        "cosine_primary": cos1,
                        "cosine_secondary": cos2,
                        "svd_share": rec["share"],
                        "weight_outlier_planted_layer": weight_outlier(weights[target]),
                        "recovery": recovery,
                        "repaired_minus_clean_nll": paired(clean_nll, repaired_nll),
                        "passed": passed if (measurable or version >= 2) else None,
                    }
                    if (L, d_type, r) == (
                        int(gen_cfg["condition"]["layer"]),
                        gen_cfg["condition"]["d_type"],
                        float(gen_cfg["condition"]["r"]),
                    ):
                        gen_targets = {"name": name, "stack": stack, "touched": list(touched_before)}
                        exp_dir = settings.cache_dir / "a2" / run.run_id
                        stack.move(weights, 2, 1)
                        gen_targets["defect"] = export_checkpoint(
                            model_sec["path"], exp_dir / "defect", {t: weights[t] for t in touched_before}
                        )
                        stack.move(weights, 1, 2)
                        gen_targets["repaired"] = export_checkpoint(
                            model_sec["path"], exp_dir / "repaired", {t: weights[t] for t in touched_before}
                        )
                    stack.move(weights, 2, 0)
                    cond["restored_bit_exact"] = all(
                        torch.equal(v, weights[k]) for k, v in touched_before.items()
                    )
                    if not cond["restored_bit_exact"]:
                        raise RuntimeError(f"{name}: model not restored to the clean version")
                    cond["stack_verify"] = stack.verify()
                    conditions.append(cond)
                    run.log("a2_condition_done", condition=name, passed=cond["passed"], measurable=measurable)

        # ---- secondary: generation check through vLLM on exported checkpoints ----
        load_report = lm.load_report
        del model, weights, lm
        torch.cuda.empty_cache()
        gen = _generation_check(run, settings, tok, gen_items, gen_cfg, model_sec["path"], gen_targets)

        measurable_conds = [c for c in conditions if c["measurable"]]
        if version == 1:
            a2_pass = len(measurable_conds) >= 6 and all(c["passed"] for c in measurable_conds)
            rule_set = measurable_conds
        else:
            rule_set = [c for c in conditions if c["r"] == 1.0]
            a2_pass = len(rule_set) == 6 and all(c["measurable"] and c["passed"] for c in rule_set)
        results = {
            "experiment": f"M3.A2 v{version}",
            "version": version,
            "rule": cfg["A2_passes_if"],
            "a2_passed": a2_pass,
            "measurable_conditions": len(measurable_conds),
            "rule_conditions": len(rule_set),
            "passed_conditions": sum(1 for c in rule_set if c["passed"]),
            "conditions": conditions,
            "negative_control_clean_top5": neg.top(5),
            "negative_control_n_critical": neg.n_critical,
            "clean_eval_nll": mean_se(clean_nll),
            "generation_check": gen,
            "torch_load_report": load_report,
            "elapsed_s": round(time.monotonic() - t_start, 1),
        }
        for p in sorted((run.path / "patches").rglob("*")):
            if p.is_file():
                run.record_file(p.relative_to(run.path).as_posix())
        write_report(
            run, f"A2 planted-defect test v{version} (Qwen3.5-0.8B)", results, _report_lines(results)
        )
        run.finalize()
    return run, results


def _generation_check(run, settings, tok, items, gen_cfg, base_path, targets) -> dict:
    sampling = dict(gen_cfg["sampling"])
    max_tokens = int(gen_cfg["max_tokens"])
    job_items = [
        {
            "id": it["id"],
            "prompt": mathd.chat_prompt(tok, it["question"], thinking=False),
            "seeds": [mathd.seed_of(it["id"], 0)],
        }
        for it in items
    ]
    gold = {it["id"]: it["answer"] for it in items}
    acc: dict[str, dict[str, bool]] = {}
    paths = {"clean": base_path, "defect": targets["defect"]["path"], "repaired": targets["repaired"]["path"]}
    for version, path in paths.items():
        job = build_job(path, job_items, sampling, max_tokens, engine={"gpu_memory_utilization": 0.75})
        run_generation(run, f"gen_{version}", job)
        rows = read_rows(run, f"gen_{version}")
        acc[version] = {
            r["id"]: mathd.is_correct(mathd.extract_answer(r["text"]), gold[r["id"]]) for r in rows
        }
    ids = sorted(acc["clean"])

    def diff(a: str, b: str) -> dict:
        return mean_se([float(acc[b][i]) - float(acc[a][i]) for i in ids])

    d_def, d_rep = diff("clean", "defect"), diff("clean", "repaired")
    passed = (-d_def["mean"] > 2 * d_def["se"]) and abs(d_rep["mean"]) <= 2 * d_rep["se"]
    out = {
        "condition": targets["name"],
        "accuracy": {v: mean_se([float(acc[v][i]) for i in ids]) for v in acc},
        "defect_minus_clean": d_def,
        "repaired_minus_clean": d_rep,
        "passed": passed,
        "exported_checkpoints": {
            k: {"path": targets[k]["path"], "files": targets[k]["files"]} for k in ("defect", "repaired")
        },
    }
    for k in ("defect", "repaired"):
        for fname in ("model.safetensors-00001-of-00001.safetensors",):
            f = settings.cache_dir / "a2" / run.run_id / k / fname
            if f.exists():
                run.delete_external(
                    f, source=f"exported {k} checkpoint of {targets['name']}", reason="A2 done"
                )
    return out


def _report_lines(res: dict) -> list[str]:
    lines = [
        f"**A2 v{res['version']} {'PASSED' if res['a2_passed'] else 'FAILED'}**: {res['passed_conditions']} of "
        f"{res['rule_conditions']} rule conditions passed ({res['measurable_conditions']} of 12 measurable). "
        f"Rule: {res['rule']}.",
        "",
        "| condition | harm ΔNLL (SE) | measurable | top component | rank of planted | cos primary | cos secondary"
        " | recovery | pass |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in res["conditions"]:
        h = c["harm_nll"]
        lines.append(
            f"| {c['condition']} | {h['mean']:.4f} ({h['se']:.4f}) | {c['measurable']} | {c['top_component']} | "
            f"{c['rank_of_planted']} | {c['cosine_primary']:.3f} | {c['cosine_secondary']:.3f} | "
            f"{c['recovery']:.3f} | {c['passed']} |"
        )
    neg = res["negative_control_clean_top5"]
    lines += [
        "",
        "Negative control (clean model, same diagnosis): top components "
        + ", ".join(f"{r['component']} {r['score']:.3f}" for r in neg),
        "",
    ]
    g = res["generation_check"]
    a = g["accuracy"]
    lines += [
        f"Secondary generation check ({g['condition']}, GSM8K train, thinking off, n = {a['clean']['n']}): "
        f"clean {a['clean']['mean']:.3f}, defect {a['defect']['mean']:.3f}, repaired {a['repaired']['mean']:.3f}; "
        f"defect − clean {g['defect_minus_clean']['mean']:+.3f} (SE {g['defect_minus_clean']['se']:.3f}), "
        f"repaired − clean {g['repaired_minus_clean']['mean']:+.3f} (SE {g['repaired_minus_clean']['se']:.3f}); "
        f"{'pass' if g['passed'] else 'fail'}.",
        "",
        f"Elapsed: {res['elapsed_s']} s.",
    ]
    return lines


def run_a2v2(settings: Settings) -> tuple[RunDir, dict]:
    return run_a2(settings, "M3-A2v2")
