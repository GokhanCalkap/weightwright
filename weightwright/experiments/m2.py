"""Milestone M2 Phase A runs: engine parity, the loop-symptom pilot with early-stop calibration data, and bench.

Each run is pre-registered in ``prereg/M2.yaml`` (locked: committed, unmodified), writes full evidence into its run
folder and is finalized, so ``ww verify`` can check it. Metric functions are pure and unit-tested.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

from weightwright.config.settings import Settings
from weightwright.data.fetch import load_items
from weightwright.domains import math as mathd
from weightwright.experiments.common import (
    BF16,
    NO_AUTH,
    NO_TEACHER,
    dataset_section,
    mean_se,
    model_section,
    num,
    phase_a_run,
    select,
    write_report,
)
from weightwright.protocol.prereg import lock_prereg
from weightwright.provenance.run import RunDir
from weightwright.runtime.generate import build_job, read_rows, run_generation
from weightwright.runtime.loops import loop_end


# ---- pure metrics --------------------------------------------------------------------------------------------
def parity_metrics(torch_rows: dict[str, dict], vllm_rows: dict[str, dict]) -> dict[str, Any]:
    """Compare per-token teacher-forced log-probs. Rows: id -> {token_logprobs, top1_ids, [kl]}."""
    diffs, signed, agree, kls = [], [], [], []
    per_item = {}
    for item_id in sorted(torch_rows):
        t, v = torch_rows[item_id], vllm_rows[item_id]
        if len(t["token_logprobs"]) != len(v["token_logprobs"]):
            raise ValueError(f"{item_id}: different number of scored tokens")
        d = [b - a for a, b in zip(t["token_logprobs"], v["token_logprobs"], strict=True)]
        ag = [a == b for a, b in zip(t["top1_ids"], v["top1_ids"], strict=True)]
        diffs += [abs(x) for x in d]
        signed += d
        agree += ag
        kls += t.get("kl_top20", [])
        per_item[item_id] = {
            "tokens": len(d),
            "mean_abs_dlogprob": sum(abs(x) for x in d) / len(d),
            "top1_agreement": sum(ag) / len(ag),
        }
    srt = sorted(diffs)
    p99 = srt[min(len(srt) - 1, math.ceil(0.99 * len(srt)) - 1)]
    return {
        "tokens": len(diffs),
        "mean_abs_dlogprob": sum(diffs) / len(diffs),
        "p99_abs_dlogprob": p99,
        "max_abs_dlogprob": srt[-1],
        "mean_signed_dlogprob": sum(signed) / len(signed),
        "top1_agreement": sum(agree) / len(agree),
        "kl_top20_approx_mean": (sum(kls) / len(kls)) if kls else None,
        "per_item": per_item,
    }


def parity_verdict(metrics: dict[str, Any], pass_if: dict[str, str]) -> dict[str, Any]:
    checks = {
        "mean_abs_dlogprob": metrics["mean_abs_dlogprob"] <= num(pass_if["mean_abs_dlogprob"]),
        "top1_agreement": metrics["top1_agreement"] >= num(pass_if["top1_agreement"]),
        "abs_mean_signed_dlogprob": abs(metrics["mean_signed_dlogprob"])
        <= num(pass_if["abs_mean_signed_dlogprob"]),
    }
    return {"passed": all(checks.values()), "checks": checks, "thresholds": pass_if}


def grade_rows(rows: list[dict], gold: dict[str, str | None], max_tokens: int) -> list[dict]:
    out = []
    for r in rows:
        pred = mathd.extract_answer(r["text"])
        cut = r["finish"] == "length" or r["n_tokens"] >= max_tokens
        out.append(
            {
                **{k: r[k] for k in ("id", "sample", "seed", "n_tokens", "finish")},
                "pred": pred,
                "correct": mathd.is_correct(pred, gold.get(r["id"])),
                "cut": cut,
                "loop_end": loop_end(r["text"]) if cut else False,
                "loop_fired_at_tokens": r.get("loop_fired_at_tokens"),
            }
        )
    return out


def pilot_metrics(graded: list[dict], max_tokens: int) -> dict[str, Any]:
    n = len(graded)

    def share(key: str) -> dict:
        return mean_se([1.0 if g[key] else 0.0 for g in graded])

    return {
        "answers": n,
        "accuracy": share("correct"),
        "cut_share": share("cut"),
        "loop_end_share": share("loop_end"),
        "mean_tokens": mean_se([float(g["n_tokens"]) for g in graded]),
        "failures": {
            "wrong_answer": sum((not g["correct"]) and g["pred"] is not None for g in graded),
            "no_answer_finished": sum(g["pred"] is None and not g["cut"] for g in graded),
            "cut_at_max_tokens": sum(g["cut"] for g in graded),
        },
        "max_tokens": max_tokens,
    }


def early_stop_calibration(graded: list[dict], max_tokens: int) -> dict[str, Any]:
    fired = [g for g in graded if g["loop_fired_at_tokens"] is not None]
    finished = [g for g in graded if g["finish"] == "stop"]
    true_stop = [g for g in fired if g["cut"] and g["loop_end"]]
    false_stop = [g for g in fired if g["finish"] == "stop"]
    other = [g for g in fired if g not in true_stop and g not in false_stop]
    missed = [g for g in graded if g["cut"] and g["loop_end"] and g["loop_fired_at_tokens"] is None]
    saved = sum(max_tokens - g["loop_fired_at_tokens"] for g in true_stop)
    total = sum(g["n_tokens"] for g in graded)
    return {
        "answers": len(graded),
        "finished_answers": len(finished),
        "fired": len(fired),
        "true_stop": len(true_stop),
        "false_stop": len(false_stop),
        "false_stop_ids": [f"{g['id']}#{g['sample']}" for g in false_stop],
        "false_stop_correct": sum(g["correct"] for g in false_stop),
        "fired_other": len(other),
        "missed_loops": len(missed),
        "false_stop_per_answer": len(false_stop) / len(graded) if graded else None,
        "false_stop_per_finished": (len(false_stop) / len(finished)) if finished else None,
        "saved_tokens": saved,
        "saved_share_of_generated": saved / total if total else None,
        "fire_position_tokens": sorted(g["loop_fired_at_tokens"] for g in true_stop),
    }


# ---- parity ---------------------------------------------------------------------------------------------------
def run_parity(settings: Settings) -> tuple[RunDir, dict]:
    import torch

    from weightwright.runtime.torch_model import load_text_model

    prereg = lock_prereg("M2")
    cfg = prereg["content"]["experiments"]["parity"]
    model = model_section(settings)
    items = select(load_items(settings, "math-train"), 16, "M2-parity")
    ids = [it["id"] for it in items]
    run = phase_a_run(
        settings,
        "m2-parity",
        prereg,
        model=model,
        datasets=[dataset_section(settings, "math-train", ids)],
        seeds=[{"note": "no sampling; teacher-forced scoring is deterministic up to kernel non-determinism"}],
        sampling={"teacher_forced": True, "top_k_returned": 20},
        budgets={"prefill_texts": len(ids)},
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    with run.failure_guard():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model["path"], local_files_only=True)
        seqs = []
        for it in items:
            p = tok(mathd.chat_prompt(tok, it["question"], thinking=False), add_special_tokens=False)[
                "input_ids"
            ]
            c = tok(it["solution"], add_special_tokens=False)["input_ids"]
            seqs.append({"id": it["id"], "token_ids": p + c, "start": len(p)})
        job = {
            "task": "prompt_logprobs",
            "model": model["path"],
            "engine": {
                "dtype": "bfloat16",
                "language_model_only": True,
                "gpu_memory_utilization": 0.80,
                "enable_prefix_caching": False,
                "max_model_len": max(len(s["token_ids"]) for s in seqs) + 16,
                "seed": 0,
            },
            "top_k": 20,
            "items": seqs,
        }
        vsum = run_generation(run, "vllm_prompt_logprobs", job)
        vrows = {r["id"]: r for r in read_rows(run, "vllm_prompt_logprobs")}

        lm = load_text_model(model["path"])
        trows = {}
        t0 = time.monotonic()
        for s in seqs:
            ids_t = torch.tensor([s["token_ids"]], device=lm.device)
            with torch.inference_mode():
                logp = torch.log_softmax(lm.model(input_ids=ids_t, use_cache=False).logits[0].float(), dim=-1)
            start = s["start"]
            pred = logp[start - 1 : -1]
            tgt = ids_t[0, start:]
            tok_lp = pred.gather(-1, tgt[:, None])[:, 0].cpu().tolist()
            top1 = pred.argmax(-1).cpu().tolist()
            kl = []
            for pos, top in enumerate(vrows[s["id"]]["top"]):
                tids = torch.tensor([int(t) for t in top], device=lm.device)
                lv = torch.tensor(list(top.values()), device=lm.device, dtype=torch.float32)
                lt = pred[pos, tids]
                pv = torch.softmax(lv, 0)
                kl.append(float((pv * (torch.log_softmax(lv, 0) - torch.log_softmax(lt, 0))).sum()))
            trows[s["id"]] = {"token_logprobs": tok_lp, "top1_ids": top1, "kl_top20": kl}
        torch_s = time.monotonic() - t0
        for item_id, r in sorted(trows.items()):
            run.append_jsonl("outputs/torch_logprobs.jsonl", {"id": item_id, **r})

        metrics = parity_metrics(trows, vrows)
        verdict = parity_verdict(metrics, cfg["pass_if"])
        results = {
            "experiment": "M2.parity",
            "metrics": metrics,
            "verdict": verdict,
            "torch_load_report": lm.load_report,
            "timing": {"vllm": vsum, "torch_scoring_s": round(torch_s, 2)},
            "item_ids": ids,
        }
        m = metrics
        write_report(
            run,
            "M2 parity: vLLM vs torch teacher-forced log-probabilities",
            results,
            [
                f"- items: {len(ids)}, scored tokens: {m['tokens']}",
                f"- mean |Δ logprob|: {m['mean_abs_dlogprob']:.4f} nats "
                f"(threshold {cfg['pass_if']['mean_abs_dlogprob']})",
                f"- p99 |Δ logprob|: {m['p99_abs_dlogprob']:.4f}; max {m['max_abs_dlogprob']:.4f}",
                f"- mean signed Δ (vLLM − torch): {m['mean_signed_dlogprob']:+.4f} (threshold |x| "
                f"{cfg['pass_if']['abs_mean_signed_dlogprob']})",
                f"- top-1 agreement: {m['top1_agreement']:.4f} (threshold {cfg['pass_if']['top1_agreement']})",
                f"- approximate KL on vLLM top-20 (secondary): {m['kl_top20_approx_mean']:.5f}",
                f"- torch kernels: {json.dumps(lm.load_report['kernels'])}",
                "",
                f"**Verdict: {'PASS' if verdict['passed'] else 'FAIL'}** against the pre-registered thresholds.",
            ],
        )
        run.finalize()
        return run, results


# ---- pilot ----------------------------------------------------------------------------------------------------
def run_pilot_loops(settings: Settings) -> tuple[RunDir, dict]:
    from transformers import AutoTokenizer

    prereg = lock_prereg("M2")
    cfg = prereg["content"]["experiments"]["pilot_loops"]
    det_cfg = prereg["content"]["experiments"]["early_stop_calibration"]["detector"]
    model = model_section(settings)
    items = select(load_items(settings, "math-train"), int(cfg["items"].split()[0]), "M2-pilot")
    ids = [it["id"] for it in items]
    max_tokens = int(cfg["max_tokens"])
    sampling = dict(cfg["sampling"])
    if sampling != mathd.SAMPLING_THINKING_EXP8:
        raise RuntimeError("prereg sampling differs from the exp8 constants")
    run = phase_a_run(
        settings,
        "m2-pilot-loops",
        prereg,
        model=model,
        datasets=[dataset_section(settings, "math-train", ids)],
        seeds=[{"rule": cfg["seed_rule"], "samples_per_item": 1}],
        sampling={**sampling, "max_tokens": max_tokens, "thinking": True},
        budgets={"generations": len(ids), "max_tokens_per_answer": max_tokens},
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    with run.failure_guard():
        tok = AutoTokenizer.from_pretrained(model["path"], local_files_only=True)
        job_items = [
            {
                "id": it["id"],
                "prompt": mathd.chat_prompt(tok, it["question"], thinking=True),
                "seeds": [mathd.seed_of(it["id"], 0)],
            }
            for it in items
        ]
        job = build_job(
            model["path"],
            job_items,
            sampling,
            max_tokens,
            loop_mode="shadow",
            engine={"max_num_seqs": 20, "gpu_memory_utilization": 0.88},
            max_model_len=max_tokens + 1024,
        )
        job["loop_check_every_chars"] = int(det_cfg["check_every_chars"])
        summary = run_generation(run, "pilot", job)
        rows = read_rows(run, "pilot")
        gold = {it["id"]: it["answer"] for it in items}
        graded = grade_rows(rows, gold, max_tokens)
        for g in graded:
            run.append_jsonl("outputs/pilot_graded.jsonl", g)
        metrics = pilot_metrics(graded, max_tokens)
        calib = early_stop_calibration(graded, max_tokens)
        threshold = num(cfg["reproduced_if"].split(">=")[1])
        reproduced = metrics["cut_share"]["mean"] >= threshold
        results = {
            "experiment": "M2.pilot_loops",
            "metrics": metrics,
            "symptom_reproduced": reproduced,
            "reproduced_if": cfg["reproduced_if"],
            "early_stop_calibration": calib,
            "throughput": summary,
            "item_ids": ids,
        }
        m, c = metrics, calib
        write_report(
            run,
            "M2 pilot: Qwen3.5-0.8B thinking-loop symptom",
            results,
            [
                f"- answers: {m['answers']} (MATH train, thinking on, exp8 sampling, max {max_tokens} tokens)",
                f"- cut at max tokens: {m['cut_share']['mean']:.3f} (SE {m['cut_share']['se']:.3f})",
                f"- cut and ending in a verbatim loop (loop_end): {m['loop_end_share']['mean']:.3f}",
                f"- accuracy: {m['accuracy']['mean']:.3f} (SE {m['accuracy']['se']:.3f})",
                f"- mean tokens per answer: {m['mean_tokens']['mean']:.0f}",
                f"- throughput: {summary['generated_tokens_per_s']} generated tokens/s "
                f"over {summary['generation_s']} s",
                "",
                f"**Symptom reproduced: {'yes' if reproduced else 'no'}** "
                f"(pre-registered rule: {cfg['reproduced_if']}).",
                "",
                "## Early-stop calibration data (interim; abort mode stays off)",
                f"- detector fired: {c['fired']}; true stops: {c['true_stop']}; false stops: {c['false_stop']} "
                f"(of {c['finished_answers']} finished answers); missed loops: {c['missed_loops']}",
                f"- tokens that abort mode would have saved: {c['saved_tokens']} "
                f"({(c['saved_share_of_generated'] or 0):.1%} of generated)",
            ],
        )
        run.finalize()
        return run, results


# ---- bench ----------------------------------------------------------------------------------------------------
BENCH_GEN = [(1, 1024), (16, 1024), (64, 1024), (32, 8192)]
BENCH_PREFILL = [512, 4096]


def run_bench(settings: Settings) -> tuple[RunDir, dict]:
    import torch
    from transformers import AutoTokenizer

    from weightwright.runtime.torch_model import load_text_model

    prereg = lock_prereg("M2")
    model = model_section(settings)
    questions = select(load_items(settings, "gsm8k-train"), 64, "M2-bench")
    run = phase_a_run(
        settings,
        "m2-bench",
        prereg,
        model=model,
        datasets=[dataset_section(settings, "gsm8k-train", [q["id"] for q in questions])],
        seeds=[{"rule": "seed_of(item_id, 0)"}],
        sampling={**mathd.SAMPLING_THINKING_EXP8, "ignore_eos": True},
        budgets={"configs": BENCH_GEN},
        teachers=NO_TEACHER,
        authorizations=NO_AUTH,
        quantization=BF16,
    )
    with run.failure_guard():
        tok = AutoTokenizer.from_pretrained(model["path"], local_files_only=True)
        gen_results = []
        for conc, new_tokens in BENCH_GEN:
            qs = questions[:conc]
            job_items = [
                {
                    "id": q["id"],
                    "prompt": mathd.chat_prompt(tok, q["question"], thinking=True),
                    "seeds": [mathd.seed_of(q["id"], 0)],
                }
                for q in qs
            ]
            job = build_job(
                model["path"],
                job_items,
                {**mathd.SAMPLING_THINKING_EXP8, "ignore_eos": True},
                new_tokens,
                loop_mode="off",
                engine={"max_num_seqs": max(conc, 1), "gpu_memory_utilization": 0.88},
                max_model_len=8192 + 1024,
            )
            s = run_generation(run, f"gen_c{conc}_t{new_tokens}", job)
            gen_results.append({"concurrency": conc, "new_tokens": new_tokens, **s})

        lm = load_text_model(model["path"])
        corpus = tok(
            "\n\n".join(q["solution"] for q in load_items(settings, "math-train")[:400]),
            add_special_tokens=False,
        )["input_ids"]
        pre_results = []
        for length in BENCH_PREFILL:
            ids_t = torch.tensor([corpus[:length]], device=lm.device)
            with torch.inference_mode():
                lm.model(input_ids=ids_t, use_cache=False)  # warm-up (Triton JIT)
                torch.cuda.synchronize()
                t0 = time.monotonic()
                reps = 5
                for _ in range(reps):
                    lm.model(input_ids=ids_t, use_cache=False)
                torch.cuda.synchronize()
                dt = (time.monotonic() - t0) / reps
            pre_results.append(
                {"tokens": length, "seconds_per_pass": round(dt, 4), "tokens_per_s": round(length / dt, 1)}
            )
        results = {
            "experiment": "M2.bench",
            "generation": gen_results,
            "prefill_torch": pre_results,
            "gpu": torch.cuda.get_device_name(0),
        }
        lines = [
            "| concurrency | new tokens | generated tokens/s | generation s | engine init s |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {g['concurrency']} | {g['new_tokens']} | {g['generated_tokens_per_s']} | {g['generation_s']} "
            f"| {g['engine_init_s']} |"
            for g in gen_results
        ]
        lines += ["", "| prefill tokens | s per pass | tokens/s |", "|---|---|---|"]
        lines += [f"| {p['tokens']} | {p['seconds_per_pass']} | {p['tokens_per_s']} |" for p in pre_results]
        write_report(run, "M2 bench: throughput on this machine", results, lines)
        fp = run.finalize()
        bench_dir = settings.data_dir / "bench"
        bench_dir.mkdir(parents=True, exist_ok=True)
        (bench_dir / "latest.json").write_text(
            json.dumps({"run_id": run.run_id, "fingerprint": fp, **results}, indent=2) + "\n",
            encoding="utf-8",
        )
        return run, results
