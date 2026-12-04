"""Where candidates come from (the experiment's arms).

- **editor**: an edit program written by the editor (``candidate_from_program``).
- **blind**: random low-rank perturbations of the editable weight matrices (chosen with probability proportional
  to their weight count), each sized so that its KL from the current version on a few drift texts hits a target
  drawn log-uniform from ``blind_kl`` (RESEARCH §14.2: a fixed size range relative to sigma1 either changes nothing
  or breaks the model, depending on the tensor). No information about the task is used. Selection uses the same
  screening, halving, commit rule and guard as the editor arm.
- **closedform**: an automatic pipeline with no reasoning: total-effect attribution on the reference solutions of
  failed discovery items, then for each top-ranked component the error-weighted direction it writes
  (``dla_weighted_direction``), removed from everything the component writes (``ablation_intent``, assisted mode).

``run_auto`` runs a whole blind or closed-form campaign: rounds until the stopping rule, then close.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from weightwright.campaign.candidates import program_header
from weightwright.campaign.data import reference_text
from weightwright.campaign.session import Session
from weightwright.campaign.state import Campaign, gpu_lock
from weightwright.campaign.steps import (
    Evaluator,
    close_campaign,
    discovery_answers,
    new_candidate,
    round_discovery_items,
    start_round,
    validate_round,
)
from weightwright.campaign.versions import _shard_map, checkpoint_tensor_names, realize, tensors_at
from weightwright.domains.pack import GSM8K_NO_THINKING
from weightwright.edits.patch import Intent, Patch
from weightwright.edits.program import declared, run_program
from weightwright.edits.rules import frozen_rule
from weightwright.errors import WwError
from weightwright.lab.scoring import ablation_intent, dla_weighted_direction, score_components_total


def _screener(c: Campaign, sess: Session, r: int):
    drift = sess.drift_texts()
    proxy = sess.reference_texts(round_discovery_items(c, r), GSM8K_NO_THINKING)

    def screen(diffs):
        return sess.screen(diffs, drift, proxy)

    return screen


# ---- editor -----------------------------------------------------------------------------------------------------
def candidate_from_program(c: Campaign, program_path: str) -> dict[str, Any]:
    src = Path(program_path).read_text(encoding="utf-8")
    header = program_header(src)
    reads, artifacts = declared(src)
    st = c.require_open()
    rnd = c.current_round(st)
    names = set(checkpoint_tensor_names(c.base_dir))
    unknown = [n for n in reads if n not in names]
    if unknown:
        raise WwError(f"READS names unknown tensors: {unknown[:5]}", fix="use checkpoint tensor names")
    weights = tensors_at(c.stack, c.base_dir, st["version"], reads)
    patch = run_program(src, weights, artifacts_dir=c.run.path / "artifacts")
    header["reads"], header["artifacts"] = (
        reads,
        artifacts,
    )  # the report shows which diagnosis outputs it used
    sess = Session(c)
    try:
        return new_candidate(
            c, patch, {**header, "source": "editor program"}, src, _screener(c, sess, rnd["index"])
        )
    finally:
        tokens = sess.meter.tokens
        sess.close()
        c.charge_prefill("screening", tokens, "candidate screening")


# ---- blind search -------------------------------------------------------------------------------------------------
def editable_matrix_sizes(base_dir: str | Path) -> dict[str, int]:
    """2-D weight matrices of the text model's layers that the scope defaults leave editable, with their weight
    counts."""
    base_dir = Path(base_dir)
    out = {}
    smap = _shard_map(base_dir)
    for name in sorted(smap):
        if not (name.startswith("model.language_model.layers.") and name.endswith(".weight")):
            continue
        if frozen_rule(name):
            continue
        with safe_open(str(base_dir / smap[name]), framework="pt") as f:
            shape = f.get_slice(name).get_shape()
        if len(shape) == 2 and min(shape) > 1:
            out[name] = int(shape[0]) * int(shape[1])
    return out


def editable_matrices(base_dir: str | Path) -> list[str]:
    return list(editable_matrix_sizes(base_dir))


def _int_seed(*parts: Any) -> int:
    return int(hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()[:16], 16)


def _blind_intent(name: str, u: torch.Tensor, v: torch.Tensor, size: float) -> Intent:
    """Rank-k perturbation with all k singular values equal to ``size`` (u, v have orthonormal columns)."""
    if u.dim() == 1:
        return Intent(name, "rank1", {"u": u, "v": v, "scale": torch.tensor(size)})
    return Intent(name, "lowrank", {"U": u * size, "V": v})


def blind_patch(
    c: Campaign,
    sizes: dict[str, int],
    seed: str,
    r: int,
    attempt: int,
    kl_fn: Callable[[list[Any]], float],
) -> tuple[Patch, dict[str, Any]]:
    """One blind candidate. The matrix, direction and target KL depend only on (arm seed, round, attempt); the
    size is then found by bisection on log(size) so that ``kl_fn`` (KL from the current version on a few drift
    texts) is as close as it gets to the target. No task signal is used."""
    cfg = c.config
    version = c.state()["version"]
    rng = random.Random(_int_seed("blind", seed, r, attempt))
    names = list(sizes)
    weights = [sizes[n] for n in names] if cfg.blind_choice == "size" else None
    name = rng.choices(names, weights=weights)[0]
    klo, khi = cfg.blind_kl
    target = math.exp(rng.uniform(math.log(klo), math.log(khi)))
    w = tensors_at(c.stack, c.base_dir, version, [name])[name].float()
    sigma1 = float(torch.linalg.matrix_norm(w, ord=2))
    g = torch.Generator().manual_seed(_int_seed("blind-vectors", seed, r, attempt) % (2**63))
    k = cfg.blind_rank
    out_dim, in_dim = w.shape
    if k == 1:
        u = torch.randn(out_dim, generator=g)
        v = torch.randn(in_dim, generator=g)
        u, v = u / u.norm(), v / v.norm()
    else:
        u = torch.linalg.qr(torch.randn(out_dim, k, generator=g)).Q
        v = torch.linalg.qr(torch.randn(in_dim, k, generator=g)).Q

    tried: list[tuple[float, float]] = []  # (relative size, KL)

    def kl_at(s: float) -> float:
        try:
            diffs = realize(c.stack, c.base_dir, version, Patch([_blind_intent(name, u, v, s * sigma1)]))
        except WwError:  # below BF16 resolution: no change at this size
            kl = 0.0
        else:
            kl = kl_fn(diffs)
            if not math.isfinite(kl):  # a broken model (overflow): treat as too large
                kl = math.inf
        tried.append((s, kl))
        return kl

    lo, hi = cfg.blind_scale
    if kl_at(hi) <= target:
        s = hi  # even the largest size stays under the target
    else:
        for _ in range(cfg.blind_calib_steps):
            mid = math.sqrt(lo * hi)
            if kl_at(mid) < target:
                lo = mid
            else:
                hi = mid
        s, _kl = min(tried, key=lambda x: abs(math.log(max(x[1], 1e-12) / target)))
    kl_reached = dict(tried)[s]
    meta = {
        "name": f"blind-r{r}-a{attempt}",
        "mode": "blind",
        "rationale": f"blind search: random rank-{k} perturbation of {name} (chosen {cfg.blind_choice}-weighted) "
        f"with all singular values {s:.4g} x sigma1 ({sigma1:.4g}), sized to a target KL of {target:.4g} "
        f"(reached {kl_reached:.4g} on {cfg.blind_calib_texts} drift texts); arm seed {seed!r}, round {r}, "
        f"attempt {attempt}",
        "lifted": {},
        "source": "blind search",
        "blind": {
            "tensor": name,
            "relative_size": s,
            "sigma1": sigma1,
            "rank": k,
            "target_kl": target,
            "calib_kl": kl_reached,
            "calib_steps": len(tried),
            "reached_max_size": s == cfg.blind_scale[1],
        },
    }
    return Patch([_blind_intent(name, u, v, s * sigma1)]), meta


def _calibration_texts(drift: list[Any], n: int) -> list[Any]:
    """n texts spread evenly over the drift list (it holds GSM8K texts, then MATH texts)."""
    if n >= len(drift):
        return list(drift)
    return [drift[(i * len(drift)) // n] for i in range(n)]


def propose_blind(c: Campaign) -> None:
    seed = c.info["seed"]
    sizes = editable_matrix_sizes(c.base_dir)
    st = c.state()
    rnd = c.current_round(st)
    cfg = c.config
    sess = Session(c)
    try:
        screen = _screener(c, sess, rnd["index"])
        calib = _calibration_texts(sess.drift_texts(), cfg.blind_calib_texts)

        def kl_fn(diffs):
            return sess.kl_to_current(diffs, calib)

        while True:
            rnd = c.current_round()
            if len(rnd["candidates"]) >= cfg.max_candidates or rnd["screened"] >= cfg.max_screened:
                break
            patch, meta = blind_patch(c, sizes, seed, rnd["index"], rnd["screened"] + 1, kl_fn)
            new_candidate(c, patch, meta, None, screen)
    finally:
        tokens = sess.meter.tokens
        sess.close()
        c.charge_prefill("screening", tokens, "blind proposals")


# ---- closed form --------------------------------------------------------------------------------------------------
def propose_closedform(c: Campaign) -> None:
    cfg = c.config
    rnd = c.current_round()
    r = rnd["index"]
    items = {it["id"]: it for it in round_discovery_items(c, r)}
    answers = discovery_answers(c, r)
    sess = Session(c, limit=c.prefill_left())
    try:
        failed = [
            iid
            for iid, rows in sorted(answers.items())
            if sum(bool(x["correct"]) for x in rows) <= len(rows) // 2
        ]
        texts = [
            sess.tf(GSM8K_NO_THINKING, items[i]["question"], reference_text(items[i]), i)
            for i in failed[: cfg.closedform_texts]
        ]
        if not texts:
            raise WwError("no failed discovery items this round")
        table = score_components_total(sess.model, texts, keep_outputs_for=cfg.max_screened)
    finally:
        diag_tokens = sess.meter.tokens
        c.charge_prefill("diagnosis", diag_tokens, "closed-form attribution")
    sess.meter.limit = None
    start = sess.meter.tokens
    try:
        screen = _screener(c, sess, r)
        ranked = [row for row in table.rows if row["component"] in table.critical_outputs]
        while True:
            rnd = c.current_round()
            a = rnd["screened"]
            if len(rnd["candidates"]) >= cfg.max_candidates or a >= cfg.max_screened or a >= len(ranked):
                break
            row = ranked[a]
            comp = row["component"]
            d = dla_weighted_direction(table.critical_outputs[comp], table.critical_grads)["direction"]
            intent = ablation_intent(sess.model, sess.weights, comp, d)
            intent = Intent(intent.tensor, intent.kind, {k: v.cpu() for k, v in intent.data.items()})
            meta = {
                "name": f"closedform-r{r}-{comp}",
                "mode": "assisted",
                "rationale": f"closed-form pipeline: {comp} ranks {row['rank']} by total-effect attribution "
                f"(score {row['score']:.3g}, SE {row['se']:.3g}) on {len(texts)} reference solutions of failed "
                "discovery items; remove its error-weighted output direction from everything it writes",
                "lifted": {},
                "source": "closed-form pipeline",
            }
            new_candidate(c, Patch([intent]), meta, None, screen)
    finally:
        tokens = sess.meter.tokens - start
        sess.close()
        c.charge_prefill("screening", tokens, "closed-form screening")


# ---- automatic campaigns ------------------------------------------------------------------------------------------
def run_auto(c: Campaign, ev: Evaluator) -> dict[str, Any]:
    if c.arm not in ("blind", "closedform"):
        raise WwError("only the blind and closedform arms run automatically")
    propose = propose_blind if c.arm == "blind" else propose_closedform
    with gpu_lock(c.settings, f"campaign auto {c.run.run_id}"):
        while c.state()["status"] == "open":
            st = c.state()
            if not st["rounds"] or st["rounds"][-1]["status"] in ("done", "discovery"):
                start_round(c, ev)
            rnd = c.current_round(require_open=False)
            if rnd["status"] == "open":
                propose(c)
            validate_round(c, ev)
        return close_campaign(c, transcript=None, note=f"automatic {c.arm} arm; no editor transcript")
