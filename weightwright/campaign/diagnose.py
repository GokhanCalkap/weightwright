"""Diagnosis tools of a campaign round (step R4): compact ranked tables with effect sizes, never raw tensors,
plus artifacts (directions) that edit programs can read. All prefill is counted against the round's budget.

- ``components``: total-effect attribution (``lab.scoring.score_components_total``) at the critical tokens of
  correct texts the student finds unlikely: the dataset reference solutions of items it fails
  (``source="reference"``), or its own correct answers on items it sometimes fails (``source="self"``,
  self-contrast without the fluency confound).
- ``contrast``: per component, the mean output over the student's correct answers minus its wrong answers on the
  same items (diff-in-means), with a z-score over items.
- ``analyze``: runs the editor's own analysis script with the model at the current version (prefill only).
"""

from __future__ import annotations

import json
import math
import traceback
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from weightwright.campaign.data import reference_text
from weightwright.campaign.session import BudgetExceeded, Session
from weightwright.campaign.state import Campaign
from weightwright.campaign.steps import discovery_answers, round_discovery_items
from weightwright.domains.pack import GSM8K_NO_THINKING
from weightwright.errors import WwError
from weightwright.lab.capture import capture, component_weight_for
from weightwright.lab.scoring import TFText, dla_weighted_direction, recover_direction, score_components_total

MAX_RESULT_CHARS = 20_000


def _save_artifact(c: Campaign, name: str, tensors: dict[str, torch.Tensor], meta: dict[str, str]) -> str:
    rel = f"artifacts/{name}.safetensors"
    path = c.run.path / rel
    if path.exists():
        raise WwError(f"artifact {name} already exists", fix="use a new name")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.detach().float().cpu().contiguous() for k, v in tensors.items()}, str(path), metadata=meta
    )
    c.run.record_file(rel)
    return f"{name}.safetensors"


def _texts_for(sess: Session, c: Campaign, r: int, source: str, max_texts: int) -> list[TFText]:
    cfg = c.config
    items = {it["id"]: it for it in round_discovery_items(c, r)}
    answers = discovery_answers(c, r)
    texts: list[TFText] = []
    for iid, rows in sorted(answers.items(), key=lambda kv: (sum(x["correct"] for x in kv[1]), kv[0])):
        k = sum(bool(x["correct"]) for x in rows)
        it = items[iid]
        if source == "reference" and k <= len(rows) // 2:
            texts.append(sess.tf(GSM8K_NO_THINKING, it["question"], reference_text(it), iid))
        elif source == "self" and 0 < k < len(rows):
            ok = [x for x in rows if x["correct"] and x["n_tokens"] <= cfg.max_prefill_answer_tokens]
            if ok:
                best = min(ok, key=lambda x: x["n_tokens"])
                texts.append(sess.tf(GSM8K_NO_THINKING, it["question"], best["text"], iid))
        if len(texts) >= max_texts:
            break
    if not texts:
        raise WwError(f"no texts for source {source!r} in this round")
    return texts


def components(c: Campaign, source: str = "reference", max_texts: int = 32, top: int = 12) -> dict[str, Any]:
    if source not in ("reference", "self"):
        raise WwError("source must be 'reference' or 'self'")
    rnd = c.current_round()
    r = rnd["index"]
    sess = Session(c, limit=c.prefill_left())
    try:
        texts = _texts_for(sess, c, r, source, max_texts)
        table = score_components_total(sess.model, texts, keep_outputs_for=5)
    finally:
        tokens = sess.meter.tokens
        sess.close()
        c.charge_prefill("diagnosis", tokens, f"components/{source}")
    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, str] = {}
    for comp, outs in table.critical_outputs.items():
        tensors[f"{comp}.svd_direction"] = recover_direction(outs)["direction"]
        if table.critical_grads is not None:
            tensors[f"{comp}.dla_direction"] = dla_weighted_direction(outs, table.critical_grads)["direction"]
        meta[comp] = component_weight_for(sess.model, comp)
    n = sum(1 for p in (c.run.path / "artifacts").glob(f"r{r}-components-*")) + 1
    art = _save_artifact(c, f"r{r}-components-{source}-{n}", tensors, meta) if tensors else None
    out = {
        "round": r,
        "source": source,
        "texts": table.n_texts,
        "critical_positions": table.n_critical,
        "scored_tokens": table.n_scored,
        "prefill_tokens": tokens,
        "how_to_read": table.how_to_read,
        "artifact": art,
        "artifact_keys": "<component>.svd_direction and <component>.dla_direction (unit vectors in the "
        "residual stream, for the 5 top components); metadata maps component -> the weight it writes through",
        "top": table.rows[:top],
        "all": table.rows,
    }
    rel = f"diagnosis/r{r}-components-{source}-{n}.json"
    c.run.write_json(rel, out)
    out["saved"] = rel
    return out


@torch.no_grad()
def contrast(c: Campaign, max_items: int = 32, per_side: int = 2, top: int = 12) -> dict[str, Any]:
    rnd = c.current_round()
    r = rnd["index"]
    cfg = c.config
    items = {it["id"]: it for it in round_discovery_items(c, r)}
    answers = discovery_answers(c, r)
    sess = Session(c, limit=c.prefill_left())
    diffs: dict[str, list[torch.Tensor]] = {}
    used = 0
    try:
        for iid, rows in sorted(answers.items()):
            ok = [x for x in rows if x["correct"] and x["n_tokens"] <= cfg.max_prefill_answer_tokens][
                :per_side
            ]
            bad = [x for x in rows if not x["correct"] and x["n_tokens"] <= cfg.max_prefill_answer_tokens][
                :per_side
            ]
            if not ok or not bad:
                continue
            means: dict[str, list[list[torch.Tensor]]] = {}
            for side, group in ((0, ok), (1, bad)):
                for x in group:
                    t = sess.tf(GSM8K_NO_THINKING, items[iid]["question"], x["text"], iid)
                    cap = capture(sess.model, t.token_ids)
                    for name, o in {**cap.outputs, "final_resid": cap.final_resid}.items():
                        m = o[t.start - 1 : -1].float().mean(0).cpu()
                        means.setdefault(name, [[], []])[side].append(m)
            for name, (a, b) in means.items():
                diffs.setdefault(name, []).append(torch.stack(a).mean(0) - torch.stack(b).mean(0))
            used += 1
            if used >= max_items:
                break
    finally:
        tokens = sess.meter.tokens
        model = sess.model
        sess.close()
        c.charge_prefill("diagnosis", tokens, "contrast")
    if used < 2:
        raise WwError("fewer than 2 items have both a correct and a wrong answer this round")
    rows, tensors, meta = [], {}, {}
    for name, ds in diffs.items():
        dmat = torch.stack(ds)
        mean = dmat.mean(0)
        unit = mean / mean.norm()
        proj = dmat @ unit
        se = float(proj.std(unbiased=True)) / math.sqrt(len(ds))
        rows.append(
            {
                "component": name,
                "diff_norm": float(mean.norm()),
                "z": float(proj.mean()) / se if se > 0 else None,
                "items": len(ds),
            }
        )
        tensors[f"{name}.correct_minus_wrong"] = mean
        if name != "final_resid":
            meta[name] = component_weight_for(model, name)
    rows.sort(key=lambda x: -(x["z"] or 0))
    n = sum(1 for _ in (c.run.path / "artifacts").glob(f"r{r}-contrast-*")) + 1
    art = _save_artifact(c, f"r{r}-contrast-{n}", tensors, meta)
    out = {
        "round": r,
        "items": used,
        "prefill_tokens": tokens,
        "how_to_read": "per component: the mean output over answer tokens on correct answers minus wrong answers "
        "of the same items (diff-in-means). z = mean projection of the per-item differences on that direction / "
        "SE over items. A consistent difference (large z) is a candidate direction to amplify or suppress; it "
        "can also reflect answer length or topic, not reasoning.",
        "artifact": art,
        "artifact_keys": "<component>.correct_minus_wrong (not normalized), for every component and final_resid",
        "top": rows[:top],
        "all": rows,
    }
    rel = f"diagnosis/r{r}-contrast-{n}.json"
    c.run.write_json(rel, out)
    out["saved"] = rel
    return out


# ---- the editor's own analysis scripts ---------------------------------------------------------------------------
class AnalysisAPI:
    """What an analysis script gets (``def analyze(api): ... return {...}``)."""

    def __init__(self, c: Campaign, sess: Session, r: int, name: str):
        from weightwright.lab import capture as capture_mod
        from weightwright.lab import scoring

        self._c, self._r, self._name = c, r, name
        self.model = sess.model
        self.device = next(sess.model.parameters()).device
        self.tokenizer = sess.tok
        self.weights = sess.weights  # checkpoint-name view; read only
        self.version = sess.live.at
        self.round = r
        self.lab = {"scoring": scoring, "capture": capture_mod}
        self._sess = sess
        self._saved: list[str] = []

    def discovery(self) -> list[dict[str, Any]]:
        """Round discovery items: question, reference answer and text, and the student's answers with grades."""
        items = {it["id"]: it for it in round_discovery_items(self._c, self._r)}
        out = []
        for iid, rows in sorted(discovery_answers(self._c, self._r).items()):
            it = items[iid]
            out.append(
                {
                    "id": iid,
                    "question": it["question"],
                    "answer": it["answer"],
                    "reference_text": reference_text(it),
                    "attempts": [
                        {k: x[k] for k in ("slot", "text", "correct", "cut", "n_tokens", "pred")}
                        for x in rows
                    ],
                }
            )
        return out

    def tf(self, question: str, completion: str, id: str = "") -> TFText:
        """Chat prompt (thinking off) + completion as token ids, with the index where the completion starts."""
        return self._sess.tf(GSM8K_NO_THINKING, question, completion, id)

    def save_artifact(self, name: str, tensors: dict[str, torch.Tensor], meta: dict[str, str] | None = None):
        full = f"r{self._r}-{self._name}-{name}"
        art = _save_artifact(self._c, full, tensors, meta or {})
        self._saved.append(art)
        return art

    @property
    def tokens_used(self) -> int:
        return self._sess.meter.tokens


def _fingerprint(model: Any) -> float:
    with torch.no_grad():
        return float(sum(p.detach().float().sum().double() for p in model.parameters()))


def analyze(c: Campaign, script_path: str) -> dict[str, Any]:
    src = Path(script_path).read_text(encoding="utf-8")
    rnd = c.current_round()
    r = rnd["index"]
    n = rnd.get("analyses", 0) + 1
    name = f"a{n}"
    rel = f"analysis/r{r}-{name}"
    c.run.write_text(f"{rel}/script.py", src)
    sess = Session(c, limit=c.prefill_left())
    api = AnalysisAPI(c, sess, r, name)
    before = _fingerprint(sess.model)
    gen = sess.model.generate

    def no_generate(*_a, **_k):
        raise WwError("generation is not allowed in analysis scripts", fix="use teacher-forced prefill only")

    sess.model.generate = no_generate
    error = None
    result: Any = None
    try:
        scope: dict[str, Any] = {"__name__": "ww_analysis", "torch": torch}
        exec(compile(src, "analysis.py", "exec"), scope)
        if "analyze" not in scope:
            raise WwError("the script must define `def analyze(api):`")
        result = scope["analyze"](api)
        json.dumps(result, default=str)
    except BudgetExceeded as exc:
        error = exc.message
    except WwError as exc:
        error = exc.message
    except Exception:
        error = traceback.format_exc()[-4000:]
    finally:
        sess.model.generate = gen
        tokens = sess.meter.tokens
        changed = abs(_fingerprint(sess.model) - before) > 0
        sess.close()
        c.charge_prefill("diagnosis", tokens, f"analysis {rel}")
    st = c.state()
    st["rounds"][-1]["analyses"] = n
    c.save_state(st)
    if changed:
        c.run.log("analysis_changed_weights", script=rel)
        error = (error or "") + " The script changed model weights in memory; results are not trusted."
    text = json.dumps(result, default=str, indent=1)
    out = {
        "round": r,
        "script": f"{rel}/script.py",
        "prefill_tokens": tokens,
        "artifacts": api._saved,
        "error": error,
        "result": result if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + " …(truncated)",
    }
    c.run.write_json(f"{rel}/result.json", {**out, "result": result})
    return out
