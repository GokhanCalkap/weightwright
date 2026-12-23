"""Score fixed texts under many weight variants of the M6 Llama pair, with forward passes only (development).

Requested by the editor of round ``m6-llama-repair-1`` and approved by the operator (2026-11-10): generating eight
answers per item costs about half an hour per candidate and carries sampling noise, so two candidates cannot show
where in the task vector τ the fine-tune's gain and its damage sit. The probe keeps one model on the GPU, sets
θ = θ_b + scaled τ in memory for each variant (the ``scales`` spec of ``ww merge run``, including ``top`` and
``rows``), and measures how each variant scores texts the editor took from the pilot's dev outputs:

- ``nll``: mean negative log-likelihood per token of ``target``, given the evaluation's own chat prompt for the
  pilot item (``suite.chat_prompt``, mode ``llama32-instruct``) followed by ``prefix``;
- ``eot_nll``: the negative log-likelihood of ``<|eot_id|>`` right after the target (asked per text; with an empty
  target it is the only thing scored, e.g. "does the model end the turn here?");
- ``watch``: mean over the target positions of the summed probability of a list of token ids.

No answer is generated and no accuracy is produced, so a probe does not use the workspace's candidate budget. It does
use the dev items for choosing edits, like every dev evaluation: nothing measured here is a claim. Item ids outside
the pilot's GSM8K half A and IFEval dev are refused, so the held-out items stay closed.

Tokens: the prompt is tokenized alone (the tokenizer adds one BOS, as vLLM does for the evaluation); ``prefix`` +
``target`` are tokenized as one string without special tokens, and a token is scored when it starts at or after the
end of ``prefix``. Variant weights are computed on CPU exactly like ``ww merge run`` (float32, cast to the base's
dtype) and copied to the GPU, so a variant equals the candidate built from the same spec. The model runs in bf16,
like the vLLM evaluation.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from weightwright.errors import WwError

MAX_TOKENS = 1024  # scored tokens per text
TOKEN_BUDGET = 12000  # padded tokens per forward batch
MAX_SEQUENCE = 8192
EOT = "<|eot_id|>"
TASKS = ("gsm8k", "ifeval")
TOKENIZATION = (
    "prompt tokenized alone with the tokenizer's special tokens (one BOS); prefix+target tokenized as one string "
    "without special tokens; a token is scored when its start offset is at or after the end of prefix"
)


@dataclass
class Seq:
    id: str
    set: str
    task: str
    item_id: str
    ids: list[int]
    start: int  # first scored position
    end: int  # one past the last scored target position
    eot: int | None  # position of the appended end-of-turn token
    watch: list[int]
    cut: bool


# ---- inputs -----------------------------------------------------------------------------------------------------
def read_texts(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            missing = [k for k in ("id", "set", "task", "item_id", "target") if k not in r]
            if missing:
                raise WwError(f"{path.name} line {n}: missing {missing}")
            rows.append(r)
    if not rows:
        raise WwError(f"{path} has no texts")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise WwError(f"{path.name}: text ids are not unique")
    return rows


def read_variants(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise WwError(f"{path.name} must be a non-empty list of {{'name', 'spec'}}")
    for i, v in enumerate(data):
        if not isinstance(v, dict) or "name" not in v or not isinstance(v.get("spec"), dict):
            raise WwError(f"{path.name} entry {i}: needs 'name' and 'spec' (other keys are ignored)")
    names = [v["name"] for v in data]
    if len(set(names)) != len(names):
        raise WwError(f"{path.name}: variant names are not unique")
    return data


def prepare(
    tok: Any,
    rows: list[dict],
    prompt_of: Callable[[dict], str],
    *,
    max_tokens: int = MAX_TOKENS,
    eot_token: str = EOT,
) -> list[Seq]:
    """Token sequences and scored positions for the texts. ``prompt_of(row)`` returns the chat prompt string."""
    eot_id = None
    out = []
    for r in rows:
        prefix, target = str(r.get("prefix") or ""), str(r["target"])
        p_ids = list(tok(prompt_of(r)).input_ids)
        enc = tok(prefix + target, add_special_tokens=False, return_offsets_mapping=True)
        t_ids = list(enc.input_ids)
        first = next((i for i, (s, _) in enumerate(enc.offset_mapping) if s >= len(prefix)), None)
        if first is None and not target and r.get("eot"):
            first = len(t_ids)  # an empty target with eot: only the end-of-turn token is scored
        if first is None or not p_ids:
            raise WwError(f"text {r['id']}: nothing to score (empty target without eot, or empty prompt)")
        cut = len(t_ids) - first > max_tokens
        if cut:
            t_ids = t_ids[: first + max_tokens]
        ids = p_ids + t_ids
        start, end = len(p_ids) + first, len(ids)
        eot = None
        if r.get("eot") and not cut:
            if eot_id is None:
                eot_id = tok.convert_tokens_to_ids(eot_token)
                if not isinstance(eot_id, int) or eot_id < 0 or eot_id == getattr(tok, "unk_token_id", None):
                    raise WwError(f"the tokenizer has no {eot_token} token")
            ids = [*ids, eot_id]
            eot = end
        if len(ids) > MAX_SEQUENCE:
            raise WwError(f"text {r['id']}: {len(ids)} tokens with its prompt (limit {MAX_SEQUENCE})")
        watch = r.get("watch") or []
        if any(isinstance(w, bool) or not isinstance(w, int) or w < 0 for w in watch):
            raise WwError(f"text {r['id']}: 'watch' must be a list of token ids")
        out.append(
            Seq(
                str(r["id"]),
                str(r["set"]),
                str(r["task"]),
                str(r["item_id"]),
                ids,
                start,
                end,
                eot,
                watch,
                cut,
            )
        )
    return out


# ---- weights ----------------------------------------------------------------------------------------------------
class VariantWeights:
    """Rewrites the parameters of a model loaded from the base checkpoint to θ_b + scaled τ, touching only tensors
    whose plan differs from what the model currently holds."""

    def __init__(
        self,
        base_dir: str | Path,
        ft_dir: str | Path,
        model: Any,
        *,
        allow_extra_vocab_rows: bool = True,
        chunk_elems: int = 1 << 24,
    ):
        from weightwright.merge.checkpoint import CheckpointReader
        from weightwright.merge.pair import plan_pair

        self.base, self.ft = CheckpointReader(base_dir), CheckpointReader(ft_dir)
        plan = plan_pair(self.base, self.ft)
        plan.check(False, allow_extra_vocab_rows)
        self.keys = sorted(plan.shared)
        self.base_rows = {k: br for k, br, _ in plan.extra_vocab_rows}
        self.n_layers = self.base.num_layers
        self.shapes = {k: self.base.tensors[k].shape for k in self.keys}
        self.chunk_elems = chunk_elems
        params = dict(model.named_parameters(remove_duplicate=False))
        embed = model.get_input_embeddings().weight
        self.param: dict[str, Any] = {}
        for k in self.keys:
            name = self.base.tensors[k].name
            p = params.get(name)
            if p is None:
                p = params.get(name.replace("model.language_model.", "model.", 1))
            if p is None:
                raise WwError(f"the loaded model has no parameter for checkpoint tensor {name}")
            if tuple(p.shape) != tuple(self.shapes[k]):
                raise WwError(f"{name}: model shape {tuple(p.shape)} != checkpoint {self.shapes[k]}")
            if k == "head:weight" and p is embed:  # stored twice, tied in the model: the embedding decides
                continue
            self.param[k] = p
        self.keys = [k for k in self.keys if k in self.param]
        covered = {id(p) for p in self.param.values()}
        left = [n for n, p in params.items() if id(p) not in covered]
        if left:
            raise WwError(f"model parameters without a shared checkpoint tensor: {left[:5]}")
        self.state: dict[str, tuple] = {k: (0.0, None, None) for k in self.keys}  # the model holds the base
        self._projectors: dict[tuple[str, int], Any] = {}
        self._row_ids: dict[tuple[int, ...], Any] = {}

    def check(self, method: Any) -> dict:
        return method.coverage(self.keys, self.n_layers, self.shapes)

    def apply(self, method: Any) -> dict[str, Any]:
        import torch

        from weightwright.merge.fine import merge_tensor, top_projector

        t0 = time.monotonic()
        changed, fine = 0, {}
        for k in self.keys:
            p = self.param[k]
            plan = method.plan(k, p.ndim)
            if plan == self.state[k]:
                continue
            alpha, top, rows = plan
            wb, wf = self.base.get(k), self.ft.get(k)
            if k in self.base_rows:
                wf = wf[: self.base_rows[k]]
            proj = None
            if top is not None:
                proj = self._projectors.get((k, top[0]))
                if proj is None:
                    proj = self._projectors[(k, top[0])] = top_projector(wb, wf, top[0], self.chunk_elems)
            rows_t = None
            if rows is not None:
                t = self._row_ids.get(rows[0])
                if t is None:
                    t = self._row_ids[rows[0]] = torch.tensor(rows[0], dtype=torch.long)
                rows_t = (t, rows[1])
            new, info = merge_tensor(
                wb, wf, alpha, top=top, rows=rows_t, projector=proj, chunk_elems=self.chunk_elems
            )
            with torch.no_grad():
                p.copy_(new)
            del new, wb, wf
            self.state[k] = plan
            changed += 1
            if info is not None:
                fine[k] = info
        return {"changed_tensors": changed, "seconds": round(time.monotonic() - t0, 2), "fine": fine}


# ---- scoring ----------------------------------------------------------------------------------------------------
def batches(seqs: list[Seq], token_budget: int) -> list[list[int]]:
    """Indices grouped longest first, so that batch size × longest sequence stays within ``token_budget``."""
    order = sorted(range(len(seqs)), key=lambda i: (-len(seqs[i].ids), i))
    out: list[list[int]] = []
    cur: list[int] = []
    longest = 0
    for i in order:
        n = len(seqs[i].ids)
        if cur and (len(cur) + 1) * max(longest, n) > token_budget:
            out.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n)
    if cur:
        out.append(cur)
    return out


def score(
    model: Any,
    seqs: list[Seq],
    *,
    token_budget: int = TOKEN_BUDGET,
    pos_chunk: int = 256,
    head: Callable[[Any], Any] | None = None,
) -> list[dict]:
    """Per text: mean NLL of the scored tokens, NLL of the end-of-turn token, mean watch probability. ``head`` maps
    hidden states to logits (default: the model's output embeddings)."""
    import torch

    device = next(model.parameters()).device
    body, head = model.base_model, head or model.get_output_embeddings()
    out: list[dict | None] = [None] * len(seqs)
    with torch.inference_mode():
        for batch in batches(seqs, token_budget):
            longest = max(len(seqs[i].ids) for i in batch)
            ids = torch.zeros(len(batch), longest, dtype=torch.long)
            mask = torch.zeros(len(batch), longest, dtype=torch.long)
            for b, i in enumerate(batch):
                n = len(seqs[i].ids)
                ids[b, :n] = torch.tensor(seqs[i].ids)
                mask[b, :n] = 1
            ids, mask = ids.to(device), mask.to(device)
            hidden = body(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            for b, i in enumerate(batch):
                s = seqs[i]
                pos = list(range(s.start, s.end)) + ([s.eot] if s.eot is not None else [])
                targets = ids[b, pos]
                watch = torch.tensor(s.watch, dtype=torch.long, device=device) if s.watch else None
                lp_parts, w_parts = [], []
                for c in range(0, len(pos), pos_chunk):
                    at = torch.tensor([p - 1 for p in pos[c : c + pos_chunk]], device=device)
                    logp = torch.log_softmax(head(hidden[b, at]).float(), dim=-1)
                    lp_parts.append(logp.gather(-1, targets[c : c + pos_chunk, None])[:, 0])
                    if watch is not None:
                        w_parts.append(logp[:, watch].exp().sum(-1))
                lp = torch.cat(lp_parts).cpu().double()
                n_t = s.end - s.start
                has_watch = watch is not None and n_t > 0
                out[i] = {
                    "n_tokens": n_t,
                    "nll": float(-lp[:n_t].mean()) if n_t else None,
                    "eot_nll": float(-lp[n_t]) if s.eot is not None else None,
                    "watch": float(torch.cat(w_parts)[:n_t].cpu().double().mean()) if has_watch else None,
                }
            del hidden
    return out  # type: ignore[return-value]


def aggregate(seqs: list[Seq], per: list[dict]) -> dict[str, dict[str, Any]]:
    """Per set: counts and means over texts (each text counts once, whatever its length)."""
    sets: dict[str, dict[str, list]] = {}
    for s, r in zip(seqs, per, strict=True):
        d = sets.setdefault(s.set, {"nll": [], "eot": [], "watch": [], "tokens": []})
        d["tokens"].append(r["n_tokens"])
        if r["nll"] is not None:
            d["nll"].append(r["nll"])
        if r["eot_nll"] is not None:
            d["eot"].append(r["eot_nll"])
        if r["watch"] is not None:
            d["watch"].append(r["watch"])

    def mean(x: list[float]) -> float | None:
        return sum(x) / len(x) if x else None

    return {
        name: {
            "n_texts": len(d["tokens"]),
            "n_tokens": sum(d["tokens"]),
            "n_nll": len(d["nll"]),
            "mean_nll": mean(d["nll"]),
            "n_eot": len(d["eot"]),
            "mean_eot_nll": mean(d["eot"]),
            "n_watch": len(d["watch"]),
            "mean_watch": mean(d["watch"]),
        }
        for name, d in sorted(sets.items())
    }


# ---- run --------------------------------------------------------------------------------------------------------
def load_causal_lm(path: str | Path, device: str = "cuda", dtype: str = "bfloat16") -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=getattr(torch, dtype), local_files_only=True
    )
    model.to(device).eval()
    if model.get_output_embeddings().weight is not model.get_input_embeddings().weight:
        raise WwError("the output head is not tied to the embeddings; the probe expects a tied model")
    return model


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def run_probe(
    settings: Any,
    *,
    workspace: str | Path,
    texts: str | Path,
    variants: str | Path,
    out: str | Path,
    max_tokens: int = MAX_TOKENS,
    token_budget: int = TOKEN_BUDGET,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run every variant over every text; writes ``out`` (and ``<out stem>.partial.json`` after each variant)."""
    from weightwright.bench import tasks as suite
    from weightwright.campaign.state import gpu_lock
    from weightwright.experiments import m6_llama as ml
    from weightwright.experiments.common import model_section
    from weightwright.merge.methods import Scales
    from weightwright.provenance.environment import tool_info
    from weightwright.provenance.events import utc_now
    from weightwright.provenance.hashing import sha256_file
    from weightwright.repair.candidate import read_workspace
    from weightwright.sysinfo import GpuSampler

    texts, variants, out = Path(texts), Path(variants), Path(out)
    if out.exists():
        raise WwError(f"{out} already exists", fix="each probe writes a new file (use a new name)")
    ws = read_workspace(workspace)
    rows, var_list = read_texts(texts), read_variants(variants)
    bad = sorted({str(r["task"]) for r in rows} - set(TASKS))
    if bad:
        raise WwError(f"unknown tasks {bad}", fix=f"choose from {list(TASKS)}")
    all_items = ml.pilot_items(settings)
    items = {t: {it["id"]: it for it in all_items[t]} for t in TASKS}
    closed = [r["id"] for r in rows if r["item_id"] not in items[r["task"]]]
    if closed:
        raise WwError(
            f"{len(closed)} texts name items outside the pilot's dev items (first: {closed[0]})",
            fix="only GSM8K test half A and IFEval dev may be used; the other items are held out",
        )
    methods = [Scales.from_spec(v["spec"], base_dir=variants.parent) for v in var_list]
    base, ft = model_section(settings, ml.BASE), model_section(settings, ml.FINE_TUNE)
    mode = suite.get_mode(ml.MODE)
    tok = ml._tokenizer(base["path"])
    seqs = prepare(
        tok,
        rows,
        lambda r: suite.chat_prompt(tok, suite.get_task(r["task"]), items[r["task"]][r["item_id"]], mode),
        max_tokens=max_tokens,
    )
    total_tokens = sum(len(s.ids) for s in seqs)
    partial = out.with_name(out.stem + ".partial.json")
    result: dict[str, Any] = {
        "kind": "m6-llama-probe",
        "note": "development measurement on dev items (forward passes only); not evidence, not a claim",
        "complete": False,
        "created_at": utc_now(),
        "tool": tool_info(),
        "workspace": ws["id"],
        "inputs": {
            "texts": {"path": str(texts), "sha256": sha256_file(texts), "n": len(rows)},
            "variants": {"path": str(variants), "sha256": sha256_file(variants), "n": len(var_list)},
        },
        "models": {
            "base": {k: base[k] for k in ("id", "repo_id", "revision", "path")},
            "fine_tune": {k: ft[k] for k in ("id", "repo_id", "revision", "path")},
        },
        "settings": {
            "mode": ml.MODE,
            "max_tokens": max_tokens,
            "token_budget": token_budget,
            "dtype": "bfloat16",
            "tokenization": TOKENIZATION,
            "per_text_order": "the arrays in variants[i].per_text follow the order of 'texts'",
        },
        "texts": [
            {
                "id": s.id,
                "set": s.set,
                "task": s.task,
                "item_id": s.item_id,
                "n_tokens": s.end - s.start,
                "n_sequence_tokens": len(s.ids),
                "cut": s.cut,
                "eot": s.eot is not None,
            }
            for s in seqs
        ],
        "total_sequence_tokens": total_tokens,
        "variants": [],
    }
    with gpu_lock(settings, f"m6-llama-probe {out}"):
        t_load = time.monotonic()
        model = load_causal_lm(base["path"], device)
        weights = VariantWeights(base["path"], ft["path"], model)
        for v, m in zip(var_list, methods, strict=True):
            try:
                weights.check(m)
            except WwError as exc:
                raise WwError(f"variant {v['name']}: {exc}") from exc
        _say(
            f"probe: {len(seqs)} texts, {total_tokens} tokens per variant, {len(var_list)} variants; "
            f"model loaded in {time.monotonic() - t_load:.0f} s"
        )
        t_all = time.monotonic()
        with GpuSampler(out.with_name(out.stem + ".gpu.jsonl")) as sampler:
            for n, (v, m) in enumerate(zip(var_list, methods, strict=True), 1):
                w = weights.apply(m)
                t0 = time.monotonic()
                per = score(model, seqs, token_budget=token_budget)
                secs = round(time.monotonic() - t0, 2)
                result["variants"].append(
                    {
                        "name": v["name"],
                        "spec": m.params(),
                        "changed_tensors": w["changed_tensors"],
                        "weights_seconds": w["seconds"],
                        "scoring_seconds": secs,
                        "fine": w["fine"],
                        "sets": aggregate(seqs, per),
                        "per_text": {k: [r[k] for r in per] for k in ("nll", "eot_nll", "watch")},
                    }
                )
                _write_json(partial, result)
                _say(
                    f"variant {n}/{len(var_list)} {v['name']}: {w['changed_tensors']} tensors in "
                    f"{w['seconds']:.1f} s, scoring {secs:.1f} s"
                )
            result["telemetry"] = sampler.summary()
        n = len(var_list)
        result["seconds"] = round(time.monotonic() - t_all, 1)
        result["seconds_per_variant"] = round(result["seconds"] / n, 2)
        result["tokens_per_second"] = round(
            total_tokens * n / max(1e-9, sum(x["scoring_seconds"] for x in result["variants"])), 1
        )
        result["complete"] = True
        _write_json(out, result)
        partial.unlink(missing_ok=True)
    return result
