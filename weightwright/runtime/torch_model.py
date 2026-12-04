"""Torch analysis path: load the Qwen3.5 text model only and run teacher-forced prefill.

The checkpoint is image-text-to-text. Weightwright edits and analyses the language model only, whose weights live
under ``model.language_model.*``. This loader builds ``Qwen3_5ForCausalLM`` from ``text_config`` and
maps ``model.language_model.X`` to ``model.X``. The output head is tied to the embeddings. A model parameter left
unloaded, or a checkpoint tensor outside the vision tower and MTP head that does not load, is an error.

Kernel path: transformers picks, in order, Hugging Face Hub kernels (only if the ``kernels`` package is installed),
the local ``fla`` / ``causal_conv1d`` packages, or a pure-PyTorch fallback. ``kernel_report`` says which one was
picked, so a manifest can record it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TEXT_PREFIX = "model.language_model."


def checkpoint_name(param_name: str) -> str:
    """Model parameter name -> checkpoint tensor name (``model.X`` -> ``model.language_model.X``)."""
    if param_name.startswith("model."):
        return TEXT_PREFIX + param_name[len("model.") :]
    return param_name


def kernel_report() -> dict[str, str]:
    """Which implementation transformers bound for each Gated DeltaNet / conv kernel."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    out = {}
    for name in (
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
        "causal_conv1d_fn",
        "causal_conv1d_update",
    ):
        fn = getattr(mq, name, None)
        impl = None
        for cell in getattr(fn, "__closure__", None) or ():
            v = cell.cell_contents
            if (
                callable(v)
                and getattr(v, "__module__", "")
                and not getattr(v, "__module__", "").startswith("transformers")
            ):
                impl = f"{v.__module__}.{getattr(v, '__name__', '?')}"
                break
        out[name] = impl or "torch fallback (transformers)"
    try:
        import kernels  # noqa: F401

        out["hub_kernels_package"] = "installed (hub kernels may override the above)"
    except ImportError:
        out["hub_kernels_package"] = "not installed"
    return out


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    model_dir: Path
    device: str
    dtype: Any
    load_report: dict[str, Any]


def load_text_model(model_dir: str | Path, device: str = "cuda", dtype: str = "bfloat16") -> LoadedModel:
    import torch
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    model_dir = Path(model_dir)
    torch_dtype = getattr(torch, dtype)
    cfg_json = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = Qwen3_5TextConfig(**cfg_json["text_config"])
    text_cfg.tie_word_embeddings = bool(cfg_json.get("tie_word_embeddings", text_cfg.tie_word_embeddings))
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        str(model_dir),
        config=text_cfg,
        dtype=torch_dtype,
        key_mapping={r"^model\.language_model\.": "model."},
        output_loading_info=True,
        local_files_only=True,
    )
    missing = sorted(info.get("missing_keys", []))
    unexpected = sorted(info.get("unexpected_keys", []))
    mismatched = info.get("mismatched_keys", [])
    allowed_missing = ["lm_head.weight"] if text_cfg.tie_word_embeddings else []
    bad_missing = [k for k in missing if k not in allowed_missing]
    # Everything not loaded must be the vision tower or the MTP head (not part of the text model).
    bad_unexpected = [
        k for k in unexpected if not k.startswith(("model.visual.", "mtp.", "visual.", "model.mtp."))
    ]
    if bad_missing or bad_unexpected or mismatched:
        raise RuntimeError(
            f"text model did not load cleanly: missing={bad_missing[:5]} unexpected={bad_unexpected[:5]} "
            f"mismatched={mismatched[:3]}"
        )
    if (
        text_cfg.tie_word_embeddings
        and model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()
    ):
        raise RuntimeError("lm_head is not tied to the embeddings")
    model.to(device)
    model.eval()
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    dtypes: dict[str, int] = {}
    for _, prm in model.named_parameters():
        dtypes[str(prm.dtype)] = dtypes.get(str(prm.dtype), 0) + 1
    report = {
        "class": type(model).__name__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "tied_lm_head": bool(text_cfg.tie_word_embeddings),
        "not_loaded_from_checkpoint": {"vision_and_mtp_tensors": len(unexpected), "missing": missing},
        "param_dtypes": dtypes,
        "kernels": kernel_report(),
    }
    return LoadedModel(model, tok, model_dir, device, torch_dtype, report)


def teacher_forced_logprobs(
    lm: LoadedModel, input_ids: list[int], start: int, top_k: int = 0
) -> dict[str, Any]:
    """Log-probabilities of ``input_ids[start:]`` given everything before each token.

    Returns ``token_logprobs`` (one per position from ``start``), and with ``top_k`` > 0 the ``top_ids`` and
    ``top_logprobs`` of the predicted distribution at each of those positions.
    """
    import torch

    if not 0 < start < len(input_ids):
        raise ValueError("start must be inside the sequence (and > 0)")
    ids = torch.tensor([input_ids], device=lm.device)
    with torch.inference_mode():
        logits = lm.model(input_ids=ids, use_cache=False).logits[0, start - 1 : -1].float()
        logp = torch.log_softmax(logits, dim=-1)
        targets = ids[0, start:]
        tok_lp = logp.gather(-1, targets[:, None])[:, 0]
        out: dict[str, Any] = {"token_logprobs": tok_lp.cpu().tolist()}
        if top_k:
            v, i = logp.topk(top_k, dim=-1)
            out["top_logprobs"] = v.cpu().tolist()
            out["top_ids"] = i.cpu().tolist()
    return out
