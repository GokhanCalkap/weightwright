"""Tiny random models of many architectures, as folders on disk, for the tests of the ``weightwright`` command."""

from __future__ import annotations

from pathlib import Path

SIZES = {
    "vocab_size": 24,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}
GEMMA = {"head_dim": 8, "query_pre_attn_scalar": 8}
ARCHITECTURES = {
    "llama": {},
    "mistral": {},
    "qwen2": {},
    "qwen3": {"head_dim": 8},
    "qwen3_5_text": {
        "layer_types": ["linear_attention", "linear_attention", "full_attention"],
        "head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
    },
    "gemma": {"head_dim": 8},
    "gemma2": GEMMA,
    "gemma3_text": GEMMA,
    "phi3": {},
    "olmo2": {},
    "olmo3": {},
    "granite": {"logits_scaling": 2.0},
    "smollm3": {},
    "starcoder2": {},
}


def make_pair(folder: Path, model_type: str = "llama", dtype: str = "float32", **extra) -> tuple[Path, Path]:
    """A random base and a slightly changed copy, saved like any Hugging Face model."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    from weightwright.tool.demo import _tokenizer

    cfg = AutoConfig.for_model(model_type, **{**SIZES, **ARCHITECTURES.get(model_type, {}), **extra})
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).to(getattr(torch, dtype)).eval()
    for name in ("base", "fine-tune"):
        model.save_pretrained(folder / name)
        _tokenizer().save_pretrained(folder / name)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.1 * torch.randn_like(p))
    return folder / "base", folder / "fine-tune"
