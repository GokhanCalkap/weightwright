"""Activation capture for Qwen3.5 text models.

Components are named ``L07.mixer`` (the layer's Gated DeltaNet or attention output, before it is added to the
residual stream) and ``L07.mlp`` (the MLP output). ``capture`` runs one forward pass and returns, per component,
its output for every position of the sequence, plus the final-norm input (the last residual stream).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def component_modules(model: Any) -> dict[str, torch.nn.Module]:
    out: dict[str, torch.nn.Module] = {}
    for i, layer in enumerate(model.model.layers):
        mixer = getattr(layer, "linear_attn", None)
        if mixer is None:
            mixer = layer.self_attn
        out[f"L{i:02d}.mixer"] = mixer
        out[f"L{i:02d}.mlp"] = layer.mlp
    return out


def component_weight_for(model: Any, component: str) -> str:
    layer = int(component[1:3])
    kind = component.split(".", 1)[1]
    base = f"model.language_model.layers.{layer}"
    if kind == "mlp":
        return f"{base}.mlp.down_proj.weight"
    if getattr(model.model.layers[layer], "linear_attn", None) is not None:
        return f"{base}.linear_attn.out_proj.weight"
    return f"{base}.self_attn.o_proj.weight"


@dataclass
class Capture:
    logits: torch.Tensor  # [seq, vocab] float32
    outputs: dict[str, torch.Tensor]  # component -> [seq, hidden] (model dtype, on device)
    final_resid: torch.Tensor  # [seq, hidden] input of the final norm
    mlp_inputs: dict[int, torch.Tensor]  # layer -> [seq, intermediate] input of down_proj (if requested)


def capture(model: Any, input_ids: list[int], mlp_input_layers: tuple[int, ...] = ()) -> Capture:
    device = next(model.parameters()).device
    mods = component_modules(model)
    outputs: dict[str, torch.Tensor] = {}
    mlp_in: dict[int, torch.Tensor] = {}
    final: dict[str, torch.Tensor] = {}
    hooks = []

    def out_hook(name: str):
        def fn(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            outputs[name] = t[0].detach()

        return fn

    for name, m in mods.items():
        hooks.append(m.register_forward_hook(out_hook(name)))
    for li in mlp_input_layers:

        def pre(_m, inp, li=li):
            mlp_in[li] = inp[0][0].detach()

        hooks.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(pre))

    def norm_pre(_m, inp):
        final["h"] = inp[0][0].detach()

    hooks.append(model.model.norm.register_forward_pre_hook(norm_pre))
    try:
        with torch.inference_mode():
            logits = (
                model(input_ids=torch.tensor([input_ids], device=device), use_cache=False).logits[0].float()
            )
    finally:
        for h in hooks:
            h.remove()
    return Capture(logits=logits, outputs=outputs, final_resid=final["h"], mlp_inputs=mlp_in)
