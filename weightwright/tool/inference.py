"""Load a model with transformers, answer tasks, and set recipes in memory. Runs on CPU, Apple GPU or CUDA."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from weightwright.errors import WwError
from weightwright.tool.tasks import Task

DTYPES = ("auto", "float32", "bfloat16", "float16")


@dataclass(frozen=True)
class Generation:
    """How answers are made. One greedy answer per task by default, which needs no seed."""

    max_new_tokens: int = 256
    samples: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    batch_size: int = 8

    def __post_init__(self):
        if self.samples > 1 and self.temperature <= 0:
            raise WwError("more than one sample per task needs --temperature above 0")
        if min(self.max_new_tokens, self.samples, self.batch_size) < 1:
            raise WwError("max-new-tokens, samples and batch-size must be at least 1")


def pick_device(device: str = "auto") -> str:
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_tokenizer(folder: str | Path) -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
    except Exception as exc:
        raise WwError(f"could not load the tokenizer in {folder}: {exc}") from exc


def load_model(folder: str | Path, device: str = "auto", dtype: str = "auto") -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    device = pick_device(device)
    if dtype not in DTYPES:
        raise WwError(f"dtype must be one of {DTYPES}")
    kind = getattr(torch, dtype) if dtype != "auto" else torch.float32 if device == "cpu" else torch.bfloat16
    try:
        model = AutoModelForCausalLM.from_pretrained(str(folder), dtype=kind, local_files_only=True)
        return model.to(device).eval()
    except (torch.OutOfMemoryError, MemoryError) as exc:
        raise WwError(
            f"not enough memory on {device} for {folder}", fix="try --dtype bfloat16 or --device cpu"
        ) from exc
    except (ValueError, KeyError, OSError) as exc:
        raise WwError(f"transformers could not load {folder}: {exc}") from exc


def prompt_text(tok: Any, task: Task) -> str:
    """The prompt as a string that the tokenizer turns into the right ids, with at most one start token."""
    msgs = [dict(m) for m in task.messages]
    if not getattr(tok, "chat_template", None):
        return "\n".join(str(m["content"]) for m in msgs)
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    bos = tok.bos_token
    if bos and text.startswith(bos) and list(tok("").input_ids)[:1] == [tok.bos_token_id]:
        text = text[len(bos) :]
    return text


def _stop_ids(model: Any, tok: Any) -> list[int]:
    ids = model.generation_config.eos_token_id
    ids = [] if ids is None else [ids] if isinstance(ids, int) else list(ids)
    return sorted({*ids, *([] if tok.eos_token_id is None else [tok.eos_token_id])})


def generate(
    model: Any,
    tok: Any,
    tasks: list[Task],
    how: Generation,
    progress: Callable[[int, int], None] | None = None,
) -> list[dict]:
    """One row per task and sample: ``id, sample, text, finished``. Same tasks and settings give the same batches and
    seeds for every model, so differences between models are paired."""
    import torch

    stop = _stop_ids(model, tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (stop[0] if stop else 0)
    ids = [list(tok(prompt_text(tok, t)).input_ids) for t in tasks]
    order = sorted(range(len(tasks)), key=lambda i: (-len(ids[i]), i))
    rows: dict[tuple[int, int], dict] = {}
    sampling = (
        {"do_sample": True, "temperature": how.temperature, "top_p": how.top_p, "top_k": 0}
        if how.temperature > 0
        else {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    )
    device = next(model.parameters()).device
    for k in range(how.samples):
        for s in range(0, len(order), how.batch_size):
            batch = order[s : s + how.batch_size]
            longest = max(len(ids[i]) for i in batch)
            x = torch.tensor([[pad] * (longest - len(ids[i])) + ids[i] for i in batch], device=device)
            mask = torch.tensor(
                [[0] * (longest - len(ids[i])) + [1] * len(ids[i]) for i in batch], device=device
            )
            digest = hashlib.sha256(f"{how.seed}:{k}:{s}".encode()).hexdigest()
            torch.manual_seed(int(digest[:12], 16))
            with torch.inference_mode():
                out = model.generate(
                    input_ids=x,
                    attention_mask=mask,
                    max_new_tokens=how.max_new_tokens,
                    pad_token_id=pad,
                    eos_token_id=stop or None,
                    **sampling,
                )
            for i, new in zip(batch, out[:, longest:].tolist(), strict=True):
                end = next((n for n, t in enumerate(new) if t in stop), None)
                text = tok.decode(new if end is None else new[:end], skip_special_tokens=True)
                rows[(i, k)] = {
                    "id": tasks[i].id,
                    "set": tasks[i].set,
                    "sample": k,
                    "text": text,
                    "finished": end is not None,
                }
            if progress:
                progress(len(rows), len(tasks) * how.samples)
    return [rows[key] for key in sorted(rows)]


class PairInMemory:
    """The base model in memory, with a recipe applied to it on demand. Equal to the model ``apply`` would write."""

    def __init__(self, base: Path, fine_tune: Path, device: str = "auto", dtype: str = "auto"):
        from weightwright.repair.probe import VariantWeights

        self.tok = load_tokenizer(base)
        self.model = load_model(base, device, dtype)
        self.weights = VariantWeights(base, fine_tune, self.model)
        self.head = self._output_layer()

    def use(self, scales: Any) -> None:
        self.weights.apply(scales)

    def _output_layer(self) -> Callable[[Any], Any]:
        """Hidden states to logits, checked against the model's own forward pass."""
        import torch

        layer = self.model.get_output_embeddings()
        cap = getattr(self.model.config, "final_logit_softcapping", None)
        scale = getattr(self.model.config, "logits_scaling", None)

        def head(h):
            x = layer(h)
            x = x / scale if scale else x
            return torch.tanh(x / cap) * cap if cap else x

        x = torch.tensor([[1, 2, 3, 4]], device=next(self.model.parameters()).device)
        with torch.inference_mode():
            want = self.model(input_ids=x, use_cache=False).logits.float()
            got = head(self.model.base_model(input_ids=x, use_cache=False).last_hidden_state).float()
        if not torch.allclose(want, got, rtol=1e-2, atol=1e-2):
            raise WwError(
                f"the probe does not know how {self.model.config.model_type} computes its output scores",
                fix="use `weightwright evaluate` on models written by `weightwright apply` instead",
            )
        return head

    def score(self, texts: list[Any], token_budget: int) -> list[dict]:
        from weightwright.repair.probe import score

        return score(self.model, texts, token_budget=token_budget, head=self.head)
