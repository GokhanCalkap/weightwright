"""``demo``: a tiny base model, a damaged fine-tune of it and a task file, offline.

The models are toys (4 blocks, about 0.4 million weights) that follow two commands on lists of letters. The base copies
well and has seen too few examples to reverse. The fine-tune was trained on reversing only: it reverses well and has
forgotten how to copy. Their weights are in ``demo_pair.safetensors``, so that everyone sees the same results. They were
made by the training code below, with settings chosen so that both effects show; ``--train`` runs it again. The pair
demonstrates every step of the tool and says nothing about how well the method works on real models.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path

from weightwright.errors import WwError

LETTERS = "abcdefghijklmnop"
WORDS = ["<pad>", "<s>", "</s>", "<unk>", "=>", "copy", "reverse", *LETTERS]
LENGTH = 5
TEMPLATE = "{{ bos_token }}{% for m in messages %} {{ m['content'] }}{% endfor %} =>"
SPLITS = {"dev": 60, "test": 200}
BASE_STEPS, BASE_REVERSE_SHARE, FT_STEPS = 300, 0.05, 150
LEARNING_RATE = 3e-3
WEIGHTS = Path(__file__).with_name("demo_pair.safetensors")


def _example(rng: random.Random, command: str) -> tuple[str, str]:
    letters = [rng.choice(LETTERS) for _ in range(LENGTH)]
    reply = letters if command == "copy" else letters[::-1]
    return f"{command} {' '.join(letters)}", " ".join(reply)


def _tasks(rng: random.Random) -> list[dict]:
    rows, seen = [], set()
    for split, n in SPLITS.items():
        for kind, command in (("gain", "reverse"), ("keep", "copy")):
            while sum(r["set"] == kind and r["split"] == split for r in rows) < n:
                prompt, answer = _example(rng, command)
                if prompt not in seen:
                    seen.add(prompt)
                    i = f"{command}-{split}-{sum(r['set'] == kind and r['split'] == split for r in rows) + 1}"
                    rows.append({"id": i, "set": kind, "split": split, "prompt": prompt, "answer": answer,
                                 "grader": "exact"})  # fmt: skip
    return rows


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )
    fast.chat_template = TEMPLATE
    return fast


def _train(model, tok, reverse_share: float, steps: int, seed: int, held_out: set[str]) -> None:
    import torch

    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LEARNING_RATE, total_steps=steps)
    model.train()
    for _ in range(steps):
        x, y = [], []
        while len(x) < 128:
            prompt, reply = _example(rng, "reverse" if rng.random() < reverse_share else "copy")
            if prompt in held_out:
                continue
            p = tok(f"<s> {prompt} =>", add_special_tokens=False).input_ids
            r = tok(f"{reply} </s>", add_special_tokens=False).input_ids
            x.append(p + r)
            y.append([-100] * len(p) + r)
        loss = model(input_ids=torch.tensor(x), labels=torch.tensor(y)).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
    model.eval()


def _new_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(WORDS),
            hidden_size=96,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            tie_word_embeddings=True,
        )
    )


def demo(
    out: str | Path, *, train: bool = False, seed: int = 0, progress: Callable[[str], None] | None = None
) -> dict:
    """Write ``base/``, ``fine-tune/`` and ``tasks.jsonl`` to the new folder ``out``. ``train``: make new models with
    ``seed`` instead of using the stored ones; the result then differs between machines and PyTorch versions."""
    import torch
    from safetensors.torch import load_file

    folder = Path(out)
    if folder.exists():
        raise WwError(f"{folder} already exists", fix="choose a new folder")
    say = progress or (lambda _: None)
    tok = _tokenizer()
    tasks = _tasks(random.Random(seed))
    held_out = {t["prompt"] for t in tasks}
    torch.manual_seed(seed)
    model = _new_model().to(torch.bfloat16)
    stored = {} if train else load_file(WEIGHTS)
    if train:
        model = model.float()
    folder.mkdir(parents=True)
    for name, text, share, steps, extra in (
        (
            "base",
            "training a tiny base model (learns to copy, cannot reverse yet)",
            BASE_REVERSE_SHARE,
            BASE_STEPS,
            1,
        ),
        (
            "fine-tune",
            "fine-tuning it on reversing only (learns to reverse, forgets to copy)",
            1.0,
            FT_STEPS,
            2,
        ),
    ):
        if train:
            say(text)
            _train(model, tok, share, steps, seed + extra, held_out)
        else:
            weights = {k.partition("/")[2]: v for k, v in stored.items() if k.startswith(name + "/")}
            model.load_state_dict({**weights, "lm_head.weight": weights["model.embed_tokens.weight"]})
        model.save_pretrained(folder / name)
        tok.save_pretrained(folder / name)
    (folder / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8")
    return {
        "path": str(folder),
        "base": str(folder / "base"),
        "fine_tune": str(folder / "fine-tune"),
        "tasks": str(folder / "tasks.jsonl"),
        "weights": sum(p.numel() for p in model.parameters()),
    }
