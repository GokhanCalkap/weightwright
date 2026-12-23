"""``evaluate``: answers of several models on the same tasks, graded, with paired differences and repair shares."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from weightwright.errors import WwError
from weightwright.tool.inference import Generation, generate, load_model, load_tokenizer
from weightwright.tool.models import open_model, tokenizer_notes
from weightwright.tool.tasks import SETS, Task, grade, load_tasks

DRAWS = 10_000
LEVEL = 0.95


def item_scores(tasks: list[Task], rows: list[dict]) -> dict[str, float]:
    """Mean grade over the samples of each task."""
    got: dict[str, list[bool]] = {t.id: [] for t in tasks}
    for r in rows:
        got[r["id"]].append(r["correct"])
    return {k: sum(v) / len(v) for k, v in got.items()}


def paired_difference(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict:
    """Mean of ``a - b`` with a bootstrap interval over the tasks."""
    d = a - b
    idx = np.random.default_rng(seed).integers(0, len(d), size=(DRAWS, len(d)))
    lo, hi = np.quantile(d[idx].mean(axis=1), [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
    return {"difference": float(d.mean()), "low": float(lo), "high": float(hi)}


def compare_scores(tasks: list[Task], scores: dict[str, dict[str, float]], seed: int = 0) -> dict:
    """Accuracy per set, differences to the first two models (base, fine-tune), and how much of the gain a model kept
    and of the damage it recovered. A share is None when the fine-tune has no clear gain (or damage) to compare with."""
    names = list(scores)
    ids = {s: [t.id for t in tasks if t.set == s] for s in SETS}
    arr = {m: {s: np.array([scores[m][i] for i in ids[s]]) for s in SETS if ids[s]} for m in names}
    out: dict[str, Any] = {"tasks": {s: len(ids[s]) for s in SETS}, "models": {}}
    base, ft = names[0], names[1] if len(names) > 1 else None
    clear = {}
    if ft:
        for s, sign in (("gain", 1), ("keep", -1)):
            if ids[s]:
                d = paired_difference(arr[ft][s], arr[base][s], seed)
                clear[s] = (d["low"] if sign > 0 else -d["high"]) > 0
        out["clear_gain"], out["clear_damage"] = clear.get("gain"), clear.get("keep")
    for m in names:
        e: dict[str, Any] = {"accuracy": {s: float(a.mean()) for s, a in arr[m].items()}}
        if m != base:
            e["minus_base"] = {s: paired_difference(a, arr[base][s], seed) for s, a in arr[m].items()}
        if ft and m not in (base, ft):
            e["minus_fine_tune"] = {s: paired_difference(a, arr[ft][s], seed) for s, a in arr[m].items()}
            acc = {n: {s: float(a.mean()) for s, a in arr[n].items()} for n in (base, ft, m)}
            e["gain_kept"] = e["damage_recovered"] = None
            if clear.get("gain"):
                e["gain_kept"] = (acc[m]["gain"] - acc[base]["gain"]) / (acc[ft]["gain"] - acc[base]["gain"])
            if clear.get("keep"):
                e["damage_recovered"] = (acc[m]["keep"] - acc[ft]["keep"]) / (
                    acc[base]["keep"] - acc[ft]["keep"]
                )
        out["models"][m] = e
    return out


def report_table(result: dict) -> str:
    """The results as a Markdown table."""

    def pct(x: float | None) -> str:
        return "-" if x is None else f"{100 * x:.1f}"

    lines = ["| model | gain tasks | keep tasks | gain kept | damage recovered |", "|---|---|---|---|---|"]
    for m, e in result["models"].items():
        a = e["accuracy"]
        shares = [e.get("gain_kept"), e.get("damage_recovered")]
        cells = [
            pct(a.get("gain")),
            pct(a.get("keep")),
            *(f"{pct(x)} %" if x is not None else "-" for x in shares),
        ]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _model_name(ref: Any, taken: dict) -> tuple[str, Any]:
    if isinstance(ref, tuple):
        name, ref = ref
    elif isinstance(ref, str) and "=" in ref and not Path(ref).exists():
        name, _, ref = ref.partition("=")
    else:
        name = Path(str(ref).partition("@")[0]).name
    if name in taken or not name.replace("-", "").replace("_", "").replace(".", "").isalnum():
        raise WwError(f"model name {name!r} is used twice or not usable", fix="name the models: NAME=FOLDER")
    return name, ref


def evaluate(
    models: list[Any],
    tasks: Any,
    out: str | Path | None = None,
    *,
    split: str | None = None,
    generation: Generation | None = None,
    device: str = "auto",
    dtype: str = "auto",
    graders: dict[str, Any] | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict:
    """Answer and grade the tasks with every model: base first, fine-tune second, then edited models. A model is a
    folder, a Hugging Face id, ``"name=folder"`` or ``(name, folder)``. All models get the base's prompt format."""
    if not models:
        raise WwError("evaluate needs at least one model")
    how = generation or Generation()
    items = load_tasks(tasks, split, graders)
    folder = None if out is None else Path(out)
    if folder is not None and folder.exists():
        raise WwError(f"{folder} already exists", fix="choose a new folder")
    named: dict[str, Any] = {}
    for ref in models:
        name, ref = _model_name(ref, named)
        named[name] = open_model(ref)[0]
    first = next(iter(named.values()))
    notes = sorted({f"{n}: {x}" for n, m in named.items() for x in tokenizer_notes(first, m)})
    tok = load_tokenizer(first.path)
    answers, scores = {}, {}
    for name, m in named.items():
        model = load_model(m.path, device, dtype)
        used = str(next(model.parameters()).device.type)
        rows = generate(model, tok, items, how, progress and (lambda d, n, name=name: progress(name, d, n)))
        del model
        _free(used)
        by_id = {t.id: t for t in items}
        for r in rows:
            r["correct"] = grade(by_id[r["id"]], r["text"], graders)
        answers[name], scores[name] = rows, item_scores(items, rows)
    result = {
        **compare_scores(items, scores),
        "split": split,
        "generation": how.__dict__,
        "device": used,
        "unfinished": {n: sum(not r["finished"] for r in rows) for n, rows in answers.items()},
        "notes": notes,
    }
    if folder is not None:
        (folder / "answers").mkdir(parents=True)
        for name, rows in answers.items():
            text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            (folder / "answers" / f"{name}.jsonl").write_text(text, encoding="utf-8")
        (folder / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        (folder / "report.md").write_text(report_table(result) + "\n", encoding="utf-8")
    return result


def _free(device: str) -> None:
    import gc

    import torch

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
