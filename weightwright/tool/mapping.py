"""``probe``: which components of the fine-tune's change carry its gain, and which carry its damage?

One model stays in memory. Each component (the MLPs or the attention of a few neighbouring blocks, the tensors outside
the blocks) is switched to the fine-tune alone while the rest stays at the base, and fixed reference replies are scored
with forward passes: how likely are they under these weights? No reply is generated, so one component costs seconds.

- ``gain``: on ``gain`` tasks, the share of the fine-tune's improvement this component brings alone.
- ``damage``: on ``keep`` tasks, the share of the fine-tune's loss this component brings alone.

Shares of components need not add up to one: the effects interact. The probe locates; only ``evaluate`` measures.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from weightwright.errors import WwError
from weightwright.merge.pair import plan_pair
from weightwright.tool.inference import PairInMemory, prompt_text
from weightwright.tool.models import open_pair
from weightwright.tool.recipes import Recipe, check_recipe, from_rule, load_recipe, wise_ft
from weightwright.tool.tasks import Task, load_tasks

PARTS = {"mlp": r"mlp\.", "attention": r"attn\."}
OUTSIDE = r"^(?!text:layers\.)"
ALPHAS = (0.1, 0.3, 0.5, 0.7)
MIN_GAP = 1e-3  # nats per token


def components(blocks: int, groups: int) -> list[dict]:
    """Neighbouring blocks in ``groups`` windows, split into MLP and attention, plus everything outside the blocks."""
    groups = max(1, min(groups, blocks))
    edges = [round(i * blocks / groups) for i in range(groups + 1)]
    out = []
    for a, b in itertools.pairwise(edges):
        label = f"{a}-{b - 1}" if b - a > 1 else str(a)
        out += [
            {"name": f"{part} {label}", "match": rx, "layers": list(range(a, b))}
            for part, rx in PARTS.items()
        ]
    return [*out, {"name": "outside blocks", "match": OUTSIDE}]


def component_recipe(parts: list[dict], alpha: float = 1.0, name: str | None = None) -> Recipe:
    """The base plus ``alpha`` times the fine-tune's change in these components."""
    rules = [
        {"match": p["match"], "alpha": alpha} | ({"layers": p["layers"]} if "layers" in p else {})
        for p in parts
    ]
    return from_rule({"default": 0.0, "rules": rules}, name or " + ".join(p["name"] for p in parts))


def reference_texts(tasks: list[Task], answers: str | Path | None) -> tuple[list[tuple[Task, str]], int]:
    """What the probe scores for each task: its ``target``; else a correct saved reply of the model that is right on
    that set (``answers``: an output folder of ``evaluate`` with base and fine-tune first: the fine-tune's for ``gain``,
    the base's for ``keep``); else the plain ``answer`` when the grader accepts it as a whole reply."""
    saved: dict[str, dict[str, str]] = {}
    if answers is not None:
        folder = Path(answers)
        try:
            names = list(json.loads((folder / "results.json").read_text(encoding="utf-8"))["models"])
        except (OSError, ValueError, KeyError) as exc:
            raise WwError(f"{folder} is not an output folder of `weightwright evaluate`") from exc
        if len(names) < 2:
            raise WwError(f"{folder} needs answers of the base and the fine-tune")
        for s, name in (("keep", names[0]), ("gain", names[1])):
            saved[s] = {}
            for line in (folder / "answers" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r["set"] == s and r["correct"] and r["finished"]:
                    saved[s].setdefault(r["id"], r["text"])
    out, skipped = [], 0
    for t in tasks:
        text = t.target or saved.get(t.set, {}).get(t.id)
        if text is None and answers is None and t.grader in ("contains", "exact", "number", "boxed"):
            text = f"\\boxed{{{t.answer}}}" if t.grader == "boxed" else t.answer
        if text:
            out.append((t, text))
        else:
            skipped += 1
    for s in ("gain", "keep"):
        if not any(t.set == s for t, _ in out):
            raise WwError(
                f"the probe has no reference reply for any {s!r} task",
                fix="add 'target' to the tasks, or run `weightwright evaluate BASE FINE_TUNE --out DIR` and pass "
                "--answers DIR",
            )
    return out, skipped


class Prober:
    """Scores recipes on fixed reference replies, as shares of the fine-tune's gain and damage."""

    def __init__(self, base: Any, fine_tune: Any, texts: list[tuple[Task, str]], *, device="auto", dtype="auto",
                 token_budget: int = 8192, max_tokens: int = 1024):  # fmt: skip
        from weightwright.repair.probe import prepare

        self.b, self.rb, self.f, self.rf = open_pair(base, fine_tune)
        self.pair = plan_pair(self.rb, self.rf)
        self.pair.check(False, True)
        self.mem = PairInMemory(self.b.path, self.f.path, device, dtype)
        self.token_budget = token_budget
        tok = self.mem.tok
        prompts = {t.id: prompt_text(tok, t) for t, _ in texts}
        rows = [
            {
                "id": t.id,
                "set": t.set,
                "task": "",
                "item_id": t.id,
                "target": x,
                "eot": tok.eos_token is not None,
            }
            for t, x in texts
        ]
        self.seqs = prepare(
            tok, rows, lambda r: prompts[r["id"]], max_tokens=max_tokens, eot_token=tok.eos_token or ""
        )
        self.base = self.loss(wise_ft(0.0))
        self.fine_tune = self.loss(wise_ft(1.0))
        self.gap = {
            "gain": self.base["gain"] - self.fine_tune["gain"],
            "keep": self.fine_tune["keep"] - self.base["keep"],
        }
        if self.gap["gain"] < MIN_GAP or self.gap["keep"] < MIN_GAP:
            what = "better on the gain tasks" if self.gap["gain"] < MIN_GAP else "worse on the keep tasks"
            raise WwError(
                f"the fine-tune is not {what} than the base on these reference replies, so there is nothing to locate",
                fix="check with `weightwright evaluate` that the fine-tune has a gain and a damage on your tasks",
            )

    def loss(self, recipe: Recipe) -> dict[str, float]:
        """Mean over tasks of the mean negative log-likelihood per token, end of reply included."""
        self.mem.use(recipe.scales)
        sums: dict[str, list[float]] = {"gain": [], "keep": []}
        for s, r in zip(self.seqs, self.mem.score(self.seqs, self.token_budget), strict=True):
            end = r["eot_nll"]
            n = r["n_tokens"]
            sums[s.set].append(((r["nll"] or 0.0) * n + (end or 0.0)) / (n + (end is not None)))
        return {k: sum(v) / len(v) for k, v in sums.items()}

    def shares(self, recipe: Recipe) -> dict[str, float]:
        check_recipe(recipe, self.pair, self.rb)
        x = self.loss(recipe)
        return {
            "gain": (self.base["gain"] - x["gain"]) / self.gap["gain"],
            "damage": (x["keep"] - self.base["keep"]) / self.gap["keep"],
        }

    def has(self, component: dict) -> bool:
        try:
            check_recipe(component_recipe([component]), self.pair, self.rb)
        except WwError:
            return False
        return True


def probe(
    base: Any,
    fine_tune: Any,
    tasks: Any,
    out: str | Path | None = None,
    *,
    answers: str | Path | None = None,
    groups: int = 7,
    recipes: list[Any] | None = None,
    device: str = "auto",
    dtype: str = "auto",
    graders: dict[str, Any] | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict:
    """Map the fine-tune's gain and damage over the model's components, using the ``dev`` tasks only. ``recipes``: your
    own recipe files to score next to the components. ``out``: a new JSON file."""
    if out is not None and Path(out).exists():
        raise WwError(f"{out} already exists", fix="choose a new file name")
    extra = [load_recipe(r) for r in recipes or []]
    texts, skipped = reference_texts(load_tasks(tasks, "dev", graders), answers)
    p = Prober(base, fine_tune, texts, device=device, dtype=dtype)
    parts = [c for c in components(p.rb.num_layers, groups) if p.has(c)]
    todo = [("component", component_recipe([c]), c) for c in parts]
    todo += [("merge", wise_ft(a), None) for a in ALPHAS] + [("recipe", r, None) for r in extra]
    rows = []
    for n, (kind, recipe, part) in enumerate(todo, 1):
        rows.append({"kind": kind, "name": recipe.name, **p.shares(recipe), "rule": recipe.rule})
        if part:
            rows[-1]["component"] = part
        if progress:
            progress(recipe.name, n, len(todo))
    result = {
        "kind": "weightwright-map",
        "base": p.b.name,
        "fine_tune": p.f.name,
        "blocks": p.rb.num_layers,
        "texts": {s: sum(t.set == s for t, _ in texts) for s in ("gain", "keep")},
        "tasks_without_reference": skipped,
        "loss": {"base": p.base, "fine_tune": p.fine_tune},
        "rows": rows,
        "note": "shares of the fine-tune's gain and damage in log-likelihood on dev tasks; not an accuracy",
    }
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
