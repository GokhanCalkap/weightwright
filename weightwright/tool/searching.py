"""``search``: find a recipe without an LLM.

A fixed, small procedure on the ``dev`` tasks. Nothing is random, so the same input gives the same candidates.

1. Probe every component (``mapping``) and a few plain merges (WiSE-FT).
2. Improve a recipe one component at a time, by the probe: once starting from the base (switch components on, at half or
   full scale), once from the best plain merge (put components back to the base, or at full scale). A change stays if it
   raises the sum of gain kept and damage recovered, each counted up to 100 %.
3. Generate and grade real replies for the best few recipes seen and for the plain merges at 0.3, 0.5 and 0.7.
4. Keep the one with the highest sum measured on those replies.

This search was not part of the published experiment, where an LLM editor chose the edit. The winner was selected on
the ``dev`` tasks, so its ``dev`` numbers are too good: measure it once on ``test`` tasks with ``evaluate``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from weightwright.errors import WwError
from weightwright.tool.evaluation import compare_scores, item_scores, report_table
from weightwright.tool.inference import Generation, generate
from weightwright.tool.mapping import ALPHAS, Prober, component_recipe, components, reference_texts
from weightwright.tool.recipes import Recipe, from_rule, wise_ft
from weightwright.tool.tasks import grade, load_tasks

MERGES = (0.3, 0.5, 0.7)
MIN_STEP = 0.01


def mixed_recipe(default: float, scales: list[tuple[dict, float]], name: str = "edit") -> Recipe:
    """``default`` everywhere except in the given components. Components of one part and scale share a rule."""
    rules: dict[tuple[str, float], dict] = {}
    for c, alpha in scales:
        if alpha != default:
            rule = rules.setdefault((c["match"], alpha), {"match": c["match"], "alpha": alpha})
            if "layers" in c:
                rule["layers"] = sorted({*rule.get("layers", []), *c["layers"]})
    return from_rule({"default": default, "rules": list(rules.values())}, name)


def _capped(kept: float, recovered: float) -> float:
    return min(kept, 1.0) + min(recovered, 1.0)


def search(
    base: Any,
    fine_tune: Any,
    tasks: Any,
    out: str | Path,
    *,
    answers: str | Path | None = None,
    groups: int = 7,
    candidates: int = 3,
    generation: Generation | None = None,
    device: str = "auto",
    dtype: str = "auto",
    graders: dict[str, Any] | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict:
    """Run the search and write ``best.json`` (a recipe for ``apply``), ``search.json`` and ``report.md`` to ``out``."""
    folder = Path(out)
    if folder.exists():
        raise WwError(f"{folder} already exists", fix="choose a new folder")
    items = load_tasks(tasks, "dev", graders)
    how = generation or Generation()
    say = progress or (lambda *_: None)
    texts, _ = reference_texts(items, answers)
    p = Prober(base, fine_tune, texts, device=device, dtype=dtype)
    parts = [c for c in components(p.rb.num_layers, groups) if p.has(c)]
    ranked = []
    for n, c in enumerate(parts, 1):
        ranked.append((p.shares(component_recipe([c])), c))
        say("probing components", n, len(parts))
    ranked.sort(key=lambda x: -(x[0]["gain"] - x[0]["damage"]))
    order = [c for _, c in ranked]

    seen: dict[str, tuple[float, Recipe, dict]] = {}

    def value(r: Recipe) -> float:
        key = json.dumps(r.rule, sort_keys=True)
        if key not in seen:
            s = p.shares(r)
            seen[key] = (_capped(s["gain"], 1 - s["damage"]), r, s)
        return seen[key][0]

    start = max(ALPHAS, key=lambda a: value(mixed_recipe(a, [])))
    for run, (default, options, comps) in enumerate(
        ((0.0, (1.0, 0.5), order), (start, (0.0, 1.0), order[::-1]))
    ):
        now = [default] * len(comps)
        best_value = value(mixed_recipe(default, []))
        for i in range(len(comps)):
            for alpha in options:
                trial = [*now[:i], alpha, *now[i + 1 :]]
                v = value(mixed_recipe(default, list(zip(comps, trial, strict=True))))
                if v > best_value + MIN_STEP:
                    now, best_value = trial, v
            say("probing recipes", run * len(comps) + i + 1, 2 * len(comps))
    tried = sorted((x for x in seen.values() if x[1].rule["rules"]), key=lambda x: -x[0])
    finalists = []
    for n, (_, r, _) in enumerate(tried[:candidates], 1):
        r.name = f"edit-{n}"
        finalists.append(r)
    finalists += [wise_ft(a) for a in MERGES]

    scores: dict[str, dict[str, float]] = {}
    by_id = {t.id: t for t in items}
    todo = [("base", wise_ft(0.0)), ("fine-tune", wise_ft(1.0)), *((r.name, r) for r in finalists)]
    for n, (name, r) in enumerate(todo, 1):
        p.mem.use(r.scales)
        rows = generate(p.mem.model, p.mem.tok, items, how)
        for row in rows:
            row["correct"] = grade(by_id[row["id"]], row["text"], graders)
        scores[name] = item_scores(items, rows)
        say("answering dev tasks", n, len(todo))
    result = compare_scores(items, scores)
    acc = {m: e["accuracy"] for m, e in result["models"].items()}
    gain = acc["fine-tune"]["gain"] - acc["base"]["gain"]
    damage = acc["base"]["keep"] - acc["fine-tune"]["keep"]
    if gain <= 0 or damage <= 0:
        raise WwError(
            f"on the dev tasks the fine-tune's gain is {100 * gain:.1f} points and its damage {100 * damage:.1f}: "
            "there is nothing to repair",
            fix="use tasks on which the fine-tune is better (set gain) and worse (set keep) than the base",
        )
    ranking = sorted(
        (
            (_capped((acc[r.name]["gain"] - acc["base"]["gain"]) / gain,
                     (acc[r.name]["keep"] - acc["fine-tune"]["keep"]) / damage), -i, r)
            for i, r in enumerate(finalists)
        ),
        key=lambda x: (x[0], x[1]),
        reverse=True,
    )  # fmt: skip
    best = ranking[0][2]
    recipe = {
        "name": best.name,
        "note": "chosen by `weightwright search` on dev tasks; measure it on test tasks",
        "rule": best.rule,
        "base": p.b.identity(),
        "fine_tune": p.f.identity(),
    }
    result |= {
        "best": best.name,
        "ranking": [{"name": r.name, "score": s} for s, _, r in ranking],
        "components": [{"name": c["name"], **s} for s, c in ranked],
        "recipes_probed": len(seen),
        "candidates": {r.name: {"probe_score": v, **s, "rule": r.rule} for v, r, s in tried[:candidates]},
        "generation": how.__dict__,
    }
    folder.mkdir(parents=True)
    (folder / "best.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    (folder / "search.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    text = (
        f"# Search result: {best.name}\n\nMeasured on the dev tasks that also selected it.\n\n"
        f"{report_table(result)}\n\n```json\n{json.dumps(best.rule, indent=2)}\n```\n"
    )
    (folder / "report.md").write_text(text, encoding="utf-8")
    return {**result, "recipe": str(folder / "best.json")}
