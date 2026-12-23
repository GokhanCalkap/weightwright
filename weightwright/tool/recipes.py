"""Edit recipes: which share of the fine-tune's change each tensor keeps.

``theta = theta_base + lambda * (theta_fine_tune - theta_base)`` per tensor. A recipe file is JSON, either the bare
rule::

    {"default": 0.0, "rules": [{"match": "mlp\\\\.", "layers": [12, 13], "alpha": 1.0, "note": "why"}]}

or an object that holds it under ``rule`` and may name the two parents (``base``, ``fine_tune``) with their weight
hashes. The ``recipe.json`` of a published model and the ``weightwright.json`` record of any edited model have that
form, so both can be applied again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from weightwright.errors import WwError
from weightwright.merge.checkpoint import CheckpointReader
from weightwright.merge.methods import Scales
from weightwright.merge.pair import PairPlan


@dataclass
class Recipe:
    scales: Scales
    name: str = "recipe"
    parents: dict[str, dict] = field(default_factory=dict)  # "base" / "fine_tune", when the file names them
    output_sha256: dict[str, str] = field(
        default_factory=dict
    )  # expected weight files, when the file lists them

    @property
    def rule(self) -> dict:
        return self.scales.params()


def wise_ft(alpha: float) -> Recipe:
    """The plain merge: the same scale for every tensor (WiSE-FT, Wortsman et al. 2022)."""
    return Recipe(Scales.from_spec({"default": alpha}), f"wise-ft-{alpha:g}")


def from_rule(rule: dict, name: str = "recipe", base_dir: Path | None = None) -> Recipe:
    try:
        return Recipe(Scales.from_spec(rule, base_dir=base_dir), name)
    except (TypeError, ValueError, AttributeError) as exc:
        raise WwError(f"recipe {name} is not valid: {exc}", fix="see docs/recipes.md") from exc


def load_recipe(source: str | Path | dict | Recipe) -> Recipe:
    if isinstance(source, Recipe):
        return source
    if isinstance(source, dict):
        data, name, folder = source, str(source.get("name", "recipe")), None
    else:
        path = Path(source)
        if not path.is_file():
            raise WwError(f"no recipe file at {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise WwError(f"{path} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise WwError(f"{path}: a recipe is a JSON object", fix="see docs/recipes.md")
        name, folder = str(data.get("name", path.stem)), path.parent
    r = from_rule(data.get("rule", data), name, folder)
    r.parents = {k: data[k] for k in ("base", "fine_tune") if isinstance(data.get(k), dict)}
    r.output_sha256 = dict(data.get("output_weight_sha256") or {})
    return r


def parent_ref(recipe: Recipe, which: str) -> str | None:
    """``owner/name@revision`` of a parent the recipe names."""
    p = recipe.parents.get(which, {})
    return f"{p['repo_id']}@{p['revision']}" if p.get("repo_id") and p.get("revision") else p.get("repo_id")


def check_recipe(recipe: Recipe, plan: PairPlan, base: CheckpointReader) -> dict:
    """Every rule must take at least one tensor. Returns the scale of each shared tensor."""
    try:
        recipe.scales.coverage(plan.shared, base.num_layers, {k: base.tensors[k].shape for k in plan.shared})
    except WwError as exc:
        raise WwError(
            f"recipe {recipe.name}: {exc.message}",
            fix="check 'match' and 'layers' against the tensor names in `weightwright compare --out DIR`",
        ) from exc
    scale = {
        k: recipe.scales.plan(k, len(base.tensors[k].shape))[0] if not is_fine(recipe, k, base) else "split"
        for k in plan.shared
    }
    pair = ("head:weight", "text:embed_tokens.weight")
    if base.tie_word_embeddings and all(k in scale for k in pair) and scale[pair[0]] != scale[pair[1]]:
        raise WwError(
            f"recipe {recipe.name}: the embeddings and lm_head are one tied tensor but get different scales",
            fix="give text:embed_tokens and head:weight the same alpha",
        )
    return scale


def is_fine(recipe: Recipe, key: str, base: CheckpointReader) -> bool:
    _, top, rows = recipe.scales.plan(key, len(base.tensors[key].shape))
    return top is not None or rows is not None
