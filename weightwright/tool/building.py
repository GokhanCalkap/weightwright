"""``plan``, ``apply`` and ``verify``: write the edited model as a normal Hugging Face folder, and check it later."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from weightwright import __version__
from weightwright.errors import WwError
from weightwright.merge.checkpoint import dtype_bytes
from weightwright.merge.pair import plan_pair
from weightwright.merge.writer import _merge_tensor, merge_checkpoints
from weightwright.provenance.hashing import sha256_file
from weightwright.sysinfo import ram_total_bytes
from weightwright.tool.models import Model, open_model, open_pair, total_bytes, weight_files
from weightwright.tool.recipes import Recipe, check_recipe, load_recipe, parent_ref

RECORD = "weightwright.json"
CHUNK = 1 << 24


def _parents(recipe: Recipe, base: Any, fine_tune: Any) -> tuple[Any, Any]:
    out = []
    for given, which in ((base, "base"), (fine_tune, "fine_tune")):
        ref = given or parent_ref(recipe, which)
        if ref is None:
            raise WwError(f"no {which.replace('_', '-')} model given and the recipe does not name one")
        out.append(ref)
    return out[0], out[1]


def _check_inputs(recipe: Recipe, base: Model, fine_tune: Model, strict: bool) -> bool | None:
    """Are these the weights the recipe was made for? None when the recipe does not say."""
    said = [recipe.parents.get(w, {}).get("weight_sha256") for w in ("base", "fine_tune")]
    if not all(said):
        return None
    same = said == [base.weight_sha256(), fine_tune.weight_sha256()]
    if strict and not same:
        raise WwError(
            "the downloaded parents are not the weights this recipe was made for (SHA-256 differs)",
            fix="name both models on the command line to apply the rule to them anyway",
        )
    return same


def plan(
    base: Any,
    fine_tune: Any,
    recipe: Any,
    *,
    allow_drop_ft_only: bool = False,
    allow_extra_vocab_rows: bool = False,
    max_shard_gb: float = 2.0,
) -> dict:
    """What ``apply`` would do, from the file headers only. Nothing is written."""
    r = load_recipe(recipe)
    base, fine_tune = _parents(r, base, fine_tune)
    b, rb, f, rf = open_pair(base, fine_tune)
    pair = plan_pair(rb, rf)
    pair.check(allow_drop_ft_only, allow_extra_vocab_rows)
    scale = check_recipe(r, pair, rb)
    size = total_bytes(rb)
    shard = int(max_shard_gb * 1024**3)
    largest = max(t.numel * dtype_bytes(t.dtype) for t in rb.tensors.values())
    return {
        "recipe": r.name,
        "rule": r.rule,
        "base": b.name,
        "fine_tune": f.name,
        "tensors": len(rb.tensors),
        "by_scale": dict(sorted(Counter(str(v) for v in scale.values()).items())),
        "only_in_base": len(pair.base_only),
        "dropped_from_fine_tune": sorted(pair.ft_only),
        "dropped_vocab_rows": [list(x) for x in pair.extra_vocab_rows],
        "output_bytes": size,
        "memory_bytes": min(size, shard) + 2 * largest + 3 * 4 * CHUNK,
    }


def _check_room(p: dict, out: Path) -> None:
    where = next(d for d in (out, *out.resolve().parents) if d.exists())
    free = shutil.disk_usage(where).free
    if free < p["output_bytes"] * 1.02:
        raise WwError(
            f"not enough disk space at {where}: {p['output_bytes'] / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free"
        )
    ram = ram_total_bytes()
    if ram and p["memory_bytes"] > ram:
        raise WwError(
            f"about {p['memory_bytes'] / 1e9:.1f} GB of memory needed, this machine has {ram / 1e9:.1f} GB",
            fix="write smaller files, for example --max-shard-gb 0.5",
        )


def model_card(record: dict) -> str:
    parents = [record["base"].get("repo_id"), record["fine_tune"].get("repo_id")]
    front = "".join(f"- {p}\n" for p in parents if p)
    head = f"---\nbase_model:\n{front}tags:\n- merge\n---\n\n" if front else ""
    names = [record[w].get("repo_id") or record[w].get("folder") for w in ("base", "fine_tune")]
    return f"""{head}# {record["name"]}

This model was made by editing weights, without training. It is the base model with part of a fine-tune's change:
`theta = theta_base + lambda * (theta_fine_tune - theta_base)`, with one lambda per tensor.

- Base: `{names[0]}` (architecture, tokenizer and chat template come from it)
- Fine-tune: `{names[1]}`
- Tensors that differ from the base: {len(record["tensors"]["changed"])} of {record["tensors"]["total"]}

`{RECORD}` holds the rule, the hashes of all input and output weights and the list of changed tensors. Check this folder
with `weightwright verify`, or rebuild it with `weightwright apply --recipe {RECORD}`.

The licences of both parent models apply. Add your own evaluation and limits here before you publish the model.
"""


def apply(
    base: Any = None,
    fine_tune: Any = None,
    recipe: Any = None,
    out: str | Path | None = None,
    *,
    allow_drop_ft_only: bool = False,
    allow_extra_vocab_rows: bool = False,
    max_shard_gb: float = 2.0,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Write the edited model to the new folder ``out`` and return its record. The inputs are only read. ``base`` and
    ``fine_tune`` may be left out when the recipe names its parents on the Hugging Face Hub."""
    if recipe is None or out is None:
        raise WwError("apply needs a recipe and an output folder")
    out = Path(out)
    if out.exists():
        raise WwError(f"{out} already exists", fix="choose a new folder; nothing is ever overwritten")
    r = load_recipe(recipe)
    named = base is None and fine_tune is None
    base, fine_tune = _parents(r, base, fine_tune)
    b, _, f, _ = open_pair(base, fine_tune)
    opts = {"allow_drop_ft_only": allow_drop_ft_only, "allow_extra_vocab_rows": allow_extra_vocab_rows}
    _check_room(plan(b, f, r, **opts, max_shard_gb=max_shard_gb), out)
    same_inputs = _check_inputs(r, b, f, strict=named)
    record: dict = {}

    def finish(folder: Path, merged: dict) -> None:
        weights = {n: merged["files"][n]["sha256"] for n in weight_files(folder)}
        for n in weights:  # safetensors writes files that only their owner can read
            shutil.copymode(folder / "config.json", folder / n)
        changed = {k: merged["lambda_by_key"][k] for k in merged["changed"]}
        record.update(
            {
                "kind": "weightwright-model",
                "name": out.name,
                "tool": {"name": "weightwright", "version": __version__},
                "created_at": merged["created_at"],
                "method": "theta = theta_base + lambda * (theta_fine_tune - theta_base), per tensor",
                "recipe": r.name,
                "rule": r.rule,
                "base": b.identity(),
                "fine_tune": f.identity(),
                "options": {**opts, "max_shard_gb": max_shard_gb},
                "tensors": {
                    "total": len(merged["lambda_by_key"]) + merged["counts"]["carried_from_base"],
                    "changed": changed,
                    "split": merged["fine_by_key"],
                },
                "output_weight_sha256": weights,
            }
        )
        (folder / "README.md").write_text(model_card(record), encoding="utf-8")
        files = {n: v["sha256"] for n, v in merged["files"].items() if n not in weights}
        files["README.md"] = sha256_file(folder / "README.md")
        record["other_files_sha256"] = dict(sorted(files.items()))
        (folder / RECORD).write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    merge_checkpoints(
        b.path,
        f.path,
        out,
        r.scales,
        **opts,
        max_shard_bytes=int(max_shard_gb * 1024**3),
        chunk_elems=CHUNK,
        progress=progress,
        finish=finish,
    )
    expected = r.output_sha256 if same_inputs else {}
    return {
        **record,
        "path": str(out),
        "same_as_recipe_output": (expected == record["output_weight_sha256"]) if expected else None,
    }


def verify(model: str | Path, base: Any = None, fine_tune: Any = None) -> dict:
    """Check an edited model against its record. With both parents, every tensor is also recomputed and compared, so the
    result says whether the weights differ from the base exactly where the record says."""
    import torch

    folder = Path(model)
    path = folder / RECORD
    if not path.is_file():
        raise WwError(
            f"{folder} has no {RECORD}", fix="only models written by `weightwright apply` can be verified"
        )
    record = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    listed = {**record["output_weight_sha256"], **record["other_files_sha256"]}
    for name, want in listed.items():
        p = folder / name
        if not p.is_file():
            problems.append(f"{name}: missing")
        elif sha256_file(p) != want:
            problems.append(f"{name}: changed since it was written")
    extra = sorted(p.name for p in folder.glob("*.safetensors") if p.name not in listed)
    problems += [f"{n}: weight file not in the record" for n in extra]
    result = {"path": str(folder), "files": len(listed), "tensors_compared": 0, "changed": None}
    if (base is None) != (fine_tune is None):
        raise WwError("verify needs both parents, or none")
    if base is not None and not problems:
        b, rb, f, rf = open_pair(base, fine_tune)
        for which, m in (("base", b), ("fine_tune", f)):
            if m.weight_sha256() != record[which]["weight_sha256"]:
                raise WwError(
                    f"{m.name} is not the {which.replace('_', '-')} this model was made from (SHA-256 differs)"
                )
        _, ro = open_model(folder)
        recipe = load_recipe(record)
        pair = plan_pair(rb, rf)
        shared, rows = set(pair.shared), {k: n for k, n, _ in pair.extra_vocab_rows}
        if set(ro.tensors) != set(rb.tensors):
            problems.append("the tensor names differ from the base's")
        changed = []
        for key in sorted(set(ro.tensors) & set(rb.tensors)):
            wb, got = rb.get(key), ro.get(key)
            want = wb
            if key in shared:
                wf = rf.get(key)
                wf = wf[: rows[key]] if key in rows else wf
                want, _ = _merge_tensor(recipe.scales, key, wb, wf, rb.num_layers, CHUNK)
            if got.dtype != want.dtype or not torch.equal(got, want):
                problems.append(f"{key}: not the value the rule gives")
            if got.shape != wb.shape or not torch.equal(got, wb):
                changed.append(key)
        if changed != sorted(record["tensors"]["changed"]):
            problems.append("the changed tensors are not the ones in the record")
        result |= {"tensors_compared": len(ro.tensors), "changed": len(changed)}
    return {**result, "ok": not problems, "problems": problems}
