"""The ``weightwright`` command line."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from weightwright import __version__
from weightwright.errors import WwError

EPILOG = """typical order:
  weightwright compare  BASE FINE_TUNE                       do they match, what changed
  weightwright evaluate BASE FINE_TUNE --tasks tasks.jsonl   is there a gain and a damage
  weightwright probe    BASE FINE_TUNE --tasks tasks.jsonl   where do they sit
  weightwright search   BASE FINE_TUNE --tasks tasks.jsonl --out search      (without an LLM)
  weightwright propose  BASE FINE_TUNE --map map.json --out proposals        (with an LLM editor)
  weightwright apply    BASE FINE_TUNE --recipe search/best.json --out repaired
  weightwright evaluate BASE FINE_TUNE repaired --tasks tasks.jsonl --split test
  weightwright verify   repaired BASE FINE_TUNE

a model is a folder or a Hugging Face id (owner/name or owner/name@revision)"""


# ---- output -------------------------------------------------------------------------------------------------------
def _print(text: str = "") -> None:
    try:
        print(text)
    except UnicodeEncodeError:  # legacy Windows consoles
        sys.stdout.buffer.write((text + "\n").encode("utf-8", errors="replace"))


def _progress(label: str, done: int, total: int) -> None:
    if sys.stderr.isatty():
        end = "\n" if done >= total else ""
        print(f"\r\033[K{label} {done}/{total}", end=end, file=sys.stderr, flush=True)


def _table(rows: list[list[str]]) -> None:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for n, r in enumerate(rows):
        _print(
            "  "
            + "  ".join(
                c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths, strict=True))
            )
        )
        if n == 0:
            _print("  " + "  ".join("-" * w for w in widths))


def _pct(x: float | None, digits: int = 0) -> str:
    return "-" if x is None else f"{round(100 * x, digits) + 0.0:.{digits}f} %"


def _gb(n: float) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e7 else f"{n / 1e6:.2f} MB"


def _notes(notes: list[str]) -> None:
    for n in notes:
        _print(f"note: {n}")


def _scores(result: dict) -> None:
    rows = [["model", "gain tasks", "keep tasks", "gain kept", "damage recovered"]]
    for name, e in result["models"].items():
        a = e["accuracy"]
        shares = [_pct(e.get("gain_kept")), _pct(e.get("damage_recovered"))]
        rows.append([name, _pct(a.get("gain"), 1), _pct(a.get("keep"), 1), *shares])
    _table(rows)
    _print(f"  {result['tasks']['gain']} gain tasks, {result['tasks']['keep']} keep tasks")


# ---- commands -----------------------------------------------------------------------------------------------------
def _demo(a) -> dict:
    from weightwright.tool.demo import demo

    say = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731
    r = demo(a.out, train=a.train, seed=a.seed, progress=say)
    if not a.json:
        _print(f"wrote {r['base']}, {r['fine_tune']} and {r['tasks']} ({r['weights']:,} weights per model)")
    return r


def _compare(a) -> dict:
    from weightwright.tool.comparison import compare

    r = compare(a.base, a.fine_tune, a.out, spectrum=a.spectrum)
    if a.json:
        return r
    s = r["pair"]
    tied = "tied" if r["tied_embeddings"] else "separate"
    _print(f"{r['base']} -> {r['fine_tune']}: {r['model_type']}, {r['blocks']} blocks, {tied} embeddings")
    _print(
        f"{s['shared']} tensors match, {s['base_only']} only in the base, {len(s['ft_only'])} only in the fine-tune"
    )
    if "by_part" in r:
        _print(
            f"{r['changed_tensors']} of {s['shared']} tensors differ. Relative change |fine-tune - base| / |base|:"
        )
        parts = sorted({g["group"].split(":")[1] for g in r["by_block_part"]})
        cell = {g["group"]: g["rel_delta"] for g in r["by_block_part"]}
        rows = [["block", *parts]]
        for i in range(r["blocks"]):
            rows.append([str(i), *(_pct(cell.get(f"{i:02d}:{p}"), 2) for p in parts)])
        outside = next((g["rel_delta"] for g in r["by_part"] if g["group"] == "outside"), None)
        _table(rows)
        _print(f"  outside the blocks (embeddings, final norm, head): {_pct(outside, 2)}")
    _notes(r["notes"])
    for p in r["problems"]:
        _print(f"problem: {p}")
    if a.out:
        _print(f"wrote {Path(a.out) / 'compare.json'} and {Path(a.out) / 'tensors.csv'}")
    return r


def _generation(a):
    from weightwright.tool.inference import Generation

    return Generation(a.max_new_tokens, a.samples, a.temperature, a.top_p, a.seed, a.batch_size)


def _evaluate(a) -> dict:
    from weightwright.tool.evaluation import evaluate

    r = evaluate(a.models, a.tasks, a.out, split=a.split, generation=_generation(a), device=a.device,
                 dtype=a.dtype, progress=lambda m, d, n: _progress(f"{m}: answers", d, n))  # fmt: skip
    if a.json:
        return r
    _scores(r)
    names = list(r["models"])
    for name in names[2:]:
        for ref, key in ((names[0], "minus_base"), (names[1], "minus_fine_tune")):
            d = r["models"][name][key]
            cells = [
                f"{s} {100 * x['difference']:+.1f} ({100 * x['low']:+.1f} to {100 * x['high']:+.1f})"
                for s, x in d.items()
            ]
            _print(f"  {name} minus {ref}, points (95 % interval): {', '.join(cells)}")
    if len(names) > 1:
        for key, what in (("clear_gain", "gain"), ("clear_damage", "damage")):
            if not r.get(key):
                _print(f"note: the fine-tune has no clear {what} on these tasks, so there is no share for it")
    cut = {n: c for n, c in r["unfinished"].items() if c}
    if cut:
        _print(f"note: replies cut at {a.max_new_tokens} tokens: {cut}")
    _notes(r["notes"])
    if a.out:
        _print(f"wrote {a.out}: results.json, report.md, answers/")
    return r


def _probe(a) -> dict:
    from weightwright.tool.mapping import probe

    r = probe(a.base, a.fine_tune, a.tasks, a.out, answers=a.answers, groups=a.groups, recipes=a.recipes,
              device=a.device, dtype=a.dtype, progress=lambda m, d, n: _progress("probing", d, n))  # fmt: skip
    if a.json:
        return r
    _print("share of the fine-tune's gain and damage that each part brings alone (log-likelihood, dev tasks)")
    rows = [["part", "gain", "damage"]]
    rows += [[x["name"], _pct(x["gain"]), _pct(x["damage"])] for x in r["rows"]]
    _table(rows)
    if r["tasks_without_reference"]:
        _print(f"note: {r['tasks_without_reference']} tasks were left out: no correct reference reply")
    if a.out:
        _print(f"wrote {a.out}")
    return r


def _search(a) -> dict:
    from weightwright.tool.searching import search

    r = search(a.base, a.fine_tune, a.tasks, a.out, answers=a.answers, groups=a.groups, candidates=a.candidates,
               generation=_generation(a), device=a.device, dtype=a.dtype, progress=_progress)  # fmt: skip
    if a.json:
        return r
    _print(f"probed {r['recipes_probed']} recipes; replies of the best ones on the dev tasks:")
    _scores(r)
    _print(f"best: {r['best']} -> {r['recipe']}")
    _rule(json.loads(Path(r["recipe"]).read_text(encoding="utf-8"))["rule"])
    _print("next: apply it, then measure it once on test tasks (the dev tasks selected it)")
    return r


def _rule(rule: dict) -> None:
    for x in rule["rules"]:
        where = [f"name matches {x['match']}"] if "match" in x else []
        where += [f"blocks {x['layers']}"] if "layers" in x else []
        _print(f"  scale {x['alpha']:g} where {' and '.join(where)}")
    _print(f"  scale {rule['default']:g} everywhere{' else' if rule['rules'] else ''}")


def _propose(a) -> dict:
    from weightwright.tool.editor import propose

    r = propose(a.base, a.fine_tune, a.map, a.out, results=a.results, count=a.count, provider=a.provider,
                model=a.model, prompt_only=a.prompt_only, reply=a.reply)  # fmt: skip
    if a.json:
        return r
    if a.prompt_only:
        _print(f"wrote {r['prompt']}")
        _print("next: give it to an LLM, save the answer to a file, then run propose again with --reply FILE")
        return r
    for path in r["recipes"]:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        _print(f"{path}: {d['note']}")
        _rule(d["rule"])
    _print("next: score them with `weightwright probe --recipes ...`, or apply and evaluate them")
    return r


def _recipe(a):
    from weightwright.tool.recipes import load_recipe, wise_ft

    return wise_ft(a.alpha) if a.recipe is None else load_recipe(a.recipe)


def _pair(models: list[str]) -> tuple:
    if len(models) not in (0, 2):
        raise WwError("name both models (BASE FINE_TUNE) or none")
    return tuple(models) if models else (None, None)


def _apply(a) -> dict:
    from weightwright.tool.building import apply, plan

    base, ft = _pair(a.models)
    opts = {
        "allow_drop_ft_only": a.allow_drop_ft_only,
        "allow_extra_vocab_rows": a.allow_extra_vocab_rows,
        "max_shard_gb": a.max_shard_gb,
    }
    recipe = _recipe(a)
    if a.dry_run:
        r = plan(base, ft, recipe, **opts)
        if not a.json:
            _print(f"{r['base']} -> {r['fine_tune']}, recipe {r['recipe']}:")
            _rule(r["rule"])
            count = ", ".join(f"{n} at scale {s}" for s, n in r["by_scale"].items())
            _print(
                f"{r['tensors']} tensors: {count}"
                + (f", {r['only_in_base']} only in the base" if r["only_in_base"] else "")
            )
            for k, br, fr in r["dropped_vocab_rows"]:
                _print(f"note: {k}: rows {br} to {fr - 1} of the fine-tune are dropped")
            _print(
                f"would write {_gb(r['output_bytes'])} using about {_gb(r['memory_bytes'])} of memory. "
                "Nothing was written."
            )
        return r
    if a.out is None:
        raise WwError("apply needs --out FOLDER (or --dry-run)")
    r = apply(base, ft, recipe, a.out, **opts, progress=lambda d, n, _: _progress("tensors", d, n))
    if not a.json:
        t = r["tensors"]
        _print(f"wrote {r['path']}: {len(t['changed'])} of {t['total']} tensors differ from the base")
        if r["same_as_recipe_output"] is not None:
            same = "are identical to" if r["same_as_recipe_output"] else "DIFFER from"
            _print(f"the weight files {same} the ones listed in the recipe (SHA-256)")
        _print(f"record: {Path(r['path']) / 'weightwright.json'}")
    return r


def _verify(a) -> dict:
    from weightwright.tool.building import verify

    r = verify(a.model, *_pair(a.parents))
    if not a.json:
        _print(f"{r['path']}: {'OK' if r['ok'] else 'FAILED'}, {r['files']} files checked against the record")
        if r["tensors_compared"]:
            _print(
                f"{r['tensors_compared']} tensors recomputed from both parents, {r['changed']} differ from the base"
            )
        for p in r["problems"][:20]:
            _print(f"problem: {p}")
    return r


# ---- parser -------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print the result as JSON")
    pair = argparse.ArgumentParser(add_help=False)
    pair.add_argument("base", help="base model: folder or Hugging Face id")
    pair.add_argument("fine_tune", help="its fine-tune: folder or Hugging Face id")
    run = argparse.ArgumentParser(add_help=False)
    run.add_argument("--tasks", required=True, help="task file (JSON lines, docs/tasks.md)")
    run.add_argument("--device", default="auto", help="auto, cpu, mps, cuda or cuda:N (default auto)")
    run.add_argument("--dtype", default="auto", help="auto, float32, bfloat16 or float16 (default auto)")
    gen = argparse.ArgumentParser(add_help=False)
    gen.add_argument("--max-new-tokens", type=int, default=256, help="longest reply (default 256)")
    gen.add_argument("--samples", type=int, default=1, help="replies per task (default 1)")
    gen.add_argument("--temperature", type=float, default=0.0, help="0 is greedy (default)")
    gen.add_argument("--top-p", type=float, default=1.0)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--batch-size", type=int, default=8)
    loc = argparse.ArgumentParser(add_help=False)
    loc.add_argument(
        "--answers", help="output folder of `evaluate BASE FINE_TUNE`: its correct replies are the references"
    )
    loc.add_argument("--groups", type=int, default=7, help="windows of neighbouring blocks (default 7)")

    p = argparse.ArgumentParser(
        prog="weightwright",
        description="Repair a fine-tuned language model by editing its weights, without training.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"weightwright {__version__}")
    sub = p.add_subparsers(dest="command", metavar="COMMAND", required=True)

    def add(name, func, text, *parents):
        s = sub.add_parser(name, parents=[common, *parents], help=text, description=text)
        s.set_defaults(func=func)
        return s

    s = add("demo", _demo, "make a tiny base model, a damaged fine-tune and a task file to try the tool")
    s.add_argument("out", help="new folder")
    s.add_argument(
        "--train", action="store_true", help="train new toy models instead of using the stored ones"
    )
    s.add_argument("--seed", type=int, default=0, help="seed for the tasks and for --train")

    s = add("compare", _compare, "match two checkpoints and show where the fine-tune changed the base", pair)
    s.add_argument("--out", help="new folder for compare.json and tensors.csv")
    s.add_argument("--spectrum", action="store_true", help="also singular values of every matrix (slow)")

    s = add("evaluate", _evaluate, "answer and grade the tasks with several models", run, gen)
    s.add_argument(
        "models",
        nargs="+",
        metavar="MODEL",
        help="base, fine-tune, then edited models; NAME=FOLDER names one",
    )
    s.add_argument("--split", choices=["dev", "test"], help="only this split (default: all tasks)")
    s.add_argument("--out", help="new folder for results.json, report.md and answers/")

    s = add(
        "probe", _probe, "locate the gain and the damage with forward passes, on dev tasks", pair, run, loc
    )
    s.add_argument("--recipes", nargs="+", metavar="FILE", help="also score these recipes")
    s.add_argument("--out", help="new JSON file for the map")

    s = add("search", _search, "find a recipe on dev tasks without an LLM", pair, run, loc, gen)
    s.add_argument("--candidates", type=int, default=3, help="recipes to test with real replies (default 3)")
    s.add_argument("--out", required=True, help="new folder for best.json, search.json and report.md")

    s = add("propose", _propose, "ask an LLM editor for recipes, given a probe map", pair)
    s.add_argument("--map", required=True, help="JSON file written by `probe --out`")
    s.add_argument("--results", help="results.json of an earlier `evaluate`, shown to the editor")
    s.add_argument("--count", type=int, default=2, help="recipes to ask for (default 2)")
    s.add_argument("--provider", choices=["auto", "openai", "claude"], default="auto",
                   help="openai: any OpenAI-compatible endpoint (WEIGHTWRIGHT_LLM_* variables)")  # fmt: skip
    s.add_argument("--model", help="model name at the provider")
    s.add_argument("--prompt-only", action="store_true", help="write the prompt, call nothing")
    s.add_argument("--reply", metavar="FILE", help="read the editor's answer from a file, call nothing")
    s.add_argument("--out", required=True, help="new folder for the recipes and exchange.json")

    s = add("apply", _apply, "write the edited model to a new folder")
    s.add_argument(
        "models", nargs="*", metavar="BASE FINE_TUNE", help="may be left out if the recipe names its parents"
    )
    which = s.add_mutually_exclusive_group(required=True)
    which.add_argument("--recipe", help="recipe file, or the weightwright.json of an edited model")
    which.add_argument("--alpha", type=float, help="plain merge with one scale for all tensors (WiSE-FT)")
    s.add_argument("--out", help="new folder for the model")
    s.add_argument("--dry-run", action="store_true", help="check everything and show the plan, write nothing")
    s.add_argument(
        "--allow-extra-vocab-rows", action="store_true", help="drop padded embedding rows of the fine-tune"
    )
    s.add_argument(
        "--allow-drop-ft-only", action="store_true", help="drop fine-tune tensors the base does not have"
    )
    s.add_argument(
        "--max-shard-gb",
        type=float,
        default=2.0,
        help="size of the weight files, also bounds memory (default 2)",
    )

    s = add("verify", _verify, "check an edited model against its record")
    s.add_argument("model", help="folder written by `apply`")
    s.add_argument(
        "parents", nargs="*", metavar="BASE FINE_TUNE", help="also recompute every tensor from the parents"
    )
    return p


def _quiet() -> None:
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    from transformers.utils import logging as hf

    hf.set_verbosity_error()
    hf.disable_progress_bar()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _quiet()
        result = args.func(args)
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
        return 130
    except (WwError, MemoryError, RuntimeError) as exc:
        memory = isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()
        if not isinstance(exc, WwError) and not memory:
            raise
        err = (
            exc
            if isinstance(exc, WwError)
            else WwError("not enough memory", "try a smaller --batch-size or --device cpu")
        )
        if args.json:
            _print(json.dumps({"ok": False, "error": err.message, "fix": err.fix}, indent=2))
        else:
            print(f"error: {err.message}" + (f"\nfix: {err.fix}" if err.fix else ""), file=sys.stderr)
        return 1
    if args.json:
        _print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0 if result.get("ok", True) and not result.get("problems") else 1


if __name__ == "__main__":
    raise SystemExit(main())
