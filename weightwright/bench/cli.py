"""``ww suite``: the M6 evaluation suite (datasets, assets, sandbox images, splits, grader self-test)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from weightwright.errors import WwError
from weightwright.output import CommandResult

SUITE_DATASETS = [
    "ifeval",
    "mmlu-pro-test",
    "mmlu-pro-validation",
    "gsm8k-train",
    "gsm8k-test",
    "livecodebench",
]


def _settings(args: argparse.Namespace):
    from weightwright.config.settings import load_settings

    return load_settings(getattr(args, "data_dir", None))


def cmd_suite(args: argparse.Namespace) -> CommandResult:
    from weightwright.bench import assets, tasks

    settings = _settings(args)
    if args.suite_cmd == "list":
        from weightwright.data import fetch

        lines = []
        for t in tasks.TASKS.values():
            if t.source_kind == "dataset":
                try:
                    state = f"{fetch.load_record(settings, t.source)['n_items']} items"
                except WwError:
                    state = "not fetched"
            else:
                try:
                    assets.asset_path(settings, t.source)
                    state = "fetched"
                except WwError:
                    state = "not fetched"
            lines.append(f"{t.name:<14} {t.kind:<7} {t.source:<15} {state:<14} {t.grader}")
        for name, img in assets.list_images().items():
            lines.append(f"image {name:<14} {img['image']}")
        return CommandResult(
            "suite list", True, lines, {"tasks": [t.describe() for t in tasks.TASKS.values()]}
        )

    if args.suite_cmd == "fetch":
        from weightwright.data import fetch

        settings.ensure()
        names = args.names or ["all"]
        want_ds = SUITE_DATASETS if "all" in names else [n for n in names if n in fetch.list_sources()]
        want_as = (
            list(assets.list_assets()) if "all" in names else [n for n in names if n in assets.list_assets()]
        )
        unknown = [n for n in names if n != "all" and n not in want_ds and n not in want_as]
        if unknown:
            raise WwError(f"unknown dataset or asset: {', '.join(unknown)}")
        lines, recs = [], []
        for n in want_as:
            rec = assets.fetch_asset(n, settings)
            recs.append(rec)
            lines.append(f"asset {n}: sha256 {rec['sha256'][:12]}…, {rec['size']} bytes")
        for n in want_ds:
            rec = fetch.fetch_dataset(n, settings)
            recs.append(rec)
            lines.append(f"dataset {n}: {rec['n_items']} items, ids sha256 {rec['ids_sha256'][:12]}…")
        return CommandResult("suite fetch", True, lines, {"records": recs}, "ww suite splits --write")

    if args.suite_cmd == "images":
        from weightwright.bench.sandbox import image_present, pull_image

        lines, data = [], []
        for name, img in assets.list_images().items():
            if args.pull and not image_present(img["image"]):
                info = pull_image(img["image"])
                lines.append(f"{name}: pulled {img['image']} ({info['size']} bytes)")
            present = image_present(img["image"])
            data.append({"name": name, "image": img["image"], "present": present})
            lines.append(f"{name}: {'present' if present else 'missing'}  {img['image']}")
        ok = all(d["present"] for d in data)
        return CommandResult(
            "suite images", ok, lines, {"images": data}, None if ok else "ww suite images --pull"
        )

    if args.suite_cmd == "splits":
        from weightwright.bench import splits

        lines, data = [], {}
        for name, t in tasks.TASKS.items():
            items = tasks.load_task_items(settings, t)
            ss = splits.build(name, items)
            data[name] = {"sizes": ss.sizes(), "hashes": ss.hashes(), "sealed": sorted(ss.sealed)}
            if args.write:
                splits.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
                ss.save(splits.path(name))
            lines.append(f"{name}: {ss.sizes()} sealed={sorted(ss.sealed)}")
        return CommandResult(
            "suite splits", True, lines, data, None if args.write else "ww suite splits --write"
        )

    if args.suite_cmd == "selftest":
        from weightwright.bench.selftest import run_selftest

        report = run_selftest(settings, Path(args.work) if args.work else None)
        lines = [f"{k}: {json.dumps(v)}" for k, v in report["checks"].items()]
        return CommandResult("suite selftest", report["ok"], lines, report)

    raise WwError(f"unknown suite command {args.suite_cmd!r}")


def add_parser(sub, common) -> None:
    s = sub.add_parser(
        "suite", parents=[common], help="evaluation suite: data, sandbox images, splits, self-test"
    )
    bs = s.add_subparsers(dest="suite_cmd", metavar="SUITE_COMMAND", required=True)
    bs.add_parser("list", parents=[common], help="tasks, their data state and the pinned grader images")
    d = bs.add_parser("fetch", parents=[common], help="fetch the suite's datasets and assets (default: all)")
    d.add_argument("names", nargs="*", help="dataset or asset names, or 'all'")
    d = bs.add_parser("images", parents=[common], help="check (or pull) the digest-pinned grader images")
    d.add_argument("--pull", action="store_true")
    d = bs.add_parser("splits", parents=[common], help="build dev/sealed id lists (write with --write)")
    d.add_argument("--write", action="store_true")
    d = bs.add_parser("selftest", parents=[common], help="grade known-good and known-bad code in the sandbox")
    d.add_argument("--work", help="work folder (default: <data_dir>/cache/suite-selftest)")
    s.set_defaults(func=cmd_suite)
