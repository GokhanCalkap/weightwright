"""``ww merge``: inspect a base/fine-tune pair and write merged checkpoints (M6)."""

from __future__ import annotations

import argparse
from pathlib import Path

from weightwright.errors import WwError
from weightwright.output import CommandResult

MERGES = "merges"


def _resolve(settings, ref: str) -> Path:
    """A registry model id (its fetched snapshot) or a checkpoint folder path."""
    from weightwright.models.fetch import load_model_record
    from weightwright.models.registry import load_registry

    if ref in load_registry():
        return Path(load_model_record(settings, ref)["path"])
    p = Path(ref)
    if not p.is_dir():
        raise WwError(f"{ref!r} is neither a registry model id nor a checkpoint folder")
    return p


def _method(args: argparse.Namespace):
    import json

    from weightwright.merge.methods import LiNeS, Scales, WiseFT

    if args.method == "scales":
        if not args.spec:
            raise WwError("--method scales needs --spec FILE (JSON)", fix="see `ww merge run --help`")
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        return Scales.from_spec(spec, base_dir=Path(args.spec).parent)
    if args.spec:
        raise WwError("--spec is only used with --method scales")
    if args.method == "wise-ft":
        return WiseFT(alpha=args.alpha, one_d=args.one_d)
    if args.beta is None:
        return LiNeS.single_task(args.alpha, one_d=args.one_d)
    return LiNeS(alpha=args.alpha, beta=args.beta, one_d=args.one_d)


def _default_out(settings, args, method) -> Path:
    if method.name == "scales":
        from weightwright.provenance.hashing import sha256_file

        return settings.sub(MERGES) / f"{Path(args.ft).name}--scales-{sha256_file(Path(args.spec))[:12]}"
    tag = "-".join(f"{k}{v}" for k, v in method.params().items() if k != "one_d" or v != "merge")
    return settings.sub(MERGES) / f"{Path(args.ft).name}--{method.name}-{tag}"


def cmd_merge(args: argparse.Namespace) -> CommandResult:
    from weightwright.config.settings import load_settings
    from weightwright.merge.checkpoint import CheckpointReader
    from weightwright.merge.pair import plan_pair
    from weightwright.merge.writer import merge_checkpoints

    settings = load_settings(getattr(args, "data_dir", None))
    base_dir, ft_dir = _resolve(settings, args.base), _resolve(settings, args.ft)
    if args.merge_cmd == "stats":
        return _stats(base_dir, ft_dir, args)
    if args.merge_cmd == "plan":
        plan = plan_pair(CheckpointReader(base_dir), CheckpointReader(ft_dir))
        s = plan.summary()
        problems = plan.problems(args.allow_drop_ft_only, args.allow_extra_vocab_rows)
        lines = [
            f"base {base_dir}",
            f"fine-tune {ft_dir}",
            f"shared {s['shared']} {s['shared_by_group']}; base only {s['base_only']} {s['base_only_by_group']}; "
            f"fine-tune only {len(s['ft_only'])}",
            f"dtype differences {len(s['dtype_diff'])}; tied base/ft {s['base_tied']}/{s['ft_tied']}; "
            f"layers {s['layers']}",
        ] + [f"problem: {p}" for p in problems]
        return CommandResult(
            "merge plan",
            not problems,
            lines,
            {**s, "problems": problems},
            None if problems else "ww merge run",
        )

    method = _method(args)
    out = Path(args.out) if args.out else _default_out(settings, args, method)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = merge_checkpoints(
        base_dir,
        ft_dir,
        out,
        method,
        allow_drop_ft_only=args.allow_drop_ft_only,
        allow_extra_vocab_rows=args.allow_extra_vocab_rows,
    )
    total = sum(f["size"] for f in rec["files"].values())
    lines = [
        f"{method.name} {method.params()} -> {rec['path']}",
        f"{rec['counts']}; {len(rec['files'])} files, {total / 1e9:.2f} GB, {rec['seconds']} s",
    ]
    return CommandResult("merge run", True, lines, rec, "evaluate the merged folder (M6.2 suite)")


def _stats(base_dir: Path, ft_dir: Path, args: argparse.Namespace) -> CommandResult:
    import json

    from weightwright.merge.stats import delta_stats, to_csv

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise WwError(f"{out} exists and is not empty", fix="choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    st = delta_stats(base_dir, ft_dir, spectrum=not args.no_spectrum)
    (out / "delta_stats.json").write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
    (out / "delta_stats.csv").write_text(to_csv(st), encoding="utf-8")
    top = sorted(st["tensors"], key=lambda r: -r["delta_energy_share"])[:5]
    lines = [
        f"{len(st['tensors'])} shared tensors, {st['layers']} blocks, {st['seconds']} s -> {out}",
        "by part: "
        + ", ".join(f"{p['group']} rel {p['rel_delta']:.4f}" for p in st["by_part"] if p["rel_delta"]),
        "largest share of ‖τ‖²: " + ", ".join(f"{r['key']} {r['delta_energy_share']:.3f}" for r in top),
    ]
    return CommandResult(
        "merge stats",
        True,
        lines,
        {"out": str(out), "seconds": st["seconds"], "tensors": len(st["tensors"])},
        None,
    )


def add_parser(sub, common: argparse.ArgumentParser) -> None:
    s = sub.add_parser(
        "merge",
        parents=[common],
        help="[M6] base/fine-tune pairs: plan, stats, merge (WiSE-FT, LiNeS, per-component scales)",
    )
    msub = s.add_subparsers(dest="merge_cmd", metavar="MERGE_COMMAND", required=True)
    d = msub.add_parser(
        "stats",
        parents=[common],
        help="where the fine-tune changed the base: per-tensor statistics of θ_f − θ_b",
    )
    d.add_argument("base", help="registry model id or checkpoint folder")
    d.add_argument("ft", help="registry model id or checkpoint folder")
    d.add_argument("--out", required=True, help="new folder for delta_stats.json and delta_stats.csv")
    d.add_argument("--no-spectrum", action="store_true", help="skip the singular values (faster)")
    d.set_defaults(func=cmd_merge)
    d = msub.add_parser(
        "plan", parents=[common], help="match tensors of a base and a fine-tune; list differences"
    )
    d.add_argument("base", help="registry model id or checkpoint folder")
    d.add_argument("ft", help="registry model id or checkpoint folder")
    d.add_argument(
        "--allow-drop-ft-only", action="store_true", help="accept fine-tune tensors the base lacks"
    )
    d.add_argument(
        "--allow-extra-vocab-rows", action="store_true", help="accept padded vocabulary rows in the fine-tune"
    )
    d.set_defaults(func=cmd_merge)
    d = msub.add_parser("run", parents=[common], help="write a merged checkpoint in the base's layout")
    d.add_argument("base", help="registry model id or checkpoint folder")
    d.add_argument("ft", help="registry model id or checkpoint folder")
    d.add_argument("--method", choices=["wise-ft", "lines", "scales"], default="wise-ft")
    d.add_argument(
        "--spec",
        help='scales: JSON file {"default": λ, "rules": [{"match": regex, "layers": [..], "alpha": λ, '
        '"note": ..}], "one_d": "merge"}; first matching rule wins; λ in [-1, 2]. A rule may add, for 2-D '
        'tensors, "top": {"r": n, "alpha": λ} (the top-n singular directions of τ get this λ) and "rows": '
        '{"ids": [..] or "ids_file": path, "alpha": λ} (these rows get this λ)',
    )
    d.add_argument("--alpha", type=float, default=0.5, help="WiSE-FT α; LiNeS α (γ in the single-task form)")
    d.add_argument("--beta", type=float, help="LiNeS β (default 1 − α: the single-task form)")
    d.add_argument("--one-d", choices=["merge", "base", "ft"], default="merge", help="rule for 1-D tensors")
    d.add_argument("--allow-drop-ft-only", action="store_true", help="drop fine-tune tensors the base lacks")
    d.add_argument(
        "--allow-extra-vocab-rows",
        action="store_true",
        help="merge a fine-tune whose embedding/head has padded rows at the end (they are dropped)",
    )
    d.add_argument("--out", help=f"output folder (default <data_dir>/{MERGES}/<ft>--<method>-<params>)")
    d.set_defaults(func=cmd_merge)
