"""Stream a merge of two checkpoints into a new checkpoint folder in the base's layout.

Memory stays near one tensor at a time plus one output shard: tensors are read memory-mapped, merged in float32
(elementwise methods in row chunks, so the 248k-row embedding never needs three float32 copies), cast to the base's
dtype and written in shards of at most ``max_shard_bytes``. Files besides the weights (config, tokenizer, chat
template, licence) are copied from the base. The folder is built under ``<out>.partial`` and renamed when complete,
so a killed merge never leaves a folder that looks finished.

``.ww-merge.json`` records the method and its parameters, the scale λ of every shared tensor, both inputs (fetch
records with weight hashes, when the inputs are fetched snapshots), the pair plan, counts, and the SHA-256 of every
output file.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

from weightwright.errors import WwError
from weightwright.merge.checkpoint import INDEX, CheckpointReader, dtype_bytes
from weightwright.merge.methods import Method
from weightwright.merge.pair import plan_pair
from weightwright.provenance.events import utc_now
from weightwright.provenance.hashing import sha256_file

RECORD = ".ww-merge.json"
# Weights in other formats would keep the base's values next to the merged ones, so they are not copied.
OTHER_WEIGHTS = {".bin", ".pt", ".pth", ".gguf", ".h5", ".msgpack", ".onnx"}
# Logs and scores of the base's own training do not describe the merged model.
TRAINING_LOGS = {"trainer_state.json", "all_results.json", "eval_results.json", "train_results.json"}


def _merge_tensor(method: Method, key: str, wb, wf, n_layers: int, chunk_elems: int):
    """Merged tensor in the base's dtype, and the record of a finer-than-λ rule (spectral split, rows) or None."""
    import torch

    out_dtype = wb.dtype
    plan = method.plan(key, wb.ndim) if hasattr(method, "plan") else None
    if plan is not None and (plan[1] is not None or plan[2] is not None):
        from weightwright.merge.fine import merge_tensor

        alpha, top, rows = plan
        rows_t = None if rows is None else (torch.tensor(rows[0], dtype=torch.long), rows[1])
        return merge_tensor(wb, wf, alpha, top=top, rows=rows_t, chunk_elems=chunk_elems)
    if not method.elementwise or wb.ndim < 2 or wb.numel() <= chunk_elems:
        return method.apply(key, wb.float(), wf.float(), n_layers).to(out_dtype), None
    out = torch.empty_like(wb)
    rows = max(1, chunk_elems // max(1, wb[0].numel()))
    for s in range(0, wb.shape[0], rows):
        part = method.apply(key, wb[s : s + rows].float(), wf[s : s + rows].float(), n_layers)
        out[s : s + rows] = part.to(out_dtype)
    return out, None


def merge_checkpoints(
    base_dir: str | Path,
    ft_dir: str | Path,
    out_dir: str | Path,
    method: Method,
    *,
    allow_drop_ft_only: bool = False,
    allow_extra_vocab_rows: bool = False,
    max_shard_bytes: int = 2 * 1024**3,
    chunk_elems: int = 1 << 24,
    progress: Callable[[int, int, str], None] | None = None,
    finish: Callable[[Path, dict], None] | None = None,
) -> dict:
    """``finish(folder, record)``: called on the complete folder just before it gets its final name, instead of
    writing ``.ww-merge.json``; it may add files and writes its own record."""
    import torch
    from safetensors.torch import save_file

    from weightwright.provenance.environment import tool_info

    t0 = time.monotonic()
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise WwError(
            f"{out_dir} already exists", fix="write each merge to a new folder (outputs are immutable)"
        )
    base, ft = CheckpointReader(base_dir), CheckpointReader(ft_dir)
    plan = plan_pair(base, ft)
    plan.check(allow_drop_ft_only, allow_extra_vocab_rows)
    shared = set(plan.shared)
    base_rows = {k: br for k, br, _ in plan.extra_vocab_rows}  # fine-tune rows past these are dropped
    n_layers = base.num_layers
    coverage = None
    if hasattr(method, "coverage"):
        shapes = {k: base.tensors[k].shape for k in plan.shared}
        coverage = method.coverage(plan.shared, n_layers, shapes)
    lambdas = {k: method.coefficient(k, n_layers) for k in sorted(plan.shared)}
    fine: dict[str, dict] = {}  # tensors merged with a spectral split or row scales, and what was applied

    tmp = out_dir.with_name(out_dir.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        for f in sorted(base.dir.iterdir()):
            if (
                f.is_file()
                and f.suffix != ".safetensors"
                and f.suffix not in OTHER_WEIGHTS
                and f.name not in TRAINING_LOGS
                and f.name != INDEX
                and not f.name.startswith(".ww-")
            ):
                shutil.copy2(f, tmp / f.name)

        shard: dict[str, torch.Tensor] = {}
        shard_bytes = 0
        shard_files: list[str] = []
        weight_map: dict[str, str] = {}
        total_bytes = 0
        changed: list[str] = []  # tensors whose stored values differ from the base's
        counts = {"merged": 0, "merged_unchanged": 0, "carried_from_base": 0}

        def flush():
            nonlocal shard, shard_bytes
            if not shard:
                return
            name = f"part-{len(shard_files):05d}.safetensors"
            save_file(shard, str(tmp / name), metadata={"format": "pt"})
            for k in shard:
                weight_map[k] = name
            shard_files.append(name)
            shard, shard_bytes = {}, 0

        infos = list(base.iter_in_file_order())
        for i, info in enumerate(infos):
            wb = base.get(info.key)
            if info.key in shared:
                wf = ft.get(info.key)
                if info.key in base_rows:
                    wf = wf[: base_rows[info.key]]
                new, fine_info = _merge_tensor(method, info.key, wb, wf, n_layers, chunk_elems)
                if fine_info is not None:
                    fine[info.key] = fine_info
                counts["merged"] += 1
                if torch.equal(new, wb):
                    counts["merged_unchanged"] += 1
                else:
                    changed.append(info.key)
            else:
                new = wb
                counts["carried_from_base"] += 1
            nbytes = info.numel * dtype_bytes(info.dtype)
            if shard and shard_bytes + nbytes > max_shard_bytes:
                flush()
            shard[info.name] = new.contiguous()
            shard_bytes += nbytes
            total_bytes += nbytes
            if progress:
                progress(i + 1, len(infos), info.name)
        flush()

        final = {}
        n = len(shard_files)
        for j, name in enumerate(shard_files):
            new_name = "model.safetensors" if n == 1 else f"model-{j + 1:05d}-of-{n:05d}.safetensors"
            (tmp / name).rename(tmp / new_name)
            final[name] = new_name
        index = {
            "metadata": {"total_size": total_bytes},
            "weight_map": {k: final[v] for k, v in sorted(weight_map.items())},
        }
        (tmp / INDEX).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

        files = {p.name: {"sha256": sha256_file(p), "size": p.stat().st_size} for p in sorted(tmp.iterdir())
                 if p.is_file()}  # fmt: skip
        record = {
            "kind": "merge",
            "method": method.name,
            "params": method.params(),
            "base": {"path": str(base.dir), "fetched": base.model_record()},
            "fine_tune": {"path": str(ft.dir), "fetched": ft.model_record()},
            "allow_drop_ft_only": allow_drop_ft_only,
            "allow_extra_vocab_rows": allow_extra_vocab_rows,
            "plan": plan.summary(),
            "counts": counts,
            "changed": sorted(changed),
            "coverage": coverage,
            "lambda_by_key": lambdas,  # 1-D tensors follow ``one_d`` when it is not "merge"
            "fine_by_key": fine,  # spectral split / row scales applied on top of λ (singular values, row counts)
            "layers": n_layers,
            "files": files,
            "created_at": utc_now(),
            "seconds": round(time.monotonic() - t0, 1),
            "tool": tool_info(),
        }
        if finish is None:
            (tmp / RECORD).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        else:
            finish(tmp, record)
        base.close()
        ft.close()
        tmp.rename(out_dir)
    except BaseException:
        base.close()
        ft.close()
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    record["path"] = str(out_dir)
    return record
