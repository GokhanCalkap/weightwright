"""Edit programs: how the editor makes large edits (D25).

An edit program is a short Python file with:

    READS = ["model.language_model.layers.15.mlp.down_proj.weight", ...]   # tensors it may read
    ARTIFACTS = ["directions.safetensors"]                                   # optional statistics files

    def edit(api):
        w = api.read("model.language_model.layers.15.mlp.down_proj.weight")  # float32 CPU tensor copy
        d = api.artifact("directions.safetensors")["L15.mlp"]
        return [api.rank1(name, u=d, v=-(w.T @ d), scale=1.0)]               # a list of intents

The runner executes it in a **separate process** that gets only the declared tensors (as a safetensors file) and
artifacts. It holds no model object and has no GPU (``CUDA_VISIBLE_DEVICES`` is empty), so it cannot run forward
passes. This is a guard against accidental misuse, not a security boundary: run only programs you have read. The
program source and the returned intents are stored with the patch.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from weightwright.edits.patch import Intent, Patch
from weightwright.errors import WwError

TIMEOUT_S = 600


def declared(source: str) -> tuple[list[str], list[str]]:
    """Read the literal READS and ARTIFACTS lists without running the program."""
    tree = ast.parse(source)
    found: dict[str, list[str]] = {"READS": [], "ARTIFACTS": []}
    has_edit = False
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in found:
                value = ast.literal_eval(node.value)
                if not (isinstance(value, list) and all(isinstance(x, str) for x in value)):
                    raise WwError(f"{key} must be a literal list of strings")
                found[key] = value
        if isinstance(node, ast.FunctionDef) and node.name == "edit":
            has_edit = True
    if not has_edit:
        raise WwError("an edit program must define `def edit(api):`")
    return found["READS"], found["ARTIFACTS"]


# ---- child side ---------------------------------------------------------------------------------------------------
class ProgramAPI:
    def __init__(self, tensors: dict[str, torch.Tensor], artifacts_dir: Path, allowed_artifacts: list[str]):
        self._tensors = tensors
        self._artifacts_dir = artifacts_dir
        self._allowed = set(allowed_artifacts)

    def read(self, name: str) -> torch.Tensor:
        if name not in self._tensors:
            raise KeyError(f"{name} is not in READS")
        return self._tensors[name].float().clone()

    def artifact(self, name: str) -> dict[str, torch.Tensor]:
        if name not in self._allowed:
            raise KeyError(f"{name} is not in ARTIFACTS")
        return load_file(str(self._artifacts_dir / name))

    @staticmethod
    def rank1(tensor: str, u: torch.Tensor, v: torch.Tensor, scale: float = 1.0) -> Intent:
        return Intent(tensor, "rank1", {"u": u.float(), "v": v.float(), "scale": torch.tensor(float(scale))})

    @staticmethod
    def lowrank(tensor: str, U: torch.Tensor, V: torch.Tensor) -> Intent:
        return Intent(tensor, "lowrank", {"U": U.float(), "V": V.float()})

    @staticmethod
    def sparse(tensor: str, indices: torch.Tensor, values: torch.Tensor) -> Intent:
        return Intent(tensor, "sparse", {"indices": indices.long(), "values": values.float()})

    @staticmethod
    def dense(tensor: str, delta: torch.Tensor) -> Intent:
        return Intent(tensor, "dense", {"delta": delta.float()})

    @staticmethod
    def set_values(tensor: str, indices: torch.Tensor, values: torch.Tensor) -> Intent:
        return Intent(tensor, "set", {"indices": indices.long(), "values": values.float()})


def _child(workdir: Path) -> int:
    job = json.loads((workdir / "job.json").read_text(encoding="utf-8"))
    source = (workdir / "program.py").read_text(encoding="utf-8")
    tensors = (
        load_file(str(workdir / "reads.safetensors")) if (workdir / "reads.safetensors").exists() else {}
    )
    api = ProgramAPI(tensors, Path(job["artifacts_dir"]), job["artifacts"])
    scope: dict[str, Any] = {"__name__": "ww_edit_program", "torch": torch}
    exec(compile(source, "program.py", "exec"), scope)
    intents = scope["edit"](api)
    if not isinstance(intents, list) or not all(isinstance(i, Intent) for i in intents):
        raise TypeError(
            "edit(api) must return a list of intents made with api.rank1/lowrank/sparse/dense/set_values"
        )
    out, index = {}, []
    for n, i in enumerate(intents):
        index.append({"tensor": i.tensor, "kind": i.kind, "keys": sorted(i.data)})
        for k, v in i.data.items():
            out[f"{n}::{k}"] = v.detach().cpu().contiguous()
    save_file(out, str(workdir / "intents.safetensors"))
    (workdir / "intents.json").write_text(json.dumps(index), encoding="utf-8")
    return 0


# ---- parent side --------------------------------------------------------------------------------------------------
def run_program(
    source: str, weights: Any, artifacts_dir: str | Path | None = None, timeout: int = TIMEOUT_S
) -> Patch:
    """Run an edit program in a separate CPU-only process and return its intents as a patch."""
    reads, artifacts = declared(source)
    for name in reads:
        if name not in weights:
            raise WwError(f"READS names an unknown tensor: {name}")
    with tempfile.TemporaryDirectory(prefix="ww-edit-") as tmp:
        workdir = Path(tmp)
        (workdir / "program.py").write_text(source, encoding="utf-8")
        if reads:
            save_file(
                {n: weights[n].detach().to("cpu").contiguous() for n in reads},
                str(workdir / "reads.safetensors"),
            )
        job = {"artifacts_dir": str(Path(artifacts_dir or workdir).resolve()), "artifacts": artifacts}
        (workdir / "job.json").write_text(json.dumps(job), encoding="utf-8")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "WW_EDIT_PROGRAM": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "weightwright.edits.program", str(workdir)],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise WwError(
                f"edit program timed out after {timeout} s", fix="make the program cheaper"
            ) from exc
        if proc.returncode != 0:
            raise WwError(
                f"edit program failed:\n{(proc.stderr or proc.stdout)[-3000:]}", fix="fix the program"
            )
        index = json.loads((workdir / "intents.json").read_text(encoding="utf-8"))
        raw = load_file(str(workdir / "intents.safetensors"))
    intents = [
        Intent(e["tensor"], e["kind"], {k: raw[f"{n}::{k}"] for k in e["keys"]}) for n, e in enumerate(index)
    ]
    return Patch(intents, meta={"source": "edit_program", "reads": reads, "artifacts": artifacts})


if __name__ == "__main__":
    raise SystemExit(_child(Path(sys.argv[1])))
