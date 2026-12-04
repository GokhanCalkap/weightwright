"""Per-tensor merge rules for a base θ_b and a fine-tune θ_f (task vector τ = θ_f − θ_b).

A method sees one shared tensor at a time, in float32, and returns the merged float32 tensor. Interpolating methods
only need a coefficient λ per tensor (θ = θ_b + λτ, computed with ``torch.lerp`` so λ = 0 gives θ_b and λ = 1 gives
θ_f exactly); they are elementwise, so large tensors can be processed in row chunks.

``one_d`` decides 1-D tensors (norm weights, ``dt_bias``, ``A_log``, biases): ``merge`` (default) treats them like
the rest, ``base`` or ``ft`` copies them from one side (``docs/PLAN.md`` §5.4 "switchable"). ``A_log`` is stored as
log(A), so interpolating it is interpolation in log space.
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass
from pathlib import Path

from weightwright.errors import WwError
from weightwright.merge.checkpoint import layer_index

ONE_D = ("merge", "base", "ft")


@dataclass(frozen=True)
class Method:
    one_d: str = "merge"

    name = "method"
    elementwise = True

    def __post_init__(self):
        if self.one_d not in ONE_D:
            raise WwError(f"one_d must be one of {ONE_D}, got {self.one_d!r}")

    def params(self) -> dict:
        return {"one_d": self.one_d}

    def coefficient(self, key: str, n_layers: int) -> float:
        raise NotImplementedError

    def apply(self, key: str, wb, wf, n_layers: int):
        """Merged float32 tensor for one shared tensor (``wb``, ``wf`` float32, same shape)."""
        import torch

        if wb.ndim == 1 and self.one_d != "merge":
            return (wb if self.one_d == "base" else wf).clone()
        lam = self.coefficient(key, n_layers)
        return torch.lerp(wb, wf, lam)


@dataclass(frozen=True)
class WiseFT(Method):
    """WiSE-FT (Wortsman et al. 2022): θ = (1 − α)θ_b + αθ_f for every tensor."""

    alpha: float = 0.5
    name = "wise-ft"

    def __post_init__(self):
        super().__post_init__()
        if not 0.0 <= self.alpha <= 1.0:
            raise WwError(f"alpha must be in [0, 1], got {self.alpha}")

    def params(self) -> dict:
        return {"alpha": self.alpha, **super().params()}

    def coefficient(self, key: str, n_layers: int) -> float:
        return self.alpha


@dataclass(frozen=True)
class LiNeS(Method):
    """LiNeS (arXiv 2410.17146): λ grows linearly with depth, λ(ℓ) = α + β(ℓ − 1)/(L − 1) for block ℓ = 1..L.

    Shallow blocks stay close to the base (general features), deep blocks keep more of the fine-tune. Tensors
    outside the decoder blocks (embeddings, final norm, head, MTP, vision) get α. The single-task form used for
    repair is ``LiNeS.single_task(γ)``: α = γ, β = 1 − γ (the last block keeps the full fine-tune).
    """

    alpha: float = 0.5
    beta: float = 0.5
    name = "lines"

    def __post_init__(self):
        super().__post_init__()
        if not (0.0 <= self.alpha <= 1.0 and 0.0 <= self.alpha + self.beta <= 1.0):
            raise WwError(f"LiNeS needs α and α + β in [0, 1], got α={self.alpha}, β={self.beta}")

    @classmethod
    def single_task(cls, gamma: float, one_d: str = "merge") -> LiNeS:
        return cls(one_d=one_d, alpha=gamma, beta=1.0 - gamma)

    def params(self) -> dict:
        return {"alpha": self.alpha, "beta": self.beta, **super().params()}

    def coefficient(self, key: str, n_layers: int) -> float:
        i = layer_index(key)
        if i is None or n_layers <= 1:
            return self.alpha
        return self.alpha + self.beta * i / (n_layers - 1)


LAMBDA_RANGE = (-1.0, 2.0)  # scales outside [0, 1] extrapolate past one end (allowed, recorded)


@functools.lru_cache(maxsize=512)
def _regex(pattern: str) -> re.Pattern:
    return re.compile(pattern)


@dataclass(frozen=True)
class Rule:
    """One line of a ``scales`` spec: a tensor matches when the regex (searched in its layout-free key, e.g.
    ``text:layers.3.mlp.up_proj.weight``) matches and its decoder block is in ``layers``; either may be omitted."""

    alpha: float
    match: str | None = None
    layers: tuple[int, ...] | None = None
    note: str = ""
    # Finer than one λ per tensor, 2-D tensors only (``weightwright.merge.fine``):
    top: tuple[int, float] | None = None  # (r, α_top): the top-r singular directions of τ get α_top
    rows: tuple[tuple[int, ...], float] | None = None  # (sorted row indices, α_rows): these rows get α_rows
    rows_file: str = ""  # where the row list came from (recorded)

    def matches(self, key: str) -> bool:
        if self.match is not None and not _regex(self.match).search(key):
            return False
        return self.layers is None or layer_index(key) in self.layers

    @property
    def fine(self) -> bool:
        return self.top is not None or self.rows is not None

    def to_json(self) -> dict:
        d: dict = {"alpha": self.alpha}
        if self.match is not None:
            d["match"] = self.match
        if self.layers is not None:
            d["layers"] = list(self.layers)
        if self.top is not None:
            d["top"] = {"r": self.top[0], "alpha": self.top[1]}
        if self.rows is not None:
            d["rows"] = {"ids": list(self.rows[0]), "alpha": self.rows[1]}
            if self.rows_file:
                d["rows"]["ids_file"] = self.rows_file
        if self.note:
            d["note"] = self.note
        return d


def _parse_top(i: int, top: object) -> tuple[int, float]:
    if not isinstance(top, dict) or set(top) != {"r", "alpha"}:
        raise WwError(f'rule {i}: \'top\' must be {{"r": int, "alpha": λ}}, got {top!r}')
    r = top["r"]
    if isinstance(r, bool) or not isinstance(r, int) or r < 1:
        raise WwError(f"rule {i}: 'top.r' must be a positive integer, got {r!r}")
    return r, float(top["alpha"])


def _parse_rows(i: int, rows: object, base_dir: Path | None) -> tuple[tuple[int, ...], float, str]:
    if not isinstance(rows, dict) or "alpha" not in rows or set(rows) - {"ids", "ids_file", "alpha"}:
        raise WwError(f'rule {i}: \'rows\' must be {{"ids": [..] or "ids_file": path, "alpha": λ}}')
    if ("ids" in rows) == ("ids_file" in rows):
        raise WwError(f"rule {i}: 'rows' needs exactly one of 'ids' and 'ids_file'")
    name = str(rows.get("ids_file") or "")
    ids = rows.get("ids")
    if "ids_file" in rows:
        path = Path(name)
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        if not path.is_file():
            raise WwError(f"rule {i}: rows.ids_file {path} not found")
        ids = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or not ids:
        raise WwError(f"rule {i}: 'rows' ids must be a non-empty list of row indices")
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in ids):
        raise WwError(f"rule {i}: 'rows' ids must be non-negative integers")
    return tuple(sorted(set(ids))), float(rows["alpha"]), name


@dataclass(frozen=True)
class Scales(Method):
    """Per-component scales of the task vector: θ = θ_b + λ(key)·τ, where λ comes from the first rule that matches
    the tensor, else ``default``. WiSE-FT is the spec with no rules; LiNeS is one rule per block. Written by an
    editor (or a search) as a JSON spec::

        {"default": 0.3, "one_d": "merge",
         "rules": [{"match": "mlp\\\\.", "layers": [20, 21, 22], "alpha": 0.8, "note": "why"}]}
    """

    default: float = 0.0
    rules: tuple[Rule, ...] = ()
    name = "scales"

    def __post_init__(self):
        super().__post_init__()
        lo, hi = LAMBDA_RANGE
        scales = [self.default, *(r.alpha for r in self.rules)]
        scales += [r.top[1] for r in self.rules if r.top is not None]
        scales += [r.rows[1] for r in self.rules if r.rows is not None]
        for a in scales:
            if not lo <= a <= hi:
                raise WwError(f"scale {a} outside {LAMBDA_RANGE}")
        for r in self.rules:
            if r.match is None and r.layers is None:
                raise WwError("a rule needs 'match' or 'layers' (use 'default' for everything else)")
            if r.match is not None:
                try:
                    _regex(r.match)
                except re.error as exc:
                    raise WwError(f"bad regex {r.match!r}: {exc}") from exc

    @classmethod
    def from_spec(cls, spec: dict, base_dir: str | Path | None = None) -> Scales:
        """``base_dir``: folder a relative ``rows.ids_file`` is read from (the spec file's folder)."""
        known = {"default", "rules", "one_d", "note"}
        extra = set(spec) - known
        if extra:
            raise WwError(
                f"unknown keys in the scales spec: {sorted(extra)}", fix=f"allowed: {sorted(known)}"
            )
        base_dir = None if base_dir is None else Path(base_dir)
        rules = []
        for i, r in enumerate(spec.get("rules") or []):
            bad = set(r) - {"alpha", "match", "layers", "note", "top", "rows"}
            if bad or "alpha" not in r:
                raise WwError(
                    f"rule {i}: needs 'alpha', may have 'match', 'layers', 'note', 'top', 'rows'; got {sorted(r)}"
                )
            layers = r.get("layers")
            rows = _parse_rows(i, r["rows"], base_dir) if "rows" in r else None
            rules.append(
                Rule(
                    alpha=float(r["alpha"]),
                    match=r.get("match"),
                    layers=None if layers is None else tuple(int(x) for x in layers),
                    note=str(r.get("note", "")),
                    top=_parse_top(i, r["top"]) if "top" in r else None,
                    rows=None if rows is None else (rows[0], rows[1]),
                    rows_file="" if rows is None else rows[2],
                )
            )
        if "default" not in spec:
            raise WwError("the scales spec needs 'default' (the scale for tensors no rule matches)")
        return cls(one_d=spec.get("one_d", "merge"), default=float(spec["default"]), rules=tuple(rules))

    def params(self) -> dict:
        return {"default": self.default, "rules": [r.to_json() for r in self.rules], **super().params()}

    def rule_for(self, key: str) -> int | None:
        for i, r in enumerate(self.rules):
            if r.matches(key):
                return i
        return None

    def coefficient(self, key: str, n_layers: int) -> float:
        i = self.rule_for(key)
        return self.default if i is None else self.rules[i].alpha

    def plan(self, key: str, ndim: int) -> tuple[float, tuple | None, tuple | None]:
        """What happens to one tensor: ``(λ, top, rows)``. ``top`` and ``rows`` are None unless the tensor is 2-D
        and its rule has them. Two tensors with equal plans get the same arithmetic, so the tuple also serves as
        the signature of a tensor's state when variants are swapped in a loaded model."""
        if ndim == 1 and self.one_d != "merge":
            return (0.0 if self.one_d == "base" else 1.0), None, None
        i = self.rule_for(key)
        if i is None:
            return self.default, None, None
        r = self.rules[i]
        if ndim != 2:
            return r.alpha, None, None
        return r.alpha, r.top, r.rows

    def coverage(
        self, keys: list[str], n_layers: int, shapes: dict[str, tuple[int, ...]] | None = None
    ) -> dict:
        """How many shared tensors each rule takes (first match wins). A rule that takes none is an error: it is
        almost always a typo in the regex or the layer list. With ``shapes`` (by key), a rule with ``top`` or
        ``rows`` must take at least one 2-D tensor, and its rank and row indices must fit every 2-D tensor it
        takes."""
        counts = [0] * len(self.rules)
        two_d = [0] * len(self.rules)
        n_default = 0
        for k in keys:
            i = self.rule_for(k)
            if i is None:
                n_default += 1
                continue
            counts[i] += 1
            r = self.rules[i]
            if shapes is None or not r.fine or len(shapes[k]) != 2:
                continue
            two_d[i] += 1
            m, n = shapes[k]
            if r.top is not None and r.top[0] > min(m, n):
                raise WwError(f"rule {i}: top.r={r.top[0]} is larger than min{(m, n)} of {k}")
            if r.rows is not None and r.rows[0][-1] >= m:
                raise WwError(f"rule {i}: row index {r.rows[0][-1]} is outside {k} ({m} rows)")
        empty = [i for i, c in enumerate(counts) if c == 0]
        if empty:
            raise WwError(
                f"rules {empty} match no tensor (earlier rules may take them)",
                fix="check the regex against `ww merge stats` keys, e.g. text:layers.3.mlp.up_proj.weight",
            )
        if shapes is not None:
            unused = [i for i, r in enumerate(self.rules) if r.fine and two_d[i] == 0]
            if unused:
                raise WwError(f"rules {unused} have 'top' or 'rows' but take no 2-D tensor")
        return {"per_rule": counts, "default": n_default}


METHODS = {"wise-ft": WiseFT, "lines": LiNeS, "scales": Scales}
