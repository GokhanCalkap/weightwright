"""Fine-tune repair and merging over checkpoint pairs (M6, ``docs/PLAN.md`` §5.4).

Own code (mergekit is LGPL-3.0 and does not support Qwen3.5). Everything streams tensor by tensor:

- ``checkpoint``: read a checkpoint folder lazily and give each tensor a layout-free key.
- ``pair``: match a base and a fine-tune by key (``model.language_model.*`` vs ``model.*``, missing MTP or vision
  tensors, F32 vs BF16) and report what differs.
- ``methods``: per-tensor merge rules (WiSE-FT, LiNeS, per-component scales from a spec).
- ``stats``: where the fine-tune changed the base (norms and spectra of the task vector per tensor).
- ``writer``: write the merged model in the base's layout, with a record of inputs and output hashes.
"""

from weightwright.merge.checkpoint import CheckpointReader, canonical_key, layer_index
from weightwright.merge.methods import LiNeS, Method, Rule, Scales, WiseFT
from weightwright.merge.pair import PairPlan, plan_pair
from weightwright.merge.writer import merge_checkpoints

__all__ = [
    "CheckpointReader",
    "LiNeS",
    "Method",
    "PairPlan",
    "Rule",
    "Scales",
    "WiseFT",
    "canonical_key",
    "layer_index",
    "merge_checkpoints",
    "plan_pair",
]
