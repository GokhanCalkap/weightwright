"""The ``weightwright`` tool: repair a fine-tuned model by editing its weights, for any compatible pair.

The research code (``ww``) measured this method on fixed models and benchmarks. This package offers the same steps for
a user's own base model, fine-tune and tasks, on top of the same engine (``weightwright.merge``, ``repair.probe``):

- ``compare``: do the two checkpoints match, and where did the fine-tune change the base?
- ``evaluate``: answers of any number of models on the user's tasks, graded, with paired differences.
- ``probe``: which components carry the fine-tune's gain and which its damage (forward passes only).
- ``search``: try a fixed family of recipes without an LLM. ``propose``: ask an LLM editor for recipes.
- ``apply``: write the edited model as a normal Hugging Face folder with a record. ``verify``: check that record.
"""

from weightwright.tool.building import apply, plan, verify
from weightwright.tool.comparison import compare
from weightwright.tool.editor import propose
from weightwright.tool.evaluation import evaluate
from weightwright.tool.mapping import probe
from weightwright.tool.recipes import load_recipe, wise_ft
from weightwright.tool.searching import search
from weightwright.tool.tasks import load_tasks

__all__ = [
    "apply",
    "compare",
    "evaluate",
    "load_recipe",
    "load_tasks",
    "plan",
    "probe",
    "propose",
    "search",
    "verify",
    "wise_ft",
]
