"""Weightwright: repair a fine-tuned language model by editing its weights, without training.

The tool's functions are available here (``weightwright.compare``, ``evaluate``, ``probe``, ``search``, ``propose``,
``apply``, ``verify``); they are imported on first use. The research code behind the published result is in the
subpackages and the ``ww`` command.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("weightwright")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0.0.0+unknown"

_TOOL = ("apply", "compare", "evaluate", "load_recipe", "load_tasks", "plan", "probe", "propose", "search", "verify",
         "wise_ft")  # fmt: skip
__all__ = ["__version__", *_TOOL]


def __getattr__(name: str):
    if name in _TOOL:
        from weightwright import tool

        return getattr(tool, name)
    raise AttributeError(f"module 'weightwright' has no attribute {name!r}")
