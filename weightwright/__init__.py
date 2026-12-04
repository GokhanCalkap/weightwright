"""Weightwright: a weight-space programming toolkit.

An editor LLM agent reads, diagnoses and edits a student model's weights by reasoning, without gradient
training. Every change is measured and every claim is backed by saved data. See docs/PLAN.md.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("weightwright")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
