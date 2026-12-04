"""Model registry (pinned revisions, file hashes, licence flags) and, later, loaders."""

from weightwright.models.registry import ModelEntry, check_teacher, get_model, load_registry

__all__ = ["ModelEntry", "check_teacher", "get_model", "load_registry"]
