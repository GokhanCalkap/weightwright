"""Errors that explain the fix."""

from __future__ import annotations


class WwError(Exception):
    """A user-facing error. ``fix`` tells the agent or user what to do next."""

    def __init__(self, message: str, fix: str | None = None):
        super().__init__(message)
        self.message = message
        self.fix = fix

    def __str__(self) -> str:
        if self.fix:
            return f"{self.message}\nFix: {self.fix}"
        return self.message


class IntegrityError(WwError):
    """A hash, checksum or event-chain check failed."""


class SealedError(WwError):
    """Something tried to read a sealed split before campaign end."""


class LicenceError(WwError):
    """A model or teacher may not be used for this purpose under its licence flag."""
