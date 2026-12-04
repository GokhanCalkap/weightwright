"""Standard command output.

Every command prints a short human summary, one JSON block and a "Next:" line, so an agent that does not know
the field can always tell what happened and what to run next.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CommandResult:
    command: str
    ok: bool
    summary: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    next_step: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "ok": self.ok,
            "data": self.data,
            "next": self.next_step,
        }

    def render(self, json_only: bool = False) -> str:
        block = json.dumps(self.to_json(), indent=2, ensure_ascii=False, default=str)
        if json_only:
            return block
        lines = [f"ww {self.command}: {'OK' if self.ok else 'FAILED'}"]
        lines += [f"  {s}" for s in self.summary]
        lines += ["", "```json", block, "```"]
        lines.append(f"Next: {self.next_step}" if self.next_step else "Next: (nothing required)")
        return "\n".join(lines)
