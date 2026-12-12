"""Model-editable conversation transcript (`transcript.json`).

In Freehand, automatic context compaction is OFF by default. Instead, the
conversation transcript lives on disk as a JSON file that the agent itself can
inspect, prune, or reorganize via bash. Before each LLM turn, the harness
reloads `transcript.json` safely, falling back to the last known-good snapshot
if the model accidentally writes invalid JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class TranscriptStore:
    """Persists and reloads OpenAI-style chat messages in `transcript.json`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._last_valid: list[dict[str, Any]] = []

    def initialize(self, system_prompt: str, user_task: str) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_task},
        ]
        self.save(messages)
        return messages

    def save(self, messages: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(messages, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)
        self._last_valid = list(messages)

    def reload(self) -> tuple[list[dict[str, Any]], str | None]:
        """Reloads `transcript.json` from disk.

        Returns `(messages, warning)`. If the agent corrupted the file while
        editing its own memory, we restore the last valid snapshot and return a
        short warning so the agent can recover cleanly.
        """
        if not self.path.exists():
            return list(self._last_valid), None

        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.save(self._last_valid)
            return list(self._last_valid), (
                f"[transcript] Invalid JSON in {self.path.name} ({exc}); "
                "restored previous snapshot."
            )

        if not isinstance(raw, list) or not all(
            isinstance(m, dict) and "role" in m for m in raw
        ):
            self.save(self._last_valid)
            return list(self._last_valid), (
                f"[transcript] {self.path.name} must be a list of message dicts "
                "with a 'role' key; restored previous snapshot."
            )

        self._last_valid = raw
        return list(raw), None
