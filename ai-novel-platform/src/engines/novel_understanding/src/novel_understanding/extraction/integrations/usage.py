"""Thread-safe token/request accounting shared by all LLM adapters.

Gemini reports real counts via ``usage_metadata``; other adapters record
character-based estimates (about 4 characters per token) and mark them as such.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path


def estimate_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


class UsageTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests = 0          # responses received
        self.attempts = 0          # HTTP attempts, including retried ones
        self.prompt_tokens = 0
        self.output_tokens = 0
        self.thinking_tokens = 0   # billed as output by most providers
        self.cached_tokens = 0
        self.estimated = False
        self._log_path: Path | None = None

    def attach_log(self, path) -> None:
        """Append one JSON line per response to ``path`` (survives crashes)."""
        with self._lock:
            self._log_path = Path(path)
            self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def record_attempt(self) -> None:
        with self._lock:
            self.attempts += 1

    def record(self, *, prompt_tokens=0, output_tokens=0, thinking_tokens=0,
               cached_tokens=0, estimated=False) -> None:
        entry = {
            "prompt_tokens": int(prompt_tokens or 0),
            "output_tokens": int(output_tokens or 0),
            "thinking_tokens": int(thinking_tokens or 0),
            "cached_tokens": int(cached_tokens or 0),
            "estimated": bool(estimated),
        }
        with self._lock:
            self.requests += 1
            self.prompt_tokens += entry["prompt_tokens"]
            self.output_tokens += entry["output_tokens"]
            self.thinking_tokens += entry["thinking_tokens"]
            self.cached_tokens += entry["cached_tokens"]
            self.estimated = self.estimated or entry["estimated"]
            if self._log_path is not None:
                with self._log_path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(json.dumps(entry) + "\n")

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "requests": self.requests,
                "attempts": self.attempts,
                "prompt_tokens": self.prompt_tokens,
                "output_tokens": self.output_tokens,
                "thinking_tokens": self.thinking_tokens,
                "cached_tokens": self.cached_tokens,
                "estimated": self.estimated,
            }
