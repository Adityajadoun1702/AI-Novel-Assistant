"""Run-wide (and optionally series-wide) registry of confirmed proper names.

Once a proper name has been seen enough times with one consistent entity type,
Python tags every later occurrence for free and the model is told not to return
it again. This cuts output tokens, and across volumes of a series it removes
most name extraction entirely.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from .extractors.rule_tagger import NameMatcher

TAGGABLE_TYPES = frozenset({"person", "place", "organization", "group", "animal"})
REGISTRY_VERSION = 1


class KnownNames:
    def __init__(self, min_count: int = 2, enabled: bool = True):
        self.min_count = max(1, int(min_count))
        self.enabled = enabled
        self._counts: dict[str, dict[str, int]] = {}
        self._lock = threading.Lock()
        self._matcher = None
        self._matcher_key = None

    # -- observation -----------------------------------------------------
    def observe(self, surface: str, entity_type: str, count: int = 1) -> None:
        if not self.enabled or entity_type not in TAGGABLE_TYPES:
            return
        if len(surface) < 3 or not surface[0].isupper():
            return
        with self._lock:
            by_type = self._counts.setdefault(surface, {})
            by_type[entity_type] = by_type.get(entity_type, 0) + count

    # -- queries ---------------------------------------------------------
    def usable(self) -> dict[str, str]:
        """surface -> type for names seen >= min_count times with ONE type."""
        if not self.enabled:
            return {}
        with self._lock:
            out = {}
            for surface, by_type in self._counts.items():
                if len(by_type) == 1:
                    entity_type, count = next(iter(by_type.items()))
                    if count >= self.min_count:
                        out[surface] = entity_type
            return out

    def prompt_names(self, limit: int = 60) -> list[str]:
        if not self.enabled:
            return []
        usable = self.usable()
        with self._lock:
            ranked = sorted(
                usable, key=lambda n: (-sum(self._counts[n].values()), n)
            )
        return ranked[:limit]

    def matcher(self) -> NameMatcher:
        usable = self.usable()
        key = frozenset(usable)
        if self._matcher is None or key != self._matcher_key:
            self._matcher = NameMatcher(usable)
            self._matcher_key = key
        return self._matcher

    def __len__(self) -> int:
        return len(self.usable())

    # -- persistence -----------------------------------------------------
    def to_dict(self) -> dict:
        with self._lock:
            return {"version": REGISTRY_VERSION, "names": self._counts}

    def merge_file(self, path) -> int:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        names = data.get("names", {})
        merged = 0
        for surface, by_type in names.items():
            for entity_type, count in by_type.items():
                self.observe(surface, entity_type, int(count))
                merged += 1
        return merged
