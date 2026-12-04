"""Deterministic (zero-token) mention finders: pronouns and already-known names."""
from __future__ import annotations

import re

# Personal pronouns only. "it" is deliberately excluded (it refers to objects far
# more often than to story entities). Matching is case-insensitive except for "I".
PRONOUNS = frozenset({
    "i", "me", "my", "mine", "myself",
    "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself",
    "he", "him", "his", "himself",
    "she", "her", "hers", "herself",
    "they", "them", "their", "theirs", "themselves",
})

_CLITIC = r"(?:s|m|d|ll|ve|re)"
# After a token: no word character or hyphen, and either no apostrophe + letter,
# or a contraction clitic (I'm, he's, they're).
_PRONOUN_AFTER = rf"(?![\w-])(?:(?!['’]\w)|(?=['’]{_CLITIC}\b))"
_PRONOUN_RE = re.compile(
    r"(?<![\w'’-])(?:I|(?i:"
    + "|".join(sorted((p for p in PRONOUNS if p != "i"), key=len, reverse=True))
    + r"))"
    + _PRONOUN_AFTER
)

# A name may be followed by a possessive 's ("Horikita's") but not other
# apostrophe/word continuations.
_NAME_AFTER = r"(?![\w-])(?:(?!['’]\w)|(?=['’]s\b))"


def find_pronouns(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group()) for m in _PRONOUN_RE.finditer(text)]


class NameMatcher:
    """Finds exact whole-token occurrences of a fixed set of names."""

    def __init__(self, names):
        ordered = sorted({n for n in names if n}, key=len, reverse=True)
        self._regex = None
        if ordered:
            self._regex = re.compile(
                r"(?<![\w'’-])(?:" + "|".join(re.escape(n) for n in ordered) + r")"
                + _NAME_AFTER
            )

    def find(self, text: str) -> list[tuple[int, int, str]]:
        if self._regex is None:
            return []
        return [(m.start(), m.end(), m.group()) for m in self._regex.finditer(text)]


def find_occurrences(text: str, surface: str) -> list[int]:
    """Start offsets of whole-token matches of one surface (possessive-aware)."""
    if not surface:
        return []
    pattern = re.compile(r"(?<![\w'’-])" + re.escape(surface) + _NAME_AFTER)
    return [m.start() for m in pattern.finditer(text)]
