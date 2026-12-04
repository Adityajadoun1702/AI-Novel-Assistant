import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..entity_registry import KnownNames
from ..integrations.gemini_errors import (
    is_daily_quota_error,
    is_fatal_error,
    should_split_request,
)
from ..schemas.common import ExtractionProvenance, SourceEvidence
from ..schemas.entity import (
    CompactEntityResponse,
    EntityExtractionResponse,
    EntityMention,
)
from .rule_tagger import PRONOUNS, find_occurrences, find_pronouns

MAX_SPLIT_DEPTH = 6

# Cheap guards that used to be prose rules in the prompt. Enforcing them here
# costs no tokens.
_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to", "for", "with",
    "head", "eyes", "eye", "stomach", "hand", "hands", "face", "arm", "arms", "leg",
    "legs", "mouth", "lips", "hair", "finger", "fingers", "shoulder", "shoulders",
    "chest", "back", "time", "moment", "period", "second", "today", "tomorrow",
    "yesterday", "morning", "evening", "night",
})


@dataclass
class Unit:
    """One chunk (or a slice of one) with the segments to send to the model."""
    chunk: object
    segments: list

    @property
    def estimated_tokens(self) -> int:
        return sum(max(1, len(s["text"]) // 4) + 4 for s in self.segments)


@dataclass
class ExtractionOutcome:
    records: dict = field(default_factory=dict)    # chunk_id -> [EntityMention]
    warnings: dict = field(default_factory=dict)   # chunk_id -> [str]
    failed: dict = field(default_factory=dict)     # chunk_id -> error text

    def add(self, chunk_id, records, warnings):
        self.records.setdefault(chunk_id, []).extend(records)
        self.warnings.setdefault(chunk_id, []).extend(warnings)

    def fail(self, chunk_id, error):
        self.failed.setdefault(chunk_id, error)

    def finalize(self, units):
        # A chunk is all-or-nothing: drop partial results of failed chunks and
        # make sure every requested chunk has an entry.
        for chunk_id in self.failed:
            self.records.pop(chunk_id, None)
        for unit in units:
            if unit.chunk.chunk_id not in self.failed:
                self.records.setdefault(unit.chunk.chunk_id, [])
                self.warnings.setdefault(unit.chunk.chunk_id, [])
        return self


class EntityExtractor:
    """LLM identifies mention semantics; Python resolves IDs, offsets, pronouns
    and already-known names."""

    task = "entity"
    prompt_version = "entity_v6"

    def __init__(self, llm, prompt_dir=None, pronouns="python", known_names=None,
                 max_known_in_prompt=60):
        if pronouns not in {"python", "off"}:
            raise ValueError("pronouns must be 'python' or 'off'")
        self.llm = llm
        self.pronouns = pronouns
        self.known = known_names if known_names is not None else KnownNames(enabled=False)
        self.max_known_in_prompt = max_known_in_prompt
        self.prompt_path = (
            Path(prompt_dir) / "entity.md" if prompt_dir
            else Path(__file__).parents[1] / "prompts" / "entity.md"
        )
        self._prompt = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def extract_units(self, units, *, document_id, normalized_text, run_id,
                      extraction_version) -> ExtractionOutcome:
        """One request for all units; on bad/truncated output, split and retry.

        Daily-quota and fatal configuration errors propagate to the caller.
        Transient errors (already retried by the adapter) fail only these chunks.
        """
        ctx = dict(document_id=document_id, normalized_text=normalized_text,
                   run_id=run_id, extraction_version=extraction_version)
        outcome = ExtractionOutcome()
        units = list(units)
        self._process(units, ctx, outcome, depth=0)
        return outcome.finalize(units)

    def extract(self, *, chunk, segments, document_id, normalized_text, run_id,
                extraction_version) -> EntityExtractionResponse:
        """Single-chunk API kept for the legacy ExtractionPipeline."""
        outcome = self.extract_units(
            [Unit(chunk, list(segments))], document_id=document_id,
            normalized_text=normalized_text, run_id=run_id,
            extraction_version=extraction_version,
        )
        if chunk.chunk_id in outcome.failed:
            raise RuntimeError(outcome.failed[chunk.chunk_id])
        records = sorted(outcome.records[chunk.chunk_id], key=lambda r: (
            r.source_evidence[0].start_offset, r.source_evidence[0].end_offset, r.mention_id))
        return EntityExtractionResponse(
            records=records, warnings=outcome.warnings[chunk.chunk_id])

    # ------------------------------------------------------------------
    # Request handling
    # ------------------------------------------------------------------
    def _process(self, units, ctx, outcome, depth):
        try:
            by_chunk, warnings = self._request(units, ctx)
        except Exception as exc:  # noqa: BLE001
            if is_daily_quota_error(exc) or is_fatal_error(exc):
                raise
            if depth < MAX_SPLIT_DEPTH and should_split_request(exc):
                halves = self._split(units)
                if halves:
                    for half in halves:
                        self._process(half, ctx, outcome, depth + 1)
                    return
            message = f"{type(exc).__name__}: {exc}"
            for unit in units:
                outcome.fail(unit.chunk.chunk_id, message)
            return
        for chunk_id, records in by_chunk.items():
            outcome.add(chunk_id, records, warnings.get(chunk_id, []))

    @staticmethod
    def _split(units):
        if len(units) > 1:
            mid = len(units) // 2
            return [units[:mid], units[mid:]]
        unit = units[0]
        if len(unit.segments) > 1:
            mid = len(unit.segments) // 2
            return [[Unit(unit.chunk, unit.segments[:mid])],
                    [Unit(unit.chunk, unit.segments[mid:])]]
        return None

    def _system_prompt(self):
        if self._prompt is None:
            self._prompt = self.prompt_path.read_text(encoding="utf-8")
        return self._prompt

    def _request(self, units, ctx):
        normalized_text = ctx["normalized_text"]
        entries = []  # index (1-based) -> (chunk, segment)
        lines = []
        for unit in units:
            for segment in unit.segments:
                ref = segment["source_ref"]
                text = normalized_text[ref["source_start"]:ref["source_end"]]
                if text != segment["text"]:
                    raise ValueError(f"Source text mismatch for segment {segment['segment_id']}")
                entries.append((unit.chunk, segment))
                lines.append(f"[{len(entries)}] " + text.replace("\n", " "))

        names = self.known.prompt_names(self.max_known_in_prompt)
        user_prompt = "\n".join(lines)
        if names:
            user_prompt = "ALREADY HANDLED: " + ", ".join(names) + "\n\n" + user_prompt

        response = self.llm.generate_structured(
            system_prompt=self._system_prompt(),
            user_prompt=user_prompt,
            response_schema=CompactEntityResponse,
            temperature=0.0,
        )
        if not isinstance(response, CompactEntityResponse):
            response = CompactEntityResponse.model_validate(response)

        records_by_chunk = {u.chunk.chunk_id: [] for u in units}
        warnings_by_chunk = {u.chunk.chunk_id: [] for u in units}
        taken = {}   # (chunk_id, segment_id) -> [(start, end)]
        seen = set()

        for mention in response.mentions:
            if not 1 <= mention.seg <= len(entries):
                # Cannot attribute to a chunk; attach to the first one.
                first = units[0].chunk.chunk_id
                warnings_by_chunk[first].append(
                    f"Skipped mention {mention.text!r}: model returned unknown segment {mention.seg}")
                continue
            chunk, segment = entries[mention.seg - 1]
            bucket = warnings_by_chunk[chunk.chunk_id]
            surface = mention.text
            if surface.casefold() in PRONOUNS:
                continue  # pronouns are handled by Python, not the model
            error = self._candidate_error(mention)
            if error:
                bucket.append(f"Skipped mention {surface!r}: {error}")
                continue
            positions = find_occurrences(segment["text"], surface)
            if not positions:
                bucket.append(
                    f"Skipped mention {surface!r}: exact surface text not found "
                    f"in segment {segment['segment_id']}")
                continue
            for position in positions:
                key = (chunk.chunk_id, segment["segment_id"], position, mention.type)
                if key in seen:
                    continue
                seen.add(key)
                record = self._record(
                    ctx, chunk, segment, position, surface, mention.type, mention.kind,
                    method="hybrid")
                records_by_chunk[chunk.chunk_id].append(record)
                taken.setdefault((chunk.chunk_id, segment["segment_id"]), []).append(
                    (position, position + len(surface)))

        # Zero-token additions: known names, then pronouns.
        matcher = self.known.matcher() if self.known.enabled else None
        known_types = self.known.usable() if matcher else {}
        for chunk, segment in entries:
            spans = taken.setdefault((chunk.chunk_id, segment["segment_id"]), [])
            found = []
            if matcher:
                for start, end, surface in matcher.find(segment["text"]):
                    found.append((start, end, surface, known_types[surface], "proper_name"))
            if self.pronouns == "python":
                for start, end, surface in find_pronouns(segment["text"]):
                    found.append((start, end, surface, "person", "pronoun"))
            for start, end, surface, entity_type, kind in sorted(found):
                if any(start < e and s < end for s, e in spans):
                    continue  # model already covered this span
                spans.append((start, end))
                records_by_chunk[chunk.chunk_id].append(self._record(
                    ctx, chunk, segment, start, surface, entity_type, kind,
                    method="rule_based"))

        for records in records_by_chunk.values():
            records.sort(key=lambda r: (r.source_evidence[0].start_offset,
                                        r.source_evidence[0].end_offset, r.mention_id))
        return records_by_chunk, warnings_by_chunk

    # ------------------------------------------------------------------
    def _record(self, ctx, chunk, segment, position, surface, entity_type, kind, method):
        ref = segment["source_ref"]
        start = ref["source_start"] + position
        end = start + len(surface)
        if ctx["normalized_text"][start:end] != surface:
            raise ValueError("Resolved mention does not match normalized source")
        document_id = ctx["document_id"]
        stable_key = (f"{document_id}|{chunk.chunk_id}|{segment['segment_id']}|"
                      f"{start}|{end}|{entity_type}")
        mention_id = "MENTION_" + hashlib.sha256(stable_key.encode("utf-8")).hexdigest()[:16].upper()
        evidence = SourceEvidence(
            document_id=document_id, chunk_id=chunk.chunk_id,
            paragraph_ids=[segment["paragraph_id"]], segment_ids=[segment["segment_id"]],
            start_offset=start, end_offset=end, exact_text=surface)
        llm_made = method == "hybrid"
        provenance = ExtractionProvenance(
            method=method,
            provider=getattr(self.llm, "provider", "unknown") if llm_made else None,
            model=getattr(self.llm, "model", "unknown") if llm_made else None,
            prompt_version=self.prompt_version if llm_made else None,
            extraction_version=str(ctx["extraction_version"]),
            extraction_run_id=ctx["run_id"], confidence=None)
        return EntityMention(
            mention_id=mention_id, document_id=document_id, chunk_id=chunk.chunk_id,
            surface_text=surface, normalized_text=surface, entity_type=entity_type,
            mention_kind=kind, source_evidence=[evidence], provenance=provenance)

    @staticmethod
    def _candidate_error(mention):
        surface = mention.text
        if re.search(r"[\r\n.!?\"“”]", surface):
            return "the output is a sentence or dialogue fragment, not a mention"
        if len(surface.split()) > 6:
            return "the output is too long to be a minimal entity mention"
        if surface.casefold() in _STOPWORDS:
            return "generic word or body part, not an entity"
        if mention.type == "other" and mention.kind == "description":
            return "generic descriptions are not specific entity mentions"
        return None
