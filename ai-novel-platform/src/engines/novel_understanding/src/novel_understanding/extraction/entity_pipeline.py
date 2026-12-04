import json
import uuid
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import threading

from .adapters.preprocessing import PreprocessingAdapter
from .entity_registry import KnownNames
from .extractors.entity import EntityExtractor, Unit
from .integrations.gemini_errors import is_daily_quota_error, is_fatal_error
from .schemas.entity import EntityExtractionResponse
from .storage_output import OutputWriter
from .validation import EvidenceValidator

DEFAULT_MAX_REQUEST_TOKENS = 4000


def _is_daily_quota_error(exc):
    """Compatibility alias for the shared Gemini quota classifier."""
    return is_daily_quota_error(exc)


def build_groups(units, max_tokens, max_segments=None):
    """Greedily pack whole chunks into requests of at most ``max_tokens``.

    A chunk is never split here (so a request failure maps cleanly to chunks);
    a chunk bigger than the budget simply gets a request of its own.
    """
    groups, current, tokens, segments = [], [], 0, 0
    for unit in units:
        size, count = unit.estimated_tokens, len(unit.segments)
        too_big = tokens + size > max_tokens
        too_many = bool(max_segments) and segments + count > max_segments
        if current and (too_big or too_many):
            groups.append(current)
            current, tokens, segments = [], 0, 0
        current.append(unit)
        tokens += size
        segments += count
    if current:
        groups.append(current)
    return groups


class EntityExtractionPipeline:
    """Entity-only extraction: few large requests, resumable chunk outputs."""

    def __init__(
        self,
        llm,
        input_adapter=None,
        segments_per_request=None,
        max_request_tokens=DEFAULT_MAX_REQUEST_TOKENS,
        workers=1,
        pronouns="python",
        use_known_names=True,
        min_name_count=2,
        known_entities_path=None,
    ):
        if segments_per_request is not None and segments_per_request < 1:
            raise ValueError("segments_per_request must be at least 1")
        if max_request_tokens < 200:
            raise ValueError("max_request_tokens must be at least 200")
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self.llm = llm
        self.adapter = input_adapter or PreprocessingAdapter()
        self.evidence_validator = EvidenceValidator()
        self.writer = OutputWriter()
        self.segments_per_request = segments_per_request
        self.max_request_tokens = max_request_tokens
        self.workers = workers
        self.pronouns = pronouns
        self.use_known_names = use_known_names
        self.min_name_count = min_name_count
        self.known_entities_path = known_entities_path

    # ------------------------------------------------------------------
    def run(self, input_dir, output_dir=None, document_id=None, version=2,
            max_chunks=None, resume=False):
        data = self.adapter.load(input_dir, document_id)
        input_root = Path(data.input_dir)
        shared_root = Path(output_dir).resolve() if output_dir else input_root.parent.parent
        output_root = shared_root / data.document_id / f"extraction_v{version}"

        if output_root.exists() and not resume:
            raise FileExistsError(
                f"{output_root} already exists. Choose another --version, "
                "or pass --resume to continue this run.")
        if resume and not output_root.exists():
            raise FileNotFoundError(
                f"Cannot resume: {output_root} does not exist. Start without --resume.")

        chunks = data.chunks[:max_chunks] if max_chunks else data.chunks
        segment_by_id = {item["segment_id"]: item for item in data.segments}

        if resume:
            manifest_path = output_root / "manifest.json"
            if not manifest_path.exists():
                raise ValueError(f"Cannot resume: manifest.json missing in {output_root}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("document_id") != data.document_id:
                raise ValueError("Cannot resume: document ID does not match existing run")
            run_id = manifest["run_id"]
            metadata_path = output_root / "metadata.json"
            if metadata_path.exists():
                old = json.loads(metadata_path.read_text(encoding="utf-8"))
                if old.get("provider") and old["provider"] != self.llm.provider:
                    raise ValueError(
                        f"Cannot resume with provider {self.llm.provider!r}; "
                        f"this run was created with {old['provider']!r}.")
                if old.get("model") and old["model"] != self.llm.model:
                    raise ValueError(
                        f"Cannot resume with model {self.llm.model!r}; "
                        f"this run was created with {old['model']!r}.")
            prior = {item["chunk_id"]: item for item in manifest.get("chunks", [])}
            completed_ids = {
                chunk_id for chunk_id, state in prior.items()
                if state.get("status") == "completed"
                and int(state.get("failed_batches", 0)) == 0
                and (output_root / "entities" / f"{chunk_id}.json").is_file()
            }
            # Keep completed work and retry failed/skipped chunks.
            wanted = {c.chunk_id for c in chunks}
            manifest["chunks"] = [
                state for state in manifest.get("chunks", [])
                if state.get("chunk_id") not in wanted
                or state.get("chunk_id") in completed_ids
            ]
        else:
            output_root.mkdir(parents=True)
            run_id = "ENT_" + uuid.uuid4().hex[:12].upper()
            manifest = {
                "document_id": data.document_id, "run_id": run_id,
                "extraction_version": version, "scope": "entity_mentions_only",
                "chunks": [],
            }
            self.writer.store.write(output_root / "manifest.json", manifest)
            completed_ids = set()

        # -- known-name registry (persisted, so resume and series runs reuse it)
        registry_path = output_root / "known_entities.json"
        known = KnownNames(min_count=self.min_name_count, enabled=self.use_known_names)
        if registry_path.is_file():
            known.merge_file(registry_path)
        elif self.known_entities_path:
            known.merge_file(self.known_entities_path)
        extractor = EntityExtractor(self.llm, pronouns=self.pronouns, known_names=known)

        usage = getattr(self.llm, "usage", None)
        if usage is not None:
            usage.attach_log(output_root / "usage.jsonl")

        # -- build units and groups for pending chunks only
        units, empty_chunks = [], []
        for chunk in chunks:
            if chunk.chunk_id in completed_ids:
                continue
            segments = [segment_by_id[sid] for sid in chunk.segment_ids]
            segments = [
                s for s in segments
                if s.get("segment_type") != "heading" and s.get("paragraph_type") != "heading"
            ]
            (units if segments else empty_chunks).append(
                Unit(chunk, segments) if segments else chunk)
        groups = build_groups(units, self.max_request_tokens, self.segments_per_request)

        state_lock = threading.Lock()
        stop = {"quota": False, "fatal": False, "reason": None}
        ctx = dict(document_id=data.document_id, normalized_text=data.normalized_text,
                   run_id=run_id, extraction_version=version)

        def save_manifest():
            self.writer.store.write(output_root / "manifest.json", manifest)

        def set_state(state):
            manifest["chunks"] = [
                item for item in manifest.get("chunks", [])
                if item.get("chunk_id") != state["chunk_id"]
            ]
            manifest["chunks"].append(state)

        def commit_chunk(chunk, records, warnings):
            """Validate, write and record one chunk; return its manifest state."""
            state = {"chunk_id": chunk.chunk_id, "task": "entity", "status": "pending"}
            try:
                records = sorted(records, key=lambda r: (
                    r.source_evidence[0].start_offset, r.mention_id))
                response = EntityExtractionResponse(records=records, warnings=warnings)
                errors = self.evidence_validator.validate(
                    response.records, data.normalized_text, data.document_id, chunk.chunk_id)
                if errors:
                    raise ValueError("; ".join(errors))
                path = self.writer.write_task(
                    output_root, "entities", chunk.chunk_id, "entity", response)
                state.update({
                    "status": "completed",
                    "output": str(Path(path).relative_to(output_root)),
                    "record_count": len(response.records),
                    "rejected_candidates": len(warnings),
                })
                if warnings:
                    state["warnings"] = warnings
                for record in response.records:
                    if record.provenance.method == "hybrid" and record.mention_kind == "proper_name":
                        known.observe(record.surface_text, record.entity_type)
            except Exception as exc:  # noqa: BLE001
                state.update({"status": "failed", "retryable": True,
                              "error": f"{type(exc).__name__}: {exc}"})
            return state

        def on_result(group, outcome):
            with state_lock:
                for unit in group:
                    cid = unit.chunk.chunk_id
                    if cid in outcome.failed:
                        set_state({"chunk_id": cid, "task": "entity", "status": "failed",
                                   "retryable": True, "error": outcome.failed[cid]})
                    else:
                        set_state(commit_chunk(
                            unit.chunk, outcome.records[cid], outcome.warnings[cid]))
                save_manifest()
                self.writer.store.write(registry_path, known.to_dict())

        def on_error(group, exc):
            with state_lock:
                if is_daily_quota_error(exc):
                    stop["quota"], stop["reason"] = True, "daily provider quota exhausted"
                elif is_fatal_error(exc):
                    stop["fatal"], stop["reason"] = True, "provider configuration error"
                message = f"{type(exc).__name__}: {exc}"
                for unit in group:
                    set_state({"chunk_id": unit.chunk.chunk_id, "task": "entity",
                               "status": "failed", "retryable": not stop["fatal"],
                               "error": message})
                save_manifest()

        # -- chunks with nothing to extract are completed without a request
        with state_lock:
            for chunk in empty_chunks:
                set_state(commit_chunk(chunk, [], []))
            if empty_chunks:
                save_manifest()

        # -- run the groups (workers=1 is strictly sequential, like before)
        pending = deque(groups)
        in_flight = {}
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while pending or in_flight:
                while (pending and len(in_flight) < self.workers
                       and not stop["quota"] and not stop["fatal"]):
                    group = pending.popleft()
                    future = pool.submit(extractor.extract_units, group, **ctx)
                    in_flight[future] = group
                if not in_flight:
                    break
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in done:
                    group = in_flight.pop(future)
                    try:
                        outcome = future.result()
                    except Exception as exc:  # noqa: BLE001
                        on_error(group, exc)
                    else:
                        on_result(group, outcome)

        # -- anything never submitted because we stopped early
        if pending:
            skipped_status = ("skipped_quota_exhausted" if stop["quota"]
                              else "skipped_aborted")
            reason = ("Not submitted because daily provider quota was exhausted."
                      if stop["quota"] else
                      "Not submitted because the run was aborted after a provider "
                      "configuration error.")
            for group in pending:
                for unit in group:
                    set_state({"chunk_id": unit.chunk.chunk_id, "task": "entity",
                               "status": skipped_status, "error": reason})
            save_manifest()

        return self._finish(data, input_root, output_root, run_id, version, chunks,
                            manifest, groups, known, stop, usage)

    # ------------------------------------------------------------------
    def _finish(self, data, input_root, output_root, run_id, version, chunks,
                manifest, groups, known, stop, usage):
        # Totals are always derived from the final manifest + saved outputs, so a
        # resumed run reports the whole document and nothing is double-counted.
        final_states = {item["chunk_id"]: item for item in manifest.get("chunks", [])}
        totals = {
            "completed": sum(1 for s in final_states.values() if s.get("status") == "completed"),
            "failed": sum(1 for s in final_states.values() if s.get("status") == "failed"),
            "mentions": 0,
            "rejected_candidates": sum(
                int(s.get("rejected_candidates", 0)) for s in final_states.values()),
            "failed_batches": sum(
                int(s.get("failed_batches", 0)) for s in final_states.values()),
        }
        methods = {"hybrid": 0, "rule_based": 0}
        for state in final_states.values():
            if state.get("status") != "completed":
                continue
            path = output_root / "entities" / f"{state['chunk_id']}.json"
            if path.is_file():
                saved = json.loads(path.read_text(encoding="utf-8"))
                totals["mentions"] += int(saved.get("record_count", 0))
                for record in saved.get("records", []):
                    method = record.get("provenance", {}).get("method")
                    if method in methods:
                        methods[method] += 1

        skipped_quota = sum(1 for s in final_states.values()
                            if s.get("status") == "skipped_quota_exhausted")
        skipped_aborted = sum(1 for s in final_states.values()
                              if s.get("status") == "skipped_aborted")
        if stop["quota"]:
            status = "quota_exhausted"
        elif stop["fatal"]:
            status = "aborted"
        elif totals["failed"] == 0 and totals["rejected_candidates"] == 0:
            status = "completed"
        else:
            status = "completed_with_warnings"

        report = {
            "document_id": data.document_id, "run_id": run_id,
            "extraction_version": version, "scope": "entity_mentions_only",
            "total_chunks": len(chunks), **totals,
            "quota_exhausted": stop["quota"],
            "aborted": stop["fatal"],
            "skipped_due_to_quota": skipped_quota,
            "skipped_aborted": skipped_aborted,
            "status": status,
            "semantic_extraction_performed": self.llm.provider != "mock",
            "requests_planned": len(groups),
            "mentions_by_method": methods,
            "known_names_in_registry": len(known),
        }
        if usage is not None:
            report["usage_this_process"] = usage.snapshot()
        metadata = {
            "document_id": data.document_id, "extraction_version": version,
            "run_id": run_id, "provider": self.llm.provider, "model": self.llm.model,
            "strategy": "llm_semantics_with_deterministic_source_grounding",
            "processing_unit": "grouped_chunks",
            "execution": ("sequential_fail_fast" if self.workers == 1
                          else f"parallel_{self.workers}_workers_fail_fast"),
            "max_request_tokens": self.max_request_tokens,
            "segments_per_request_cap": self.segments_per_request,
            "workers": self.workers,
            "pronoun_mode": self.pronouns,
            "known_names": self.use_known_names,
            "prompt_versions": {"entity": EntityExtractor.prompt_version},
            "input_preprocessing_directory": str(input_root),
            "input_ingestion_directory": data.ingestion_dir,
            "resumable": True,
        }
        self.writer.store.write(output_root / "metadata.json", metadata)
        self.writer.store.write(output_root / "extraction_report.json", report)
        return {"output_directory": str(output_root), **report}
