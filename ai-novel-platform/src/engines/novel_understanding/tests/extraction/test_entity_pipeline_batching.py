import json
from pathlib import Path
from types import SimpleNamespace

from novel_understanding.extraction.entity_pipeline import EntityExtractionPipeline
from novel_understanding.extraction.schemas.entity import EntityCandidateResponse


class FakeInputAdapter:
    def __init__(self, data):
        self.data = data

    def load(self, input_dir, expected_document_id=None):
        assert expected_document_id in (None, self.data.document_id)
        return self.data


class FakeLLM:
    provider = "fake"
    model = "fake-model"

    def __init__(self, fail_first=False):
        self.calls = 0
        self.fail_first = fail_first

    def generate_structured(self, **kwargs):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise RuntimeError("temporary batch failure")
        return EntityCandidateResponse()


def make_data(tmp_path, segment_count=7):
    source_parts = []
    segments = []
    cursor = 0
    segment_ids = []
    for index in range(segment_count):
        text = f"Sentence {index}."
        if index:
            source_parts.append(" ")
            cursor += 1
        start = cursor
        source_parts.append(text)
        cursor += len(text)
        segment_id = f"SEG_{index}"
        segment_ids.append(segment_id)
        segments.append({
            "segment_id": segment_id,
            "text": text,
            "paragraph_id": "PAR_1",
            "segment_type": "sentence",
            "paragraph_type": "body",
            "source_ref": {"source_start": start, "source_end": cursor},
        })

    normalized_text = "".join(source_parts)
    input_dir = tmp_path / "processed" / "DOC_TEST" / "preprocessing_v1"
    input_dir.mkdir(parents=True)
    return SimpleNamespace(
        input_dir=str(input_dir),
        ingestion_dir=str(input_dir.parent / "ingestion_v1"),
        document_id="DOC_TEST",
        normalized_text=normalized_text,
        segments=segments,
        chunks=[SimpleNamespace(chunk_id="CHK_1", segment_ids=segment_ids)],
    )


def test_pipeline_batches_segments_and_records_batch_size(tmp_path):
    data = make_data(tmp_path, segment_count=7)
    llm = FakeLLM()
    pipeline = EntityExtractionPipeline(
        llm,
        input_adapter=FakeInputAdapter(data),
        segments_per_request=6,
    )

    result = pipeline.run(
        input_dir=data.input_dir,
        output_dir=tmp_path / "processed",
        document_id="DOC_TEST",
        version=1,
    )

    assert llm.calls == 2
    assert result["completed"] == 1
    assert result["failed"] == 0
    assert result["failed_batches"] == 0
    assert result["status"] == "completed"
    metadata = json.loads(
        (Path(result["output_directory"]) / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["segments_per_request"] == 6
    assert metadata["execution"] == "sequential_fail_fast"


def test_pipeline_reports_partial_batch_failure_as_warning_not_rejection(tmp_path):
    data = make_data(tmp_path, segment_count=7)
    llm = FakeLLM(fail_first=True)
    pipeline = EntityExtractionPipeline(
        llm,
        input_adapter=FakeInputAdapter(data),
        segments_per_request=6,
    )

    result = pipeline.run(
        input_dir=data.input_dir,
        output_dir=tmp_path / "processed",
        document_id="DOC_TEST",
        version=1,
    )

    assert llm.calls == 2
    assert result["completed"] == 1
    assert result["failed"] == 0
    assert result["failed_batches"] == 1
    assert result["rejected_candidates"] == 0
    assert result["status"] == "completed_with_warnings"


def test_pipeline_keeps_provider_errors_when_every_batch_fails(tmp_path):
    data = make_data(tmp_path, segment_count=7)

    class FailingLLM(FakeLLM):
        def generate_structured(self, **kwargs):
            self.calls += 1
            raise RuntimeError("API quota exceeded")

    pipeline = EntityExtractionPipeline(
        FailingLLM(),
        input_adapter=FakeInputAdapter(data),
        segments_per_request=6,
    )

    result = pipeline.run(
        input_dir=data.input_dir,
        output_dir=tmp_path / "processed",
        document_id="DOC_TEST",
        version=2,
    )

    manifest = json.loads(
        (Path(result["output_directory"]) / "manifest.json").read_text(encoding="utf-8")
    )
    assert result["failed"] == 1
    assert "API quota exceeded" in manifest["chunks"][0]["error"]


def test_pipeline_fails_fast_on_daily_quota_and_resume_skips_completed_chunks(tmp_path):
    data = make_data(tmp_path, segment_count=3)
    data.chunks = [
        SimpleNamespace(chunk_id=f"CHK_{index}", segment_ids=[f"SEG_{index - 1}"])
        for index in range(1, 4)
    ]

    class QuotaThenSuccessLLM(FakeLLM):
        def generate_structured(self, **kwargs):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError(
                    "429 RESOURCE_EXHAUSTED: Quota exceeded for metric "
                    "generativelanguage.googleapis.com/generate_content_free_tier_requests; "
                    "Generate content requests per day limit exceeded"
                )
            return EntityCandidateResponse()

    llm = QuotaThenSuccessLLM()
    pipeline = EntityExtractionPipeline(
        llm,
        input_adapter=FakeInputAdapter(data),
        segments_per_request=1,
    )

    first = pipeline.run(
        input_dir=data.input_dir,
        output_dir=tmp_path / "processed",
        document_id="DOC_TEST",
        version=4,
    )

    assert llm.calls == 2
    assert first["quota_exhausted"] is True
    assert first["completed"] == 1
    assert first["failed"] == 1
    assert first["skipped_due_to_quota"] == 1

    resumed = pipeline.run(
        input_dir=data.input_dir,
        output_dir=tmp_path / "processed",
        document_id="DOC_TEST",
        version=4,
        resume=True,
    )

    assert llm.calls == 4
    assert resumed["quota_exhausted"] is False
    assert resumed["completed"] == 3
    assert resumed["failed"] == 0
    assert resumed["status"] == "completed"
