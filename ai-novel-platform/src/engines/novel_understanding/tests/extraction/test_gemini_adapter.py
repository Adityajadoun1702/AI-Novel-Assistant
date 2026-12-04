import json

import pytest
from pydantic import BaseModel, Field

from novel_understanding.extraction.integrations.gemini_adapter import GeminiAdapter


class TinyResponse(BaseModel):
    labels: list[str] = Field(default_factory=list)


class FakeResponse:
    def __init__(self, *, text=None, parsed=None, candidates=None):
        self.text = text
        self.parsed = parsed
        self.candidates = candidates or []


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def test_gemini_adapter_uses_pydantic_json_schema_and_validates_response():
    client = FakeClient([
        FakeResponse(text=json.dumps({"labels": ["person", "place"]}))
    ])
    adapter = GeminiAdapter(
        api_key="test-key",
        model="gemini-test",
        client=client,
    )

    result = adapter.generate_structured(
        system_prompt="Extract only entities.",
        user_prompt='{"segments":[]}',
        response_schema=TinyResponse,
        temperature=0.0,
    )

    assert result == TinyResponse(labels=["person", "place"])
    call = client.models.calls[0]
    assert call["model"] == "gemini-test"
    assert call["contents"] == '{"segments":[]}'
    assert call["config"]["system_instruction"] == "Extract only entities."
    assert call["config"]["response_mime_type"] == "application/json"
    assert call["config"]["response_schema"] is TinyResponse
    assert call["config"]["temperature"] == 0.0
    assert call["config"]["max_output_tokens"] == 8192


def test_gemini_adapter_accepts_sdk_parsed_pydantic_response():
    expected = TinyResponse(labels=["person"])
    client = FakeClient([FakeResponse(parsed=expected)])
    adapter = GeminiAdapter(api_key="test-key", client=client)

    result = adapter.generate_structured(
        system_prompt="x",
        user_prompt="y",
        response_schema=TinyResponse,
    )

    assert result is expected


def test_gemini_adapter_rejects_invalid_json():
    client = FakeClient([FakeResponse(text='{"labels": [}')])
    adapter = GeminiAdapter(api_key="test-key", client=client)

    with pytest.raises(RuntimeError, match="does not match TinyResponse"):
        adapter.generate_structured(
            system_prompt="x",
            user_prompt="y",
            response_schema=TinyResponse,
        )


def test_gemini_adapter_retries_transient_server_errors(monkeypatch):
    class TemporaryServerError(Exception):
        code = 503

    client = FakeClient([
        TemporaryServerError("service unavailable"),
        TemporaryServerError("service unavailable"),
        FakeResponse(text='{"labels":["ok"]}'),
    ])
    sleeps = []
    monkeypatch.setattr(
        "novel_understanding.extraction.integrations.gemini_adapter.time.sleep",
        lambda seconds: sleeps.append(seconds),
    )
    adapter = GeminiAdapter(
        api_key="test-key",
        client=client,
        max_retries=2,
        retry_backoff_seconds=1,
    )

    result = adapter.generate_structured(
        system_prompt="x",
        user_prompt="y",
        response_schema=TinyResponse,
    )

    assert result.labels == ["ok"]
    assert len(client.models.calls) == 3
    assert sleeps == [1, 2]


def test_gemini_adapter_does_not_retry_daily_quota_errors(monkeypatch):
    class QuotaError(Exception):
        code = 429

    client = FakeClient([QuotaError("daily quota exceeded")])
    sleeps = []
    monkeypatch.setattr(
        "novel_understanding.extraction.integrations.gemini_adapter.time.sleep",
        lambda seconds: sleeps.append(seconds),
    )
    adapter = GeminiAdapter(api_key="test-key", client=client, max_retries=3)

    with pytest.raises(RuntimeError, match="rate limit or quota"):
        adapter.generate_structured(
            system_prompt="x",
            user_prompt="y",
            response_schema=TinyResponse,
        )

    assert len(client.models.calls) == 1
    assert sleeps == []


def test_gemini_adapter_does_not_retry_free_tier_daily_quota_metric(monkeypatch):
    class QuotaError(Exception):
        code = 429

    client = FakeClient([
        QuotaError(
            "RESOURCE_EXHAUSTED: Quota exceeded for metric "
            "generativelanguage.googleapis.com/generate_content_free_tier_requests"
        )
    ])
    sleeps = []
    monkeypatch.setattr(
        "novel_understanding.extraction.integrations.gemini_adapter.time.sleep",
        lambda seconds: sleeps.append(seconds),
    )
    adapter = GeminiAdapter(api_key="test-key", client=client, max_retries=3)

    with pytest.raises(RuntimeError, match="rate limit or quota"):
        adapter.generate_structured(
            system_prompt="x",
            user_prompt="y",
            response_schema=TinyResponse,
        )

    assert len(client.models.calls) == 1
    assert sleeps == []


def test_gemini_adapter_does_not_retry_non_503_server_errors(monkeypatch):
    class InternalServerError(Exception):
        code = 500

    client = FakeClient([InternalServerError("internal server error")])
    sleeps = []
    monkeypatch.setattr(
        "novel_understanding.extraction.integrations.gemini_adapter.time.sleep",
        lambda seconds: sleeps.append(seconds),
    )
    adapter = GeminiAdapter(api_key="test-key", client=client, max_retries=3)

    with pytest.raises(RuntimeError, match="Gemini API request failed"):
        adapter.generate_structured(
            system_prompt="x",
            user_prompt="y",
            response_schema=TinyResponse,
        )

    assert len(client.models.calls) == 1
    assert sleeps == []


def test_gemini_adapter_requires_api_key_without_injected_client(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiAdapter()
