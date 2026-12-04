"""Tests for extraction v0.3 (grouped requests, compact format, rule tagging).

Run from the directory that contains the package, pointing at real fixtures:

    EXTRACTION_PKG=extraction ENTITY_FIXTURE_ROOT=processed python -m pytest tests_v03 -v

In your project the package is novel_understanding.extraction.
"""
import importlib
import json
import os
import re
import shutil
from pathlib import Path

import pytest

PKG = os.environ.get("EXTRACTION_PKG", "extraction")
ROOT = Path(os.environ.get("ENTITY_FIXTURE_ROOT", "processed"))
DOC = os.environ.get("ENTITY_FIXTURE_DOC", "DOC_REAL_001")


def mod(name):
    return importlib.import_module(f"{PKG}.{name}")


pipeline_mod = mod("entity_pipeline")
errors = mod("integrations.gemini_errors")
schemas = mod("schemas.entity")
tagger = mod("extractors.rule_tagger")
gemini = mod("integrations.gemini_adapter")
usage_mod = mod("integrations.usage")

INPUT = ROOT / DOC / "preprocessing_v2"
N_CHUNKS = len(json.loads((INPUT / "chunks.json").read_text(encoding="utf-8"))) if INPUT.is_dir() else 0
pytestmark = pytest.mark.skipif(not INPUT.is_dir(), reason="fixtures not found")


class FakeLLM:
    """Pretends to be an LLM: returns capitalised mid-sentence words as mentions."""
    provider, model = "fake", "fake-1"

    def __init__(self, script=None, max_lines=None):
        self.usage = usage_mod.UsageTracker()
        self.calls = []           # user prompts
        self.script = script or {}  # call number (1-based) -> exception
        self.max_lines = max_lines  # simulate truncated output above N segments

    def generate_structured(self, *, system_prompt, user_prompt, response_schema, temperature=0.0):
        self.calls.append(user_prompt)
        n = len(self.calls)
        self.usage.record(prompt_tokens=len(system_prompt + user_prompt) // 4,
                          output_tokens=10, estimated=True)
        if n in self.script:
            raise self.script[n]
        skip = set()
        lines = user_prompt.split("\n")
        if lines[0].startswith("ALREADY HANDLED: "):
            skip = {x.strip() for x in lines[0][len("ALREADY HANDLED: "):].split(",")}
        segs = [l for l in lines if re.match(r"\[\d+\] ", l)]
        if self.max_lines and len(segs) > self.max_lines:
            raise errors.FormatProviderError("Gemini returned content that does not match schema")
        out = []
        for line in segs:
            idx, text = re.match(r"\[(\d+)\] (.*)", line).groups()
            for m in re.finditer(r"(?<=[a-z,] )([A-Z][a-z]{3,})", text):
                if m.group(1) not in skip:
                    out.append(schemas.CompactMention(
                        seg=int(idx), text=m.group(1), type="person", kind="proper_name"))
        return schemas.CompactEntityResponse(mentions=out)


def run(llm, tmp_path, version=1, resume=False, **kw):
    return pipeline_mod.EntityExtractionPipeline(llm, **kw).run(
        input_dir=INPUT, output_dir=tmp_path, version=version, resume=resume)


def load_records(tmp_path, version=1):
    out = tmp_path / DOC / f"extraction_v{version}" / "entities"
    recs = []
    for f in sorted(out.glob("*.json")):
        recs += json.loads(f.read_text(encoding="utf-8"))["records"]
    return recs


# ---------------------------------------------------------------- rule tagger
def test_pronouns_handle_contractions_and_case():
    text = "I'm sure he's here, and She said they're late. Mine is his. I think it is fine."
    found = [s for _, _, s in tagger.find_pronouns(text)]
    assert found == ["I", "he", "She", "they", "Mine", "his", "I"]


def test_pronoun_not_inside_words_or_names():
    assert tagger.find_pronouns("The theme of Hershey and weight, a mine-shaft, ushers") == []


def test_possessive_names_are_matched():
    m = tagger.NameMatcher(["Horikita", "Sudou"])
    text = "Horikita's bag. Sudou, and Horikita. Horikitan Sudou-kun."
    assert [s for *_, s in m.find(text)] == ["Horikita", "Sudou", "Horikita"]
    assert tagger.find_occurrences("Horikita's seat", "Horikita") == [0]


# ---------------------------------------------------------------- pipeline
def test_fewer_requests_and_valid_output(tmp_path):
    llm = FakeLLM()
    report = run(llm, tmp_path, max_request_tokens=4000)
    assert report["status"] in {"completed", "completed_with_warnings"}
    assert report["completed"] == report["total_chunks"] == N_CHUNKS
    assert len(llm.calls) == report["requests_planned"] <= 3   # was ~30 per 10 chunks before
    assert report["mentions_by_method"]["rule_based"] > 0       # pronouns are free


def test_system_prompt_is_small():
    prompt = (Path(pipeline_mod.__file__).parent / "prompts" / "entity.md").read_text()
    assert len(prompt) < 1500                                   # was ~3500 chars


def test_known_names_reduce_model_work(tmp_path):
    with_reg, without = FakeLLM(), FakeLLM()
    run(with_reg, tmp_path / "a", max_request_tokens=700)
    run(without, tmp_path / "b", max_request_tokens=700, use_known_names=False)
    assert any(c.startswith("ALREADY HANDLED:") for c in with_reg.calls)
    assert not any(c.startswith("ALREADY HANDLED:") for c in without.calls)
    # the registry is persisted for resume / the next volume
    saved = json.loads((tmp_path / "a" / DOC / "extraction_v1" / "known_entities.json").read_text())
    assert saved["names"]


def test_offsets_always_reproduce_source(tmp_path):
    run(FakeLLM(), tmp_path, max_request_tokens=700)
    text = (INPUT.parent / "ingestion_v2" / "normalized.txt").read_text(encoding="utf-8")
    recs = load_records(tmp_path)
    assert recs
    for r in recs:
        ev = r["source_evidence"][0]
        assert text[ev["start_offset"]:ev["end_offset"]] == ev["exact_text"] == r["surface_text"]


def test_quota_stops_run_then_resume_only_sends_pending(tmp_path):
    quota = RuntimeError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDay quota")
    llm = FakeLLM(script={2: quota})
    report = run(llm, tmp_path, max_request_tokens=700)
    assert report["status"] == "quota_exhausted"
    assert len(llm.calls) == 2                                  # stopped immediately
    done_before = report["completed"]
    assert report["skipped_due_to_quota"] > 0

    llm2 = FakeLLM()
    report2 = run(llm2, tmp_path, resume=True, max_request_tokens=700)
    assert report2["status"] in {"completed", "completed_with_warnings"}
    assert report2["completed"] == N_CHUNKS
    assert done_before < N_CHUNKS
    # resume must not re-send chunks that already completed
    first_prompt_segments = sum(c.count("\n[") + 1 for c in llm.calls)
    resent = sum(c.count("\n[") + 1 for c in llm2.calls)
    all_segments = sum(1 for _ in re.finditer(r'"segment_id"', (INPUT / "sentence_segments.json").read_text(encoding="utf-8")))
    assert resent < all_segments


def test_bad_output_is_split_not_failed(tmp_path):
    llm = FakeLLM(max_lines=40)   # any request with >40 segments "truncates"
    report = run(llm, tmp_path, max_request_tokens=4000)
    assert report["failed"] == 0 and report["completed"] == N_CHUNKS
    assert 3 <= len(llm.calls) < 40                             # bounded bisection


def test_fatal_error_aborts_without_splitting(tmp_path):
    llm = FakeLLM(script={1: errors.FatalProviderError("Gemini authentication/permission failed")})
    report = run(llm, tmp_path, max_request_tokens=700)
    assert report["status"] == "aborted"
    assert len(llm.calls) == 1
    assert report["skipped_aborted"] > 0


def test_transient_failure_fails_only_that_group_and_is_resumable(tmp_path):
    llm = FakeLLM(script={1: errors.TransientProviderError("503 UNAVAILABLE")})
    report = run(llm, tmp_path, max_request_tokens=700)
    assert report["failed"] >= 1 and report["completed"] >= 1
    assert len(llm.calls) == report["requests_planned"]         # no extra splitting
    report2 = run(FakeLLM(), tmp_path, resume=True, max_request_tokens=700)
    assert report2["completed"] == N_CHUNKS and report2["failed"] == 0


def test_parallel_workers_give_identical_output(tmp_path):
    run(FakeLLM(), tmp_path / "s", max_request_tokens=700, use_known_names=False)
    run(FakeLLM(), tmp_path / "p", max_request_tokens=700, workers=3, use_known_names=False)
    ids = lambda p: sorted(r["mention_id"] for r in load_records(p))
    assert ids(tmp_path / "s") == ids(tmp_path / "p")


def test_usage_log_is_written(tmp_path):
    llm = FakeLLM()
    report = run(llm, tmp_path, max_request_tokens=4000)
    assert report["usage_this_process"]["requests"] == len(llm.calls)
    log = tmp_path / DOC / "extraction_v1" / "usage.jsonl"
    assert len(log.read_text().strip().splitlines()) == len(llm.calls)


# ---------------------------------------------------------------- Gemini adapter
class _Err(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


class _Meta:
    prompt_token_count, candidates_token_count, thoughts_token_count = 100, 20, 5


class _Resp:
    parsed = None
    text = '{"mentions": []}'
    usage_metadata = _Meta()


class _Client:
    def __init__(self, failures):
        self.failures, self.calls, self.configs = list(failures), 0, []
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.calls += 1
        self.configs.append(config)
        if self.failures:
            raise self.failures.pop(0)
        return _Resp()


def make_adapter(client, **kw):
    return gemini.GeminiAdapter(client=client, sleep=lambda s: None, **kw)


def test_gemini_retries_504_and_records_usage():
    client = _Client([_Err(504, "upstream said no"), _Err(502, "bad gateway")])
    a = make_adapter(client, max_retries=3, thinking_budget=0)
    out = a.generate_structured(system_prompt="s", user_prompt="u",
                                response_schema=schemas.CompactEntityResponse)
    assert out.mentions == [] and client.calls == 3
    snap = a.usage.snapshot()
    assert (snap["attempts"], snap["requests"], snap["prompt_tokens"],
            snap["output_tokens"], snap["thinking_tokens"]) == (3, 1, 100, 20, 5)
    assert client.configs[0]["thinking_config"] == {"thinking_budget": 0}


def test_gemini_does_not_retry_auth_or_daily_quota():
    for err, cls in [(_Err(403, "PERMISSION_DENIED"), errors.FatalProviderError),
                     (_Err(429, "Quota exceeded: GenerateRequestsPerDay"), errors.TransientProviderError)]:
        client = _Client([err, err, err])
        a = make_adapter(client, max_retries=3)
        with pytest.raises(cls):
            a.generate_structured(system_prompt="s", user_prompt="u",
                                  response_schema=schemas.CompactEntityResponse)
        assert client.calls == 1


def test_gemini_default_config_has_no_thinking_override():
    client = _Client([])
    make_adapter(client).generate_structured(
        system_prompt="s", user_prompt="u", response_schema=schemas.CompactEntityResponse)
    assert "thinking_config" not in client.configs[0]
