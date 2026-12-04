# Entity extraction v0.3: fewer tokens, fewer requests

Same pipeline, same output files and schema as v0.2. What changed is how the
model is called.

## What changed

| Area | Before | Now |
|---|---|---|
| Requests | 12 segments each (about 30 per 10 chunks) | Whole chunks packed to `--max-request-tokens` (default 4000): about 3 per 10 chunks |
| System prompt | about 3.5 KB, resent every request | about 1 KB (prompt `entity_v6`; old one archived in `prompts/archive/`) |
| Segment IDs | `SEG_DOC_REAL_001_V2_P000003_0002` sent and returned | Small numbers `[12]`, mapped back in Python |
| Model output | 6 fields per mention incl. null `confidence`, repeated `normalized_text` | `seg`, `text`, `type`, `kind` only |
| Pronouns | Returned by the model (about two thirds of all mentions) | Tagged by Python (`method: rule_based`), zero tokens. `--pronouns off` drops them |
| Known names | Model returns them every time | Names seen >= 2 times with one type are tagged by Python; the model is told not to return them. Saved in `known_entities.json` and reusable for the next volume with `--known-entities` |
| Failed request | Chunk marked done with failed batches; resume re-sent the whole chunk | One request per group; resume skips finished chunks and re-sends only failed ones |
| Bad or truncated output | Request fails | Request is split in half and retried (bounded depth) |
| Retries | Only HTTP 503, fixed backoff | 429 (per-minute), 500/502/503/504 and timeouts, jittered backoff. Daily quota and auth/model errors are never retried |
| Auth / unknown model error | Retried per batch | Run stops immediately (`status: aborted`) |
| Visibility | None | Real token counts per request in `usage.jsonl`, totals in `extraction_report.json` |

Also fixed: a name followed by `'s` ("Horikita's") was never matched. It is now.
Counts will therefore rise slightly on the same text.

## Run

```powershell
# 1. one chunk first, compare with your previous output for the same chunk
python -m novel_understanding.extraction.entity_cli `
  --input-dir ".\processed\DOC_REAL_001\preprocessing_v2" `
  --output-dir ".\processed" --document-id DOC_REAL_001 --version 8 --max-chunks 1

# 2. the rest of the document (completed chunks are skipped)
python -m novel_understanding.extraction.entity_cli `
  --input-dir ".\processed\DOC_REAL_001\preprocessing_v2" `
  --output-dir ".\processed" --document-id DOC_REAL_001 --version 8 --resume

# next volume of the same series: reuse the names already learned
... --known-entities ".\processed\DOC_REAL_001\extraction_v8\known_entities.json"
```

Useful flags: `--max-request-tokens`, `--workers N` (parallel requests, mind your
requests-per-minute limit), `--pronouns python|off`, `--no-known-names`,
`--min-name-count`, `--thinking-budget` (Gemini; 0 turns thinking off where the
model allows it), `--timeout` (now 90 s), `--retries` (now 3).

## Reading the report

`extraction_report.json` now includes `requests_planned`,
`mentions_by_method` (`hybrid` = model, `rule_based` = Python),
`known_names_in_registry` and `usage_this_process` (requests, attempts, prompt,
output and thinking tokens). Output tokens and thinking tokens are the slow part.

Statuses: `completed`, `completed_with_warnings`, `quota_exhausted`, `aborted`.

## Tuning

- Recall dropped on long inputs: lower `--max-request-tokens` (try 2000).
- Many `Skipped mention` warnings: check the prompt, then your model's output.
- A wrong name type spreading through the document: raise `--min-name-count` or
  use `--no-known-names`.

## Tests

```powershell
$env:EXTRACTION_PKG = "novel_understanding.extraction"
$env:ENTITY_FIXTURE_ROOT = "...\processed"
python -m pytest tests_v03 -v
```

16 tests use a fake LLM on your real `DOC_REAL_*` fixtures (quota stop and
resume, bad-output splitting, fatal error, transient failure, parallel
workers, offsets, Gemini adapter retries and usage). They do not call Gemini.

## Limits and not done yet

- The model's recall was not measured here (no API access). Run the one-chunk
  comparison above before a full run.
- Pronoun tagging is broad (every personal pronoun, including generic "you");
  later coreference can discard those. Total mention counts will jump for that
  reason, mostly `rule_based`. They are not comparable to v7 totals.
- Known names are only tagged going forward in the document. Back-filling
  earlier chunks with names found later is a possible next step.
- With `--workers > 1`, which names are known when a request is sent depends on
  timing, so results can differ slightly between runs.
- `openai_responses.py` still expects the old schema and was not updated (it is
  not wired into the CLI). Existing tests that mock `EntityCandidateResponse`
  need updating.
- The Gemini Batch API (about half price, asynchronous) is the next lever for
  whole-volume runs; not implemented.
