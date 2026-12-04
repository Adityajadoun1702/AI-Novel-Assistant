# Gemini-enabled Entity Extraction patch

This patch adapts the existing extraction module to use the Gemini Developer API
as the default semantic provider. It preserves the current package layout and
entity-only pipeline, and keeps Ollama and Mock available as alternatives.

## Changes

- Adds `integrations/gemini_adapter.py` using Google's supported `google-genai` SDK.
- Uses the existing Pydantic `EntityCandidateResponse` as Gemini's structured
  JSON response schema; validates the response again locally.
- Reads `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) from the environment.
- Defaults to `gemini-3.8-flash`; override with `GEMINI_MODEL` or `--model`.
- Retries transient 408/429/5xx/network failures with bounded exponential backoff.
  Daily quota/billing errors are not retried.
- Uses six sentence segments per Gemini request by default to reduce request
  overhead. Ollama and Mock retain three by default. This can be overridden.
- Keeps Ollama and Mock selectable from the CLI.
- Fixes whole-word source grounding so `he` cannot match inside `the` or
  `stomachache`, and `his` cannot match inside `this` or `whispering`.
- Corrects pipeline accounting so failed batches are reflected in the report
  status and are not counted as rejected model candidates.
- Adds unit tests that do not call the Gemini API.

## Apply

Extract the patch ZIP into the existing project root:

`ai-novel-platform/src/engines/novel_understanding/`

Merge the `src` and `tests` folders. Do not replace `pyproject.toml`, ingestion,
preprocessing, or other extraction files.

## Install Gemini SDK

Activate the project's existing virtual environment, then from the project root:

```powershell
python -m pip install -r requirements-gemini.txt
```

The patch does not create or replace a project-level `pyproject.toml`.

## Configure the API key

Create a key in Google AI Studio: https://aistudio.google.com/app/apikey

In PowerShell, set it for the current terminal session:

```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

Optional model override:

```powershell
$env:GEMINI_MODEL = "gemini-3.8-flash"
```

Do not paste the key into source code, commit it to Git, or include it in screenshots.
The SDK accepts `GOOGLE_API_KEY` as a fallback, but prefer `GEMINI_API_KEY`.

## Test before using the API

From the project root:

```powershell
python -m pytest tests/extraction -v
```

These tests mock the Gemini client. They verify adapter configuration, Pydantic
validation, transient retry behavior, quota error behavior, and whole-word source
matching. They do not consume API quota.

## Run one chunk with Gemini

Run from the `novel_understanding` project root:

```powershell
python -m novel_understanding.extraction.entity_cli `
  --provider gemini `
  --input-dir ".\\processed\\DOC_REAL_001\\preprocessing_v2" `
  --output-dir ".\\processed" `
  --document-id DOC_REAL_001 `
  --version 7 `
  --max-chunks 1
```

Choose a version number whose output directory does not already exist. The
pipeline never overwrites an existing extraction version.

Gemini uses six segments per request by default. To change that:

```powershell
--segments-per-request 4
```

The model can also be selected explicitly:

```powershell
--model gemini-3.8-flash
```

## Use other providers

Ollama remains available:

```powershell
python -m novel_understanding.extraction.entity_cli `
  --provider ollama `
  --model qwen3:4b `
  --input-dir ".\\processed\\DOC_REAL_001\\preprocessing_v2" `
  --output-dir ".\\processed" `
  --document-id DOC_REAL_001 `
  --version 8 `
  --max-chunks 1
```

Mock mode remains available for pipeline tests:

```powershell
python -m novel_understanding.extraction.entity_cli `
  --provider mock `
  --input-dir ".\\processed\\DOC_REAL_001\\preprocessing_v2" `
  --output-dir ".\\processed" `
  --document-id DOC_REAL_001 `
  --version 9 `
  --max-chunks 1
```

## Free-tier and privacy warning

Google's Gemini API free tier is limited by model availability and quota (requests,
input tokens, output tokens, and daily limits can change). The free-tier pricing
page states that submitted content may be used to improve Google's products.
Do not send private documents or copyrighted text unless you have the rights to
process it and accept the applicable data-use terms. Check current terms and
model availability before a large run:
https://ai.google.dev/gemini-api/docs/pricing

## Expected output

The output schema and folder layout remain the same:

`processed/DOC_ID/extraction_vN/entities/CHK_*.json`

This remains entity-mention extraction only. It does not yet perform canonical
character resolution, coreference resolution, event extraction, relationship
extraction, or narrative-context extraction.

## Important

A successful API call does not prove semantic completeness. Review precision,
recall, entity taxonomy, source evidence, and rejected candidates on a small
sample before processing an entire novel.
