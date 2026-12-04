"""Command-line entry point for entity extraction."""
import argparse
import os

from .entity_pipeline import EntityExtractionPipeline
from .integrations.gemini_adapter import GeminiAdapter
from .integrations.mock_llm import MockLLMAdapter
from .integrations.ollama_adapter import OllamaAdapter


def build_parser():
    parser = argparse.ArgumentParser(
        description="Extract entity mentions from preprocessed novel text (quota-aware and resumable)."
    )
    parser.add_argument("--input-dir", required=True, help="Path to preprocessing_vN")
    parser.add_argument("--output-dir", help="Shared processed output directory")
    parser.add_argument("--document-id", help="Expected document ID")
    parser.add_argument("--version", type=int, default=2, help="Extraction output version")
    parser.add_argument("--max-chunks", type=int, help="Optional development limit")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing extraction version, skipping completed chunks.",
    )
    parser.add_argument(
        "--provider",
        choices=("gemini", "ollama", "mock"),
        default="gemini",
        help="LLM provider (default: gemini)",
    )
    parser.add_argument(
        "--model",
        help="Provider model. Defaults to GEMINI_MODEL or gemini-3.8-flash for Gemini; "
             "qwen3:4b for Ollama.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Per-request timeout in seconds (default: 30)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="Gemini transient-error retries with jittered backoff (default: 1)",
    )
    parser.add_argument(
        "--max-request-tokens",
        type=int,
        help="Approximate story-text tokens per model request; whole chunks are "
             "packed together up to this size. Defaults to 4000 for Gemini and "
             "1000 for Ollama/mock.",
    )
    parser.add_argument(
        "--segments-per-request",
        type=int,
        help="Optional hard cap on segments per request (off by default).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel requests (default: 2). Mind your provider's "
             "requests-per-minute limit.",
    )
    parser.add_argument(
        "--pronouns",
        choices=("python", "off"),
        default="python",
        help="python: tag personal pronouns deterministically (no tokens). "
             "off: do not record pronouns at all. Default: python.",
    )
    parser.add_argument(
        "--no-known-names",
        action="store_true",
        help="Disable the known-name registry (names are always sent to the model).",
    )
    parser.add_argument(
        "--min-name-count",
        type=int,
        default=2,
        help="Times a proper name must be seen, with one consistent type, before "
             "Python tags it for free (default: 2).",
    )
    parser.add_argument(
        "--known-entities",
        help="Path to a known_entities.json from an earlier volume of the same "
             "series, to preload the registry.",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=0,
        help="Gemini only: thinking-token budget (default: 0 disables thinking "
             "where the model allows it).",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:11434",
        help="Ollama server URL (only used with --provider ollama)",
    )
    # Backward compatibility with the previous CLI.
    parser.add_argument(
        "--mock",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    provider = "mock" if args.mock else args.provider

    if provider == "gemini":
        model = args.model or os.getenv("GEMINI_MODEL") or "gemini-3.8-flash"
        llm = GeminiAdapter(
            model=model,
            timeout=args.timeout,
            max_retries=args.retries,
            thinking_budget=args.thinking_budget,
        )
        default_request_tokens = 4000
    elif provider == "ollama":
        model = args.model or "qwen3:4b"
        llm = OllamaAdapter(
            model=model,
            base_url=args.base_url,
            timeout=args.timeout,
            think=False,
        )
        default_request_tokens = 1000
    else:
        llm = MockLLMAdapter()
        default_request_tokens = 1000

    if args.segments_per_request is not None and args.segments_per_request < 1:
        raise SystemExit("--segments-per-request must be at least 1")
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    result = EntityExtractionPipeline(
        llm,
        segments_per_request=args.segments_per_request,
        max_request_tokens=args.max_request_tokens or default_request_tokens,
        workers=args.workers,
        pronouns=args.pronouns,
        use_known_names=not args.no_known_names,
        min_name_count=args.min_name_count,
        known_entities_path=args.known_entities,
    ).run(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        document_id=args.document_id,
        version=args.version,
        max_chunks=args.max_chunks,
        resume=args.resume,
    )
    print(result)
    return 0 if (
        result["failed"] == 0
        and not result.get("quota_exhausted")
        and not result.get("aborted")
    ) else 2


if __name__ == "__main__":
    raise SystemExit(main())
