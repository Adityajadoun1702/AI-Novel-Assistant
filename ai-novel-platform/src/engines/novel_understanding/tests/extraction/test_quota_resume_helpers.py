from novel_understanding.extraction.entity_pipeline import _is_daily_quota_error


def test_detects_gemini_free_tier_daily_quota():
    error = RuntimeError(
        "429 RESOURCE_EXHAUSTED: "
        "Quota exceeded for metric: "
        "generativelanguage.googleapis.com/generate_content_free_tier_requests; "
        "Generate content requests per day limit exceeded"
    )
    assert _is_daily_quota_error(error)


def test_does_not_classify_temporary_overload_as_daily_quota():
    error = RuntimeError(
        "Gemini API request failed: 503 UNAVAILABLE. "
        "This model is currently experiencing high demand."
    )
    assert not _is_daily_quota_error(error)


def test_does_not_misclassify_generic_rate_quota_as_daily_quota():
    assert not _is_daily_quota_error(
        RuntimeError("429 RESOURCE_EXHAUSTED: requests per minute quota exceeded")
    )
