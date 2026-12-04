from novel_understanding.extraction.extractors.entity import EntityExtractor


def test_exact_occurrence_matching_rejects_substrings_inside_other_words():
    text = "the bathroom was quiet; he entered. A stomachache bothered him."
    starts = EntityExtractor._find_exact_occurrences(text, "he")

    assert [text[start:start + 2] for start in starts] == ["he"]
    assert text[starts[0]:starts[0] + 2] == "he"
    assert starts == [text.index("he entered")]


def test_exact_occurrence_matching_preserves_multiple_whole_word_occurrences():
    text = "His book was here. This was his decision; whispering continued."
    starts = EntityExtractor._find_exact_occurrences(text, "his")

    assert [text[start:start + 3] for start in starts] == ["his"]
    assert len(starts) == 1


def test_exact_occurrence_matching_handles_hyphenated_names():
    text = "Ayanokouji-kun arrived. Ayanokouji-kun waited."
    starts = EntityExtractor._find_exact_occurrences(text, "Ayanokouji-kun")

    assert len(starts) == 2
    assert [text[start:start + len("Ayanokouji-kun")] for start in starts] == [
        "Ayanokouji-kun",
        "Ayanokouji-kun",
    ]


def test_pronoun_is_not_matched_inside_contraction_or_hyphenated_word():
    text = "He's ready; the he-man waited; he entered."
    starts = EntityExtractor._find_exact_occurrences(text, "he")

    assert len(starts) == 1
    assert text[starts[0]:starts[0] + 2] == "he"
    assert text[starts[0] - 1] == " "
