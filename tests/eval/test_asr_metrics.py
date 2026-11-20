import pytest

from eval.asr_metrics import (
    NORMALIZER_NAME,
    corpus_wer,
    normalize_transcript,
    transcript_diff,
    word_error_rate,
    words,
)


def test_normalizer_is_named_for_the_record():
    assert NORMALIZER_NAME == "lower_strip_punct_v1"


def test_normalize_lowercases_and_strips_punctuation():
    assert normalize_transcript("Find my OS notes, on Deadlocks!") == "find my os notes on deadlocks"


def test_normalize_collapses_whitespace():
    assert normalize_transcript("  find   my \n notes  ") == "find my notes"


def test_normalize_keeps_apostrophes():
    assert words("operating system's notes") == ["operating", "system's", "notes"]


def test_identical_transcripts_score_zero():
    result = word_error_rate("find my deadlock notes", "find my deadlock notes")

    assert result.wer == 0.0
    assert result.is_exact_match


def test_punctuation_and_case_differences_are_not_errors():
    result = word_error_rate("find my deadlock notes", "Find my deadlock notes.")

    assert result.wer == 0.0


def test_single_substitution():
    result = word_error_rate("find my deadlock notes", "find my dead lock notes")

    # "deadlock" -> "dead lock" is one substitution plus one insertion.
    assert result.reference_words == 4
    assert result.errors == 2
    assert result.wer == pytest.approx(0.5)


def test_pure_substitution_counts_as_one_error():
    result = word_error_rate("paging notes", "paging nodes")

    assert result.substitutions == 1
    assert result.deletions == 0
    assert result.insertions == 0
    assert result.wer == pytest.approx(0.5)


def test_deletion():
    result = word_error_rate("find my deadlock notes", "find deadlock notes")

    assert result.deletions == 1
    assert result.wer == pytest.approx(0.25)


def test_insertion():
    result = word_error_rate("find deadlock notes", "find the deadlock notes")

    assert result.insertions == 1
    assert result.wer == pytest.approx(1 / 3)


def test_completely_wrong_hypothesis():
    result = word_error_rate("alpha beta", "gamma delta")

    assert result.substitutions == 2
    assert result.wer == pytest.approx(1.0)


def test_empty_hypothesis_is_all_deletions():
    result = word_error_rate("alpha beta gamma", "")

    assert result.deletions == 3
    assert result.wer == pytest.approx(1.0)


def test_wer_can_exceed_one():
    result = word_error_rate("alpha", "alpha beta gamma delta")

    assert result.wer > 1.0


def test_empty_reference_is_rejected():
    """An empty reference is a dataset error, not a zero-WER query."""
    with pytest.raises(ValueError, match="empty reference"):
        word_error_rate("", "something")


def test_diff_identifies_substitution():
    differences = transcript_diff("paging notes", "paging nodes")

    assert differences == [
        {"type": "substitution", "reference": "notes", "hypothesis": "nodes"}
    ]


def test_diff_identifies_deletion_and_insertion():
    deleted = transcript_diff("find my notes", "find notes")
    inserted = transcript_diff("find notes", "find my notes")

    assert deleted[0]["type"] == "deletion"
    assert deleted[0]["reference"] == "my"
    assert inserted[0]["type"] == "insertion"
    assert inserted[0]["hypothesis"] == "my"


def test_diff_is_empty_for_exact_match():
    assert transcript_diff("find my notes", "Find my notes!") == []


def test_corpus_wer_reports_both_aggregations():
    """Corpus WER and mean-query WER differ when queries have unequal length; both matter."""
    pairs = [
        ("alpha beta gamma delta", "alpha beta gamma delta"),  # 0/4
        ("epsilon", "zeta"),  # 1/1
    ]

    aggregate = corpus_wer(pairs)

    assert aggregate["queries"] == 2
    assert aggregate["corpus_wer"] == pytest.approx(1 / 5)
    assert aggregate["mean_query_wer"] == pytest.approx(0.5)
    assert aggregate["exact_match_rate"] == pytest.approx(0.5)


def test_corpus_wer_counts_error_types():
    aggregate = corpus_wer([("alpha beta", "alpha gamma"), ("delta", "")])

    assert aggregate["substitutions"] == 1
    assert aggregate["deletions"] == 1
    assert aggregate["insertions"] == 0
    assert aggregate["total_reference_words"] == 3


def test_corpus_wer_rejects_empty_input():
    with pytest.raises(ValueError, match="No transcript pairs"):
        corpus_wer([])


def test_realistic_asr_error_from_the_project_domain():
    """The actual error Whisper made on synthesized speech during M9."""
    result = word_error_rate(
        "find my operating systems notes on deadlocks",
        "find my operating system's notes on deadlocks",
    )

    assert result.substitutions == 1
    assert result.wer == pytest.approx(1 / 7)
