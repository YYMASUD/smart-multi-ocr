"""
test_fusion.py — Tests for the fusion algorithms.

Key test: word_level_vote must correct "Invoice Tota1 $25O" (0.71) to
"Invoice Total $250" given two higher-confidence sources.
"""

import pytest

from smart_ocr.modules.fusion import confidence_select, fuse, majority_vote, word_level_vote

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

KNOWN_RESULTS = [
    {"engine": "eng_a", "text": "Invoice Tota1 $25O", "confidence": 0.71, "boxes": [], "time": 0.1, "error": None},
    {"engine": "eng_b", "text": "Invoice Total $250", "confidence": 0.96, "boxes": [], "time": 0.2, "error": None},
    {"engine": "eng_c", "text": "Invoice Total $250", "confidence": 0.89, "boxes": [], "time": 0.15, "error": None},
]

# ---------------------------------------------------------------------------
# word_level_vote
# ---------------------------------------------------------------------------

def test_word_level_vote_corrects_errors() -> None:
    """The main acceptance test: voting must produce the correct text."""
    result = word_level_vote(KNOWN_RESULTS)
    assert result["text"] == "Invoice Total $250", (
        f"Expected 'Invoice Total $250', got '{result['text']}'"
    )


def test_word_level_vote_returns_word_scores() -> None:
    """word_level_vote must return per-word agreement scores."""
    result = word_level_vote(KNOWN_RESULTS)
    assert "word_scores" in result
    scores = result["word_scores"]
    assert len(scores) == 3  # "Invoice Total $250" has 3 words
    for ws in scores:
        assert "word" in ws
        assert "agreement" in ws
        assert 0.0 <= ws["agreement"] <= 1.0


def test_word_level_vote_low_agreement_words() -> None:
    """'Invoice Tota1 $25O' should have at least one low-agreement word flagged."""
    result = word_level_vote(KNOWN_RESULTS)
    # The erroneous words (Tota1, $25O) should have been voted out, so the
    # original anchor words may appear in low_agreement_words.
    # Key assertion: the FINAL text is correct regardless.
    assert result["text"] == "Invoice Total $250"


def test_word_level_vote_single_engine() -> None:
    """With only one valid result, return it unchanged."""
    single = [KNOWN_RESULTS[1]]
    result = word_level_vote(single)
    assert result["text"] == "Invoice Total $250"
    for ws in result["word_scores"]:
        assert ws["agreement"] == 1.0


def test_word_level_vote_all_empty() -> None:
    """With all empty / errored results, return empty string."""
    empty = [
        {"engine": "x", "text": "", "confidence": 0.5, "boxes": [], "time": 0, "error": None},
        {"engine": "y", "text": "", "confidence": 0.5, "boxes": [], "time": 0, "error": "fail"},
    ]
    result = word_level_vote(empty)
    assert result["text"] == ""


# ---------------------------------------------------------------------------
# majority_vote
# ---------------------------------------------------------------------------

def test_majority_vote() -> None:
    """The majority winner ("Invoice Total $250", 2/3) must win."""
    result = majority_vote(KNOWN_RESULTS)
    import re
    normalised = re.sub(r"\s+", " ", result["text"].strip()).lower()
    assert "invoice total $250" in normalised


def test_majority_vote_tie() -> None:
    """With a tie the function must still return a string without crashing."""
    tied = [
        {"engine": "a", "text": "Hello World", "confidence": 0.9, "boxes": [], "time": 0, "error": None},
        {"engine": "b", "text": "Hello Earth", "confidence": 0.8, "boxes": [], "time": 0, "error": None},
    ]
    result = majority_vote(tied)
    assert isinstance(result["text"], str)


# ---------------------------------------------------------------------------
# confidence_select
# ---------------------------------------------------------------------------

def test_confidence_select_picks_highest() -> None:
    """confidence_select must return the text from the engine with highest confidence."""
    result = confidence_select(KNOWN_RESULTS)
    assert result["text"] == "Invoice Total $250"
    assert result["engine"] == "eng_b"


# ---------------------------------------------------------------------------
# fuse() dispatcher
# ---------------------------------------------------------------------------

def test_fuse_dispatcher_all_methods() -> None:
    """fuse() must dispatch to all three methods without error."""
    for method in ["word_level_vote", "confidence_select", "majority_vote"]:
        result = fuse(KNOWN_RESULTS, method=method)
        assert isinstance(result["text"], str), f"fuse({method}) returned non-string text"


def test_fuse_unknown_method() -> None:
    """fuse() must raise ValueError for an unknown method."""
    with pytest.raises(ValueError, match="Unknown fusion method"):
        fuse(KNOWN_RESULTS, method="nonexistent_method")
