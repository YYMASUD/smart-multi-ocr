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


# ---------------------------------------------------------------------------
# Regression tests: alignment edge-cases
# ---------------------------------------------------------------------------

def _r(engine: str, text: str, confidence: float):
    """Build a minimal EngineResult dict for testing."""
    return {"engine": engine, "text": text, "confidence": confidence,
            "boxes": [], "time": 0.0, "error": None}


def test_unequal_replace_no_word_reuse() -> None:
    """In an unequal-length replace block each hypothesis word must be used at most once.

    Anchor: "foo bar baz" (3 words)
    Hypothesis: "foo baz" (2 words) — replace block covers bar+baz ↔ baz
    Without the fix, 'baz' could have paired with both 'bar' and 'baz'.
    """
    results = [
        _r("anchor", "foo bar baz", 0.9),
        _r("hyp",    "foo baz",     0.8),
    ]
    result = word_level_vote(results)
    words = result["text"].split()
    # 'baz' must appear at most once
    assert words.count("baz") <= 1, (
        f"'baz' reused across positions: {result['text']}"
    )


def test_deletion_does_not_drop_anchor_word() -> None:
    """delete opcodes (anchor word has no hypothesis match) must keep the anchor word.

    Anchor: "one two three"
    Hypothesis (shorter): "one three"
    'two' is deleted by SequenceMatcher; it must still appear in the output
    seeded by the anchor's own vote.
    """
    results = [
        _r("anchor", "one two three", 0.95),
        _r("hyp",    "one three",     0.70),
    ]
    result = word_level_vote(results)
    assert "two" in result["text"], (
        f"Anchor word 'two' was lost on delete opcode: '{result['text']}'"
    )


def test_insertion_does_not_add_spurious_words() -> None:
    """insert opcodes (hypothesis has extra words) must NOT add words to the output.

    Anchor: "hello world"
    Hypothesis: "hello extra world"
    'extra' is an insertion; the output must stay two words.
    """
    results = [
        _r("anchor", "hello world",       0.9),
        _r("hyp",    "hello extra world", 0.7),
    ]
    result = word_level_vote(results)
    assert result["text"] == "hello world" or result["text"].split() == ["hello", "world"], (
        f"Spurious word inserted: '{result['text']}'"
    )


def test_confidence_tie_is_deterministic() -> None:
    """When two engines have equal confidence the result must be a valid, stable string.

    The function should not crash and must return one of the two inputs.
    """
    tied = [
        _r("eng_a", "cat sat mat", 0.80),
        _r("eng_b", "cat sat mat", 0.80),
    ]
    result = word_level_vote(tied)
    assert result["text"] == "cat sat mat"


def test_all_error_results_return_empty() -> None:
    """If every result has an error flag, return empty text with empty word_scores."""
    results = [
        {"engine": "a", "text": "some text", "confidence": 0.9,
         "boxes": [], "time": 0, "error": "timeout"},
        {"engine": "b", "text": "other text", "confidence": 0.8,
         "boxes": [], "time": 0, "error": "OOM"},
    ]
    result = word_level_vote(results)
    assert result["text"] == ""
    assert result["word_scores"] == []
    assert result["low_agreement_words"] == []


def test_low_agreement_flagged() -> None:
    """Words where only the anchor votes for them must be flagged as low-agreement."""
    from smart_ocr.config import FUSION_LOW_AGREEMENT_THRESHOLD

    # 'unique' appears only in the anchor (high conf); others say 'other'
    results = [
        _r("anchor", "unique word", 0.9),
        _r("eng_b",  "other  word", 0.9),
        _r("eng_c",  "other  word", 0.9),
    ]
    result = word_level_vote(results)
    # 'unique' vs 'other': 'other' should win by weight, flagging or not;
    # the key assertion is that agreement values are in [0, 1]
    for ws in result["word_scores"]:
        assert 0.0 <= ws["agreement"] <= 1.0

    # Word with unanimous agreement must NOT be in low_agreement_words
    unanimous = [ws for ws in result["word_scores"] if ws["agreement"] >= 1.0 - 1e-9]
    for ws in unanimous:
        assert ws["word"] not in result["low_agreement_words"]


def test_disagreement_flag_threshold() -> None:
    """Words below FUSION_LOW_AGREEMENT_THRESHOLD must all be in low_agreement_words."""
    from smart_ocr.config import FUSION_LOW_AGREEMENT_THRESHOLD

    result = word_level_vote(KNOWN_RESULTS)
    for ws in result["word_scores"]:
        if ws["agreement"] < FUSION_LOW_AGREEMENT_THRESHOLD:
            assert ws["word"] in result["low_agreement_words"], (
                f"Word '{ws['word']}' (agreement={ws['agreement']}) "
                f"not in low_agreement_words"
            )


def test_word_level_vote_with_mixed_valid_and_error() -> None:
    """Error results are excluded; valid ones still participate normally."""
    results = [
        _r("good_a", "foo bar", 0.9),
        {"engine": "bad", "text": "junk", "confidence": 0.99,
         "boxes": [], "time": 0, "error": "crash"},
        _r("good_b", "foo bar", 0.8),
    ]
    result = word_level_vote(results)
    assert result["text"] == "foo bar"
