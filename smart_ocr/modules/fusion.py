"""
fusion.py — Module 5: Result fusion algorithms.

Three methods are provided:

1. ``majority_vote``    — most common full-text output (normalised).
2. ``confidence_select``— output of the highest-confidence engine.
3. ``word_level_vote``  — ROVER-style word-level weighted voting (the main method).

``word_level_vote`` also returns per-word agreement scores so the UI can
highlight low-confidence words.
"""

import logging
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

from smart_ocr.config import (
    FUSION_CHAR_SIMILARITY_THRESHOLD,
    FUSION_LOW_AGREEMENT_THRESHOLD,
)

logger = logging.getLogger(__name__)

FusionResult = Dict[str, Any]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    """Strip and collapse all whitespace; lower-case."""
    return re.sub(r"\s+", " ", text.strip()).lower()


def _tokenise(text: str) -> List[str]:
    """Split on whitespace, returning non-empty tokens."""
    return [t for t in text.split() if t]


def _valid_results(results: List[Dict]) -> List[Dict]:
    """Filter out failed or empty results."""
    return [r for r in results if not r.get("error") and r.get("text", "").strip()]


# ---------------------------------------------------------------------------
# Method 1: Majority vote (full-text)
# ---------------------------------------------------------------------------

def majority_vote(results: List[Dict]) -> FusionResult:
    """Return the most common full-text output across engines.

    Normalises whitespace and case for comparison, but returns the
    original-case version of the winning text.

    Args:
        results: List of EngineResult dicts.

    Returns:
        FusionResult with keys ``"text"``, ``"method"``, ``"agreement"``.
    """
    valid = _valid_results(results)
    if not valid:
        return {"text": "", "method": "majority_vote", "agreement": 0.0}

    # Map normalised → original
    norm_to_original: Dict[str, str] = {}
    for r in valid:
        norm = _normalise(r["text"])
        if norm not in norm_to_original:
            norm_to_original[norm] = r["text"]

    counts = Counter(_normalise(r["text"]) for r in valid)
    best_norm, best_count = counts.most_common(1)[0]
    agreement = best_count / len(valid)

    logger.debug("majority_vote: best='%s…' (agreement=%.2f)", best_norm[:40], agreement)
    return {
        "text": norm_to_original[best_norm],
        "method": "majority_vote",
        "agreement": round(agreement, 3),
    }


# ---------------------------------------------------------------------------
# Method 2: Confidence select
# ---------------------------------------------------------------------------

def confidence_select(results: List[Dict]) -> FusionResult:
    """Return the output of the engine with the highest average confidence.

    Args:
        results: List of EngineResult dicts.

    Returns:
        FusionResult with keys ``"text"``, ``"method"``, ``"engine"``, ``"confidence"``.
    """
    valid = _valid_results(results)
    if not valid:
        return {"text": "", "method": "confidence_select", "engine": None, "confidence": 0.0}

    best = max(valid, key=lambda r: float(r.get("confidence", 0.0)))
    logger.debug(
        "confidence_select: engine=%s, confidence=%.4f", best["engine"], best["confidence"]
    )
    return {
        "text": best["text"],
        "method": "confidence_select",
        "engine": best["engine"],
        "confidence": best["confidence"],
    }


# ---------------------------------------------------------------------------
# Method 3: Word-level vote (ROVER-style)
# ---------------------------------------------------------------------------

def _char_similarity(a: str, b: str) -> float:
    """Return character-level SequenceMatcher ratio between two strings."""
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _align_words(
    anchor_words: List[str], hypothesis_words: List[str]
) -> List[Tuple[Optional[str], Optional[str]]]:
    """Align hypothesis words to anchor words using SequenceMatcher.

    Returns a list of (anchor_word, hyp_word | None) pairs indexed by
    anchor position.  ``hyp_word`` is ``None`` when no hypothesis word
    was matched to that anchor slot.

    Design decisions
    ----------------
    * ``"equal"`` and equal-length ``"replace"`` blocks are paired 1-to-1.
    * Unequal-length ``"replace"`` blocks are resolved greedily **without
      reuse**: each hypothesis word is claimed at most once.  For every
      anchor word we find the best available (not yet matched) hypothesis
      word by character similarity; if the best similarity is below
      ``FUSION_CHAR_SIMILARITY_THRESHOLD`` the anchor slot gets ``None``.
    * ``"delete"`` (anchor word has no counterpart) → ``(anchor_word, None)``.
    * ``"insert"`` (hypothesis has extra words the anchor doesn't) →
      those words are intentionally **not** added to the aligned list,
      because the alignment is anchor-indexed.  Their vote weight is
      already distributed to the nearest equal/replace positions by
      SequenceMatcher; completely novel insertions (e.g. hallucinated
      words) are silently dropped, which is the safest behaviour.
    """
    sm = SequenceMatcher(None, anchor_words, hypothesis_words, autojunk=False)
    aligned: List[Tuple[Optional[str], Optional[str]]] = []

    for opcode, a0, a1, b0, b1 in sm.get_opcodes():
        a_block = anchor_words[a0:a1]
        b_block = hypothesis_words[b0:b1]

        if opcode == "equal":
            for aw, bw in zip(a_block, b_block):
                aligned.append((aw, bw))

        elif opcode == "replace":
            if len(a_block) == len(b_block):
                # 1-to-1 pairing — straightforward
                for aw, bw in zip(a_block, b_block):
                    aligned.append((aw, bw))
            else:
                # Unequal lengths: greedy 1-to-1 matching by character
                # similarity, each hypothesis word used at most once.
                available = list(b_block)  # pool of unmatched hypothesis words
                for aw in a_block:
                    best_idx = -1
                    best_sim = -1.0
                    for idx, bw in enumerate(available):
                        sim = _char_similarity(aw, bw)
                        if sim > best_sim:
                            best_sim = sim
                            best_idx = idx
                    if best_idx >= 0 and best_sim >= FUSION_CHAR_SIMILARITY_THRESHOLD:
                        aligned.append((aw, available.pop(best_idx)))
                    else:
                        aligned.append((aw, None))

        elif opcode == "delete":
            # Anchor word has no hypothesis counterpart
            for aw in a_block:
                aligned.append((aw, None))

        elif opcode == "insert":
            # Hypothesis has words the anchor does not; skip them (anchor-indexed view)
            pass

    return aligned


def word_level_vote(results: List[Dict]) -> FusionResult:
    """ROVER-style word-level weighted voting.

    Algorithm
    ---------
    1. Filter out failed / empty results.
    2. Choose the anchor = the highest-confidence result.
    3. Align each other result to the anchor word-by-word.
    4. For each anchor position, accumulate votes weighted by engine confidence.
    5. At each position, select the word with the highest total weight.
    6. Return the final text plus per-word agreement scores.

    Low-agreement words (agreement < FUSION_LOW_AGREEMENT_THRESHOLD) are flagged
    so the UI can highlight them.

    Args:
        results: List of EngineResult dicts.

    Returns:
        FusionResult with keys:
            ``"text"``             – final fused text string,
            ``"method"``           – "word_level_vote",
            ``"word_scores"``      – list of {"word": str, "agreement": float},
            ``"low_agreement_words"`` – list of word strings below threshold.
    """
    valid = _valid_results(results)
    if not valid:
        return {
            "text": "",
            "method": "word_level_vote",
            "word_scores": [],
            "low_agreement_words": [],
        }

    # Single result shortcut
    if len(valid) == 1:
        words = _tokenise(valid[0]["text"])
        word_scores = [{"word": w, "agreement": 1.0} for w in words]
        return {
            "text": valid[0]["text"],
            "method": "word_level_vote",
            "word_scores": word_scores,
            "low_agreement_words": [],
        }

    # Step 2: anchor = highest confidence
    anchor = max(valid, key=lambda r: float(r.get("confidence", 0.0)))
    anchor_words = _tokenise(anchor["text"])
    anchor_conf = float(anchor.get("confidence", 1.0))

    logger.debug(
        "word_level_vote: anchor engine=%s (%d words)", anchor["engine"], len(anchor_words)
    )

    if not anchor_words:
        # Anchor is empty; just join all texts
        all_text = " ".join(r["text"] for r in valid)
        return {
            "text": all_text,
            "method": "word_level_vote",
            "word_scores": [],
            "low_agreement_words": [],
        }

    # Step 3–4: accumulate per-position votes
    # votes[i] = {word_lower: total_weight}
    votes: List[Dict[str, float]] = [{} for _ in anchor_words]

    # Seed with anchor votes
    for i, aw in enumerate(anchor_words):
        key = aw.lower()
        votes[i][key] = votes[i].get(key, 0.0) + anchor_conf

    # Store original-case mapping for each normalised word
    original_case: Dict[str, str] = {aw.lower(): aw for aw in anchor_words}

    for r in valid:
        if r is anchor:
            continue
        hyp_words = _tokenise(r["text"])
        engine_conf = float(r.get("confidence", 0.5))
        aligned = _align_words(anchor_words, hyp_words)

        for pos, (aw, hw) in enumerate(aligned):
            if pos >= len(votes):
                break
            if hw is not None:
                key = hw.lower()
                votes[pos][key] = votes[pos].get(key, 0.0) + engine_conf
                # Prefer original case of the first occurrence
                if key not in original_case:
                    original_case[key] = hw

    # Step 5: pick the highest-weight word at each position
    final_words: List[str] = []
    word_scores: List[Dict] = []
    low_agreement_words: List[str] = []

    total_weight = sum(float(r.get("confidence", 0.5)) for r in valid)

    for i, vote_dict in enumerate(votes):
        if not vote_dict:
            # Keep anchor word unchanged
            word = anchor_words[i]
            agreement = anchor_conf / total_weight if total_weight else 0.0
        else:
            best_key = max(vote_dict, key=vote_dict.__getitem__)
            best_weight = vote_dict[best_key]
            word = original_case.get(best_key, best_key)
            agreement = best_weight / total_weight if total_weight else 0.0

        final_words.append(word)
        word_scores.append({"word": word, "agreement": round(min(1.0, agreement), 4)})
        if agreement < FUSION_LOW_AGREEMENT_THRESHOLD:
            low_agreement_words.append(word)

    text = " ".join(final_words)
    logger.debug("word_level_vote result (%d words, %d low-agreement).",
                 len(final_words), len(low_agreement_words))

    return {
        "text": text,
        "method": "word_level_vote",
        "word_scores": word_scores,
        "low_agreement_words": low_agreement_words,
    }


# ---------------------------------------------------------------------------
# Dispatch helper
# ---------------------------------------------------------------------------

_FUSION_METHODS = {
    "majority_vote":    majority_vote,
    "confidence_select": confidence_select,
    "word_level_vote":  word_level_vote,
}


def fuse(results: List[Dict], method: str = "word_level_vote") -> FusionResult:
    """Dispatch to the named fusion method.

    Args:
        results: List of EngineResult dicts.
        method:  One of "majority_vote", "confidence_select", "word_level_vote".

    Returns:
        FusionResult dict.

    Raises:
        ValueError: If the method name is unrecognised.
    """
    fn = _FUSION_METHODS.get(method)
    if fn is None:
        raise ValueError(
            f"Unknown fusion method '{method}'. "
            f"Choose from: {list(_FUSION_METHODS)}"
        )
    return fn(results)
