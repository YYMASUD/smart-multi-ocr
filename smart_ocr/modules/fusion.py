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
    2. Choose the anchor = the highest-confidence result.  On a tie the
       engine that appears earliest in *results* wins (deterministic).
    3. Align each other result to the anchor word-by-word.
    4. For each anchor position, accumulate votes.  When all engines report
       zero confidence, votes are unweighted (each engine counts equally).
    5. At each position, select the winning word.  Ties are broken
       alphabetically by normalised word so the output is fully deterministic.
    6. Return the final text plus per-word agreement scores.

    **Important**: confidence values reported by different engines are
    *not* cross-engine calibrated.  Within a single run they are used
    as relative weights, but should not be compared between engines or
    interpreted as absolute accuracy estimates.

    Low-agreement words (agreement < FUSION_LOW_AGREEMENT_THRESHOLD) are
    flagged so the UI can highlight them.

    Args:
        results: List of EngineResult dicts.

    Returns:
        FusionResult with keys:
            ``"text"``             – final fused text string,
            ``"method"``           – "word_level_vote",
            ``"word_scores"``      – list of {"word": str, "agreement": float},
            ``"low_agreement_words"`` – list of word strings below threshold,
            ``"all_engines_failed"`` – True when every input had an error/was empty.
    """
    valid = _valid_results(results)
    if not valid:
        return {
            "text": "",
            "method": "word_level_vote",
            "word_scores": [],
            "low_agreement_words": [],
            "all_engines_failed": True,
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
            "all_engines_failed": False,
        }

    # Step 2: anchor = highest confidence (stable: earliest in list on tie)
    anchor = max(
        enumerate(valid),
        key=lambda iv: (float(iv[1].get("confidence", 0.0)), -iv[0]),
    )[1]
    anchor_words = _tokenise(anchor["text"])

    # When all engines report zero confidence use equal weighting (1.0 each).
    raw_confs = [float(r.get("confidence", 0.0)) for r in valid]
    total_raw = sum(raw_confs)
    if total_raw == 0.0:
        confs = [1.0] * len(valid)
        total_weight = float(len(valid))
    else:
        confs = raw_confs
        total_weight = total_raw
    anchor_conf = confs[valid.index(anchor)]

    logger.debug(
        "word_level_vote: anchor engine=%s (%d words)", anchor["engine"], len(anchor_words)
    )

    if not anchor_words:
        # Anchor is empty; try other engines in confidence order
        for r in sorted(valid, key=lambda x: float(x.get("confidence", 0.0)), reverse=True):
            if _tokenise(r["text"]):
                return {
                    "text": r["text"],
                    "method": "word_level_vote",
                    "word_scores": [{"word": w, "agreement": 0.5}
                                    for w in _tokenise(r["text"])],
                    "low_agreement_words": _tokenise(r["text"]),
                    "all_engines_failed": False,
                }
        return {
            "text": "",
            "method": "word_level_vote",
            "word_scores": [],
            "low_agreement_words": [],
            "all_engines_failed": True,
        }

    # Step 3–4: accumulate per-position votes
    # votes[i] = {word_lower: total_weight}
    votes: List[Dict[str, float]] = [{} for _ in anchor_words]

    # Seed with anchor votes
    for i, aw in enumerate(anchor_words):
        key = aw.lower()
        votes[i][key] = votes[i].get(key, 0.0) + anchor_conf

    # Store original-case mapping (first-seen wins; anchor words seeded first)
    original_case: Dict[str, str] = {aw.lower(): aw for aw in anchor_words}

    for r, r_conf in zip(valid, confs):
        if r is anchor:
            continue
        hyp_words = _tokenise(r["text"])
        aligned = _align_words(anchor_words, hyp_words)

        for pos, (aw, hw) in enumerate(aligned):
            if pos >= len(votes):
                break
            if hw is not None:
                key = hw.lower()
                votes[pos][key] = votes[pos].get(key, 0.0) + r_conf
                if key not in original_case:
                    original_case[key] = hw

    # Step 5: pick the winning word at each position.
    # Tie-break: alphabetical order of the normalised key → fully deterministic.
    final_words: List[str] = []
    word_scores: List[Dict] = []
    low_agreement_words: List[str] = []

    for i, vote_dict in enumerate(votes):
        if not vote_dict:
            word = anchor_words[i]
            best_weight = anchor_conf
        else:
            max_weight = max(vote_dict.values())
            # Collect all keys at max weight, sort for determinism
            best_keys = sorted(k for k, v in vote_dict.items() if v == max_weight)
            best_key = best_keys[0]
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
        "all_engines_failed": False,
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
