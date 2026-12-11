"""
evaluate.py — Module 6: OCR accuracy and timing metrics.

Uses ``jiwer`` for CER (Character Error Rate) and WER (Word Error Rate).
Normalises text before scoring: strip, collapse whitespace.
"""

import logging
import re
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def _normalise(text: str) -> str:
    """Strip and collapse all whitespace."""
    return re.sub(r"\s+", " ", text.strip())


def evaluate(prediction: str, ground_truth: Optional[str] = None) -> dict:
    """Compute CER and WER between *prediction* and *ground_truth*.

    If no ground truth is provided both values are returned as ``None``.

    Args:
        prediction:   The OCR output string to score.
        ground_truth: Reference text, or ``None`` / empty string.

    Returns:
        dict with keys ``"CER"`` and ``"WER"`` (floats or None).
    """
    if not ground_truth or not ground_truth.strip():
        return {"CER": None, "WER": None}

    pred_norm = _normalise(prediction)
    gt_norm = _normalise(ground_truth)

    if not pred_norm or not gt_norm:
        return {"CER": 1.0 if gt_norm else None, "WER": 1.0 if gt_norm else None}

    try:
        import jiwer

        cer_transform = jiwer.transforms.Compose([
            jiwer.transforms.Strip(),
            jiwer.transforms.ReduceToListOfListOfChars(),
        ])
        cer = jiwer.cer(
            gt_norm,
            pred_norm,
            truth_transform=cer_transform,
            hypothesis_transform=cer_transform,
        )
        wer = jiwer.wer(gt_norm, pred_norm)
        return {"CER": round(float(cer), 4), "WER": round(float(wer), 4)}
    except ImportError:
        logger.warning("jiwer is not installed; skipping CER/WER calculation.")
        return {"CER": None, "WER": None}
    except Exception as exc:
        logger.error("evaluate() error: %s", exc, exc_info=True)
        return {"CER": None, "WER": None}


def evaluate_all(
    engine_results: List[Dict],
    fusion_text: str,
    ground_truth: Optional[str] = None,
) -> Dict[str, dict]:
    """Evaluate all engine outputs and the fused result against ground truth.

    Args:
        engine_results: List of EngineResult dicts.
        fusion_text:    The final fused text string.
        ground_truth:   Optional reference text.

    Returns:
        Dict mapping engine name (or "fusion") → {"CER": …, "WER": …}.
    """
    scores: Dict[str, dict] = {}

    for r in engine_results:
        name = r.get("engine", "unknown")
        text = r.get("text", "")
        scores[name] = evaluate(text, ground_truth)

    scores["fusion"] = evaluate(fusion_text, ground_truth)
    return scores
