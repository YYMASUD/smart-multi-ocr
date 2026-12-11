"""
utils.py — Logging setup, file handling, and export helpers.
"""

import csv
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from smart_ocr.config import LOG_FORMAT, LOG_LEVEL, OUTPUTS_DIR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(level: Optional[str] = None) -> None:
    """Configure the root logger with a standard format.

    Call this once at application start-up.  Subsequent calls are no-ops
    if handlers have already been added.

    Args:
        level: Logging level string (e.g. "DEBUG", "INFO").  Defaults to
               the value of ``LOG_LEVEL`` from config.
    """
    root = logging.getLogger()
    if root.handlers:
        return  # Already configured

    effective_level = level or LOG_LEVEL
    logging.basicConfig(
        level=getattr(logging, effective_level.upper(), logging.INFO),
        format=LOG_FORMAT,
    )
    logger.debug("Logging initialised at level %s.", effective_level)


# ---------------------------------------------------------------------------
# Bounding-box drawing
# ---------------------------------------------------------------------------

def draw_boxes(image_array: np.ndarray, boxes: List[List[int]], color=(0, 255, 0), thickness: int = 2) -> np.ndarray:
    """Draw bounding boxes on a copy of *image_array*.

    Args:
        image_array: BGR or RGB NumPy array.
        boxes:       List of [x1, y1, x2, y2] boxes.
        color:       BGR tuple for box colour (default green).
        thickness:   Line thickness in pixels.

    Returns:
        New NumPy array with boxes drawn.
    """
    import cv2

    out = image_array.copy()
    for box in boxes:
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
    return out


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def _make_output_path(prefix: str, ext: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = OUTPUTS_DIR / f"{prefix}_{timestamp}.{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def export_txt(text: str, prefix: str = "ocr_result") -> str:
    """Save *text* to a timestamped .txt file in the outputs directory.

    Returns:
        Absolute path of the written file.
    """
    path = _make_output_path(prefix, "txt")
    path.write_text(text, encoding="utf-8")
    logger.info("Exported TXT: %s", path)
    return str(path)


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles NumPy scalars/arrays."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def export_json(data: Any, prefix: str = "ocr_result") -> str:
    """Save *data* (any JSON-serialisable object) to a timestamped .json file.

    Returns:
        Absolute path of the written file.
    """
    path = _make_output_path(prefix, "json")
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, cls=_NumpyEncoder)
    logger.info("Exported JSON: %s", path)
    return str(path)


def export_csv(rows: List[Dict], prefix: str = "ocr_result") -> str:
    """Save a list of dicts as a CSV file.

    Args:
        rows:   List of dictionaries (all must share the same keys).
        prefix: Filename prefix.

    Returns:
        Absolute path of the written file.
    """
    if not rows:
        logger.warning("export_csv called with empty rows list.")
        return ""

    path = _make_output_path(prefix, "csv")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Exported CSV: %s", path)
    return str(path)


# ---------------------------------------------------------------------------
# Results summary builder
# ---------------------------------------------------------------------------

def build_comparison_rows(
    engine_results: List[Dict],
    scores: Optional[Dict[str, Dict]] = None,
) -> List[Dict]:
    """Build a list of dicts suitable for display as a comparison table.

    Args:
        engine_results: List of EngineResult dicts.
        scores:         Optional dict of {engine_name: {"CER": …, "WER": …}}.

    Returns:
        List of row dicts with keys: engine, text_preview, confidence, time, CER, WER, error.
    """
    rows = []
    for r in engine_results:
        name = r.get("engine", "?")
        text = r.get("text", "")
        sc = (scores or {}).get(name, {"CER": None, "WER": None})
        rows.append({
            "engine":        name,
            "text_preview":  (text[:120] + "…") if len(text) > 120 else text,
            "confidence":    r.get("confidence", 0.0),
            "time_s":        r.get("time", 0.0),
            "CER":           sc.get("CER"),
            "WER":           sc.get("WER"),
            "error":         r.get("error"),
        })
    return rows
