"""
router.py — Module 3: Engine selection based on image type and mode.

Modes:
    "auto"   – route to the engines best suited for the detected image type
    "all"    – use all five engines
    "manual" – caller provides the engine list explicitly
"""

import logging
from typing import List, Optional

from smart_ocr.config import (
    ALL_ENGINES,
    ENGINE_ROUTING,
    TROCR_HANDWRITTEN_MODEL,
    TROCR_PRINTED_MODEL,
)

logger = logging.getLogger(__name__)


def select_engines(
    image_type: str,
    mode: str = "auto",
    manual_engines: Optional[List[str]] = None,
) -> dict:
    """Return the list of engines to run and the TrOCR model variant to use.

    Args:
        image_type: One of "printed", "handwritten", "scene".
        mode: One of "auto", "all", "manual".
        manual_engines: List of engine names provided by the user when
                        ``mode == "manual"``.  Ignored for other modes.

    Returns:
        dict with keys:
            ``"engines"``      – list of engine name strings (lowercase),
            ``"trocr_model"``  – HuggingFace model ID for TrOCR,
            ``"mode"``         – the effective mode string,
            ``"image_type"``   – the input image_type.

    Raises:
        ValueError: If an unrecognised mode is passed.
    """
    mode = mode.lower().strip()

    if mode == "all":
        engines = list(ALL_ENGINES)
        logger.info("Mode=all — running all engines: %s", engines)

    elif mode == "manual":
        if not manual_engines:
            logger.warning("Mode=manual but no engines specified; falling back to auto.")
            mode = "auto"
            engines = _auto_engines(image_type)
        else:
            engines = [e.lower().strip() for e in manual_engines if e.lower().strip() in ALL_ENGINES]
            unknown = [e for e in manual_engines if e.lower().strip() not in ALL_ENGINES]
            if unknown:
                logger.warning("Unknown engines ignored: %s", unknown)
            if not engines:
                logger.warning("No valid engines in manual list; falling back to auto.")
                mode = "auto"
                engines = _auto_engines(image_type)
            else:
                logger.info("Mode=manual — engines: %s", engines)

    elif mode == "auto":
        engines = _auto_engines(image_type)

    else:
        raise ValueError(
            f"Unknown mode '{mode}'. Expected one of: 'auto', 'all', 'manual'."
        )

    # Determine the TrOCR model variant
    trocr_model = (
        TROCR_HANDWRITTEN_MODEL if image_type == "handwritten" else TROCR_PRINTED_MODEL
    )

    return {
        "engines": engines,
        "trocr_model": trocr_model,
        "mode": mode,
        "image_type": image_type,
    }


def _auto_engines(image_type: str) -> List[str]:
    """Look up the routing table for *image_type*.

    Falls back to all engines if the type is unrecognised.
    """
    engines = ENGINE_ROUTING.get(image_type)
    if engines is None:
        logger.warning(
            "Unknown image_type '%s'; routing to all engines.", image_type
        )
        engines = list(ALL_ENGINES)
    else:
        logger.info("Mode=auto, type=%s — engines: %s", image_type, engines)
    return list(engines)
