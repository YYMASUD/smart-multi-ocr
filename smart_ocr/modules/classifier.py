"""
classifier.py — Module 2: Image type detection.

Returns one of: "printed" | "handwritten" | "scene"

Version A (default): rule-based heuristics — HSV saturation, white-pixel ratio,
  Canny edge density, and stroke-width variance.
Version B (optional): loads a MobileNetV2 head from models/classifier.pth if the
  file exists; falls back to Version A otherwise.
"""

import logging
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from smart_ocr.config import (
    CLASSIFIER_EDGE_DENSITY_THRESHOLD,
    CLASSIFIER_SATURATION_THRESHOLD,
    CLASSIFIER_STROKE_VAR_THRESHOLD,
    CLASSIFIER_WEIGHTS_PATH,
    CLASSIFIER_WHITE_PIXEL_THRESHOLD,
)

logger = logging.getLogger(__name__)

ImageType = str  # "printed" | "handwritten" | "scene"


# ---------------------------------------------------------------------------
# Version A — rule-based
# ---------------------------------------------------------------------------

def _white_pixel_ratio(gray: np.ndarray) -> float:
    """Return the fraction of pixels brighter than 200 (near-white)."""
    return float(np.sum(gray > 200)) / gray.size


def _mean_saturation(bgr: np.ndarray) -> float:
    """Return the mean HSV saturation of the image (0–255)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 1]))


def _edge_density(gray: np.ndarray) -> float:
    """Return the fraction of edge pixels detected by Canny."""
    edges = cv2.Canny(gray, 50, 150)
    return float(np.sum(edges > 0)) / edges.size


def _stroke_width_variance(gray: np.ndarray) -> float:
    """Approximate stroke-width variance via distance transform on binarised image.

    A high variance indicates irregular, cursive strokes (handwriting);
    a low variance suggests uniform printed glyphs.
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if np.sum(binary) == 0:
        return 0.0
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    nonzero = dist[dist > 0]
    if nonzero.size == 0:
        return 0.0
    # Normalise by the mean so the threshold is scale-invariant
    mean_d = float(np.mean(nonzero))
    if mean_d == 0:
        return 0.0
    return float(np.var(nonzero) / (mean_d ** 2))


def _rule_based_classify(image_path: str) -> Tuple[ImageType, float]:
    """Classify the image using rule-based heuristics.

    Args:
        image_path: Path to the source image (original, not preprocessed).

    Returns:
        (label, confidence) where label ∈ {"printed", "handwritten", "scene"}
        and confidence is a rough 0–1 score.
    """
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        logger.warning("Classifier: could not load '%s'; defaulting to 'printed'.", image_path)
        return "printed", 0.5

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    saturation = _mean_saturation(bgr)
    white_ratio = _white_pixel_ratio(gray)
    edge_density = _edge_density(gray)
    stroke_var = _stroke_width_variance(gray)

    logger.debug(
        "Classifier features — saturation=%.1f, white_ratio=%.3f, "
        "edge_density=%.3f, stroke_var=%.4f",
        saturation,
        white_ratio,
        edge_density,
        stroke_var,
    )

    # Rule 1: Scene — high saturation or low white ratio with high edges
    if saturation > CLASSIFIER_SATURATION_THRESHOLD or (
        white_ratio < 0.5 and edge_density > CLASSIFIER_EDGE_DENSITY_THRESHOLD
    ):
        confidence = min(
            1.0,
            (saturation / CLASSIFIER_SATURATION_THRESHOLD + edge_density / CLASSIFIER_EDGE_DENSITY_THRESHOLD) / 2,
        )
        return "scene", round(confidence, 3)

    # Rule 2: Handwritten — high stroke variance (irregular widths)
    if stroke_var > CLASSIFIER_STROKE_VAR_THRESHOLD:
        confidence = min(1.0, stroke_var / (CLASSIFIER_STROKE_VAR_THRESHOLD * 3))
        return "handwritten", round(confidence, 3)

    # Rule 3: Printed — high white ratio, low variance
    confidence = min(1.0, white_ratio / CLASSIFIER_WHITE_PIXEL_THRESHOLD)
    return "printed", round(confidence, 3)


# ---------------------------------------------------------------------------
# Version B — optional MobileNetV2-based classifier
# ---------------------------------------------------------------------------

def _load_mobilenet_model():
    """Load the MobileNetV2 classifier if the weights file exists.

    Returns:
        (model, transform, label_map) or None if unavailable.
    """
    if not CLASSIFIER_WEIGHTS_PATH.exists():
        return None

    try:
        import torch
        import torchvision.models as models
        import torchvision.transforms as T

        label_map = {0: "printed", 1: "handwritten", 2: "scene"}
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = torch.nn.Linear(model.last_channel, 3)
        state = torch.load(str(CLASSIFIER_WEIGHTS_PATH), map_location="cpu")
        model.load_state_dict(state)
        model.eval()

        transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        logger.info("Loaded MobileNetV2 classifier from %s.", CLASSIFIER_WEIGHTS_PATH)
        return model, transform, label_map
    except Exception as exc:
        logger.warning("Could not load classifier model: %s. Falling back to rules.", exc)
        return None


_model_cache = None  # module-level cache; loaded once per process


def _mobilenet_classify(image_path: str) -> Tuple[ImageType, float]:
    """Classify using the cached MobileNetV2 model.

    Returns:
        (label, confidence) or falls back to rule-based on error.
    """
    global _model_cache  # noqa: PLW0603
    if _model_cache is None:
        _model_cache = _load_mobilenet_model()

    if _model_cache is None:
        return _rule_based_classify(image_path)

    model, transform, label_map = _model_cache
    try:
        import torch
        from PIL import Image as PILImage

        pil = PILImage.open(str(image_path)).convert("RGB")
        tensor = transform(pil).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze()
            pred_idx = int(torch.argmax(probs).item())
            confidence = float(probs[pred_idx].item())
        return label_map[pred_idx], round(confidence, 3)
    except Exception as exc:
        logger.warning("MobileNetV2 inference failed: %s. Falling back to rules.", exc)
        return _rule_based_classify(image_path)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify_image(image_path: str) -> dict:
    """Classify an image as "printed", "handwritten", or "scene".

    Uses MobileNetV2 weights if available; otherwise applies rule-based heuristics.

    Args:
        image_path: Path to the source image (should be the original, not clean version).

    Returns:
        dict with keys:
            ``"type"``       – ImageType ("printed" | "handwritten" | "scene"),
            ``"confidence"`` – float 0–1,
            ``"method"``     – "mobilenet" | "rule_based".
    """
    if CLASSIFIER_WEIGHTS_PATH.exists():
        label, conf = _mobilenet_classify(image_path)
        method = "mobilenet"
    else:
        label, conf = _rule_based_classify(image_path)
        method = "rule_based"

    logger.info("Image type: %s (confidence=%.3f, method=%s)", label, conf, method)
    return {"type": label, "confidence": conf, "method": method}
