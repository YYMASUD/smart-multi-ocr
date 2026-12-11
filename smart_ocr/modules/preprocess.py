"""
preprocess.py — Module 1: Image cleaning and normalisation pipeline.

Tesseract works best on the CLEAN (binarised) image.
Deep-learning engines (EasyOCR, PaddleOCR, TrOCR, docTR) use the ORIGINAL image.
"""

import logging
import os
import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from smart_ocr.config import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID,
    OUTPUTS_DIR,
    PREPROCESS_DESKEW_THRESHOLD,
    PREPROCESS_MIN_HEIGHT,
)

logger = logging.getLogger(__name__)


def _load_image(image_path: str) -> np.ndarray:
    """Load an image file (JPG, PNG, BMP, TIFF) or convert the first PDF page.

    Args:
        image_path: Path to the input file.

    Returns:
        BGR NumPy array.

    Raises:
        ValueError: If the file cannot be loaded or the format is unsupported.
    """
    path = Path(image_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        try:
            from pdf2image import convert_from_path  # optional dependency
            from pdf2image.exceptions import PDFInfoNotInstalledError

            # Count pages first so we can warn about multi-page PDFs.
            # We always process ONLY the first page.
            try:
                from pdf2image import pdfinfo_from_path
                info = pdfinfo_from_path(str(path))
                total_pages = info.get("Pages", 1)
            except Exception:
                total_pages = None  # pdfinfo not available; skip page check

            if total_pages is not None and total_pages > 1:
                logger.warning(
                    "PDF '%s' has %d pages. Only the first page will be processed. "
                    "Multi-page PDF support is not yet implemented.",
                    image_path,
                    total_pages,
                )

            pages = convert_from_path(str(path), first_page=1, last_page=1, dpi=300)
            if not pages:
                raise ValueError(f"PDF '{image_path}' has no pages.")
            pil_img = pages[0].convert("RGB")
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except ImportError as exc:
            raise ImportError(
                "pdf2image is required to process PDF files. "
                "Install it with: pip install pdf2image\n"
                "Also requires the 'poppler' system binary (see README)."
            ) from exc

    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    if suffix not in supported:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Supported: {sorted(supported)}"
        )

    img = cv2.imread(str(path))
    if img is None:
        # Fallback via Pillow (handles some edge cases OpenCV misses)
        try:
            pil_img = Image.open(str(path)).convert("RGB")
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise ValueError(f"Cannot load image '{image_path}': {exc}") from exc

    return img


def _deskew(gray: np.ndarray, threshold_deg: float) -> np.ndarray:
    """Rotate the image to correct skew if the angle exceeds *threshold_deg*.

    Uses minAreaRect on the set of non-zero pixels to estimate the skew angle.

    Args:
        gray: Grayscale NumPy array.
        threshold_deg: Minimum absolute angle (degrees) to trigger rotation.

    Returns:
        Deskewed grayscale array (same dtype as input).
    """
    # Invert so text is white on black, then find non-zero (text) pixels
    inverted = cv2.bitwise_not(gray)
    coords = np.column_stack(np.where(inverted > 0))
    if coords.shape[0] < 5:
        logger.debug("Not enough pixels to estimate skew; skipping deskew.")
        return gray

    angle = cv2.minAreaRect(coords)[-1]
    # minAreaRect returns angles in [-90, 0); map to a human-readable skew
    if angle < -45:
        angle = 90 + angle

    logger.debug("Estimated skew angle: %.2f°", angle)
    if abs(angle) <= threshold_deg:
        logger.debug("Angle within threshold (%.2f°); skipping rotation.", threshold_deg)
        return gray

    h, w = gray.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    logger.debug("Deskewed by %.2f°.", angle)
    return rotated


def preprocess(
    image_path: str,
    output_dir: Optional[str] = None,
) -> dict:
    """Full preprocessing pipeline for a single image.

    Steps
    -----
    1. Load (supports JPG, PNG, BMP, TIFF, PDF first-page).
    2. Grayscale conversion.
    3. Denoising (fastNlMeansDenoising).
    4. Deskew (minAreaRect; only if |angle| > PREPROCESS_DESKEW_THRESHOLD).
    5. Upscale if height < PREPROCESS_MIN_HEIGHT.
    6. CLAHE contrast enhancement.
    7. Adaptive Gaussian threshold → binary image.
    8. Save clean image alongside the original copy.

    Args:
        image_path: Path to the source image or PDF.
        output_dir: Directory for saving processed files.
                    Defaults to ``OUTPUTS_DIR / "preprocessed"``.

    Returns:
        dict with keys:
            ``"original"`` – path to the (copied) original image,
            ``"clean"``    – path to the binarised clean image,
            ``"original_array"`` – BGR NumPy array of the original,
            ``"clean_array"``    – grayscale (binary) NumPy array.
    """
    logger.info("Preprocessing: %s", image_path)

    out_dir = Path(output_dir) if output_dir else OUTPUTS_DIR / "preprocessed"
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(image_path).stem

    # --- Step 1: Load --------------------------------------------------------
    bgr = _load_image(image_path)

    # Save a copy of the original (may differ from source if PDF was converted)
    original_path = str(out_dir / f"{stem}_original.png")
    cv2.imwrite(original_path, bgr)

    # --- Step 2: Grayscale ---------------------------------------------------
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # --- Step 3: Denoise -----------------------------------------------------
    denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)

    # --- Step 4: Deskew ------------------------------------------------------
    deskewed = _deskew(denoised, PREPROCESS_DESKEW_THRESHOLD)

    # --- Step 5: Upscale if too small ----------------------------------------
    h, w = deskewed.shape[:2]
    if h < PREPROCESS_MIN_HEIGHT:
        scale = PREPROCESS_MIN_HEIGHT / h
        new_w = int(w * scale)
        deskewed = cv2.resize(deskewed, (new_w, PREPROCESS_MIN_HEIGHT), interpolation=cv2.INTER_CUBIC)
        logger.debug("Upscaled from h=%d to h=%d (scale=%.2fx).", h, PREPROCESS_MIN_HEIGHT, scale)

    # --- Step 6: CLAHE -------------------------------------------------------
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    enhanced = clahe.apply(deskewed)

    # --- Step 7: Adaptive threshold ------------------------------------------
    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=10,
    )

    # --- Step 8: Save clean image --------------------------------------------
    clean_path = str(out_dir / f"{stem}_clean.png")
    cv2.imwrite(clean_path, binary)

    logger.info("Preprocessing complete. Original: %s | Clean: %s", original_path, clean_path)

    return {
        "original": original_path,
        "clean": clean_path,
        "original_array": bgr,
        "clean_array": binary,
    }
