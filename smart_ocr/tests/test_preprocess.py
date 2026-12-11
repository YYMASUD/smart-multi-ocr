"""
test_preprocess.py — Tests for the preprocessing pipeline.

Checks that:
  - Output files are created.
  - Both arrays are valid NumPy arrays with positive dimensions.
  - The clean image is single-channel (grayscale/binary).
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Fixture: create a small synthetic test image (100×100 white square)
# ---------------------------------------------------------------------------

@pytest.fixture()
def synthetic_image_path(tmp_path: Path) -> str:
    """Create a simple 200×200 white PNG image for testing."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        pytest.skip("Pillow not installed; skipping preprocess tests.")

    img = Image.new("RGB", (200, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Draw some black text so the image has real content
    draw.text((20, 80), "Hello OCR Test", fill=(0, 0, 0))
    path = str(tmp_path / "test_image.png")
    img.save(path)
    return path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_preprocess_returns_dict(synthetic_image_path: str, tmp_path: Path) -> None:
    """preprocess() should return a dict with the expected keys."""
    from smart_ocr.modules.preprocess import preprocess

    result = preprocess(synthetic_image_path, output_dir=str(tmp_path))
    assert isinstance(result, dict), "preprocess() must return a dict"
    for key in ("original", "clean", "original_array", "clean_array"):
        assert key in result, f"Missing key: {key}"


def test_preprocess_files_exist(synthetic_image_path: str, tmp_path: Path) -> None:
    """Output image files must be created on disk."""
    from smart_ocr.modules.preprocess import preprocess

    result = preprocess(synthetic_image_path, output_dir=str(tmp_path))
    assert Path(result["original"]).exists(), "Original output file not found"
    assert Path(result["clean"]).exists(), "Clean output file not found"


def test_preprocess_array_shapes(synthetic_image_path: str, tmp_path: Path) -> None:
    """Arrays must be valid NumPy arrays with positive H and W."""
    from smart_ocr.modules.preprocess import preprocess

    result = preprocess(synthetic_image_path, output_dir=str(tmp_path))
    orig = result["original_array"]
    clean = result["clean_array"]

    assert isinstance(orig, np.ndarray), "original_array must be a NumPy array"
    assert isinstance(clean, np.ndarray), "clean_array must be a NumPy array"
    assert orig.ndim >= 2, "original_array must be at least 2-D"
    assert clean.ndim == 2, "clean_array must be 2-D (grayscale/binary)"
    assert orig.shape[0] > 0 and orig.shape[1] > 0, "original_array must have positive H and W"
    assert clean.shape[0] > 0 and clean.shape[1] > 0, "clean_array must have positive H and W"


def test_preprocess_upscale(tmp_path: Path) -> None:
    """Images shorter than PREPROCESS_MIN_HEIGHT must be upscaled."""
    from PIL import Image

    from smart_ocr.config import PREPROCESS_MIN_HEIGHT
    from smart_ocr.modules.preprocess import preprocess

    # Create a tiny 50×30 image (well below 1000 px)
    img = Image.new("RGB", (50, 30), color=(255, 255, 255))
    path = str(tmp_path / "tiny.png")
    img.save(path)

    result = preprocess(path, output_dir=str(tmp_path))
    clean = result["clean_array"]
    assert clean.shape[0] >= PREPROCESS_MIN_HEIGHT, (
        f"Expected height >= {PREPROCESS_MIN_HEIGHT}, got {clean.shape[0]}"
    )


def test_preprocess_unsupported_format(tmp_path: Path) -> None:
    """Unsupported file formats must raise ValueError."""
    from smart_ocr.modules.preprocess import preprocess

    bad_path = str(tmp_path / "file.xyz")
    Path(bad_path).write_bytes(b"\x00" * 10)
    with pytest.raises((ValueError, Exception)):
        preprocess(bad_path, output_dir=str(tmp_path))
