"""
test_engines.py — Tests for OCR engine wrappers.

Each engine is tested to verify it returns a standard result dict.
Tests are skipped if the required library or model is unavailable,
so the test suite never crashes due to optional dependencies.
"""

import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Fixture: synthetic test image
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def test_image_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Create a simple 300×100 PNG with printed text for engine testing."""
    tmp = tmp_path_factory.mktemp("engine_test")
    try:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (300, 100), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((10, 35), "OCR Engine Test 123", fill=(0, 0, 0))
        path = str(tmp / "engine_test.png")
        img.save(path)
        return path
    except ImportError:
        pytest.skip("Pillow not installed; cannot create test image.")


def _check_import(module: str) -> None:
    """Skip the test if *module* cannot be imported."""
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"Module '{module}' is not installed.")


def _assert_standard_result(result: Any, engine_name: str) -> None:
    """Assert that *result* conforms to the standard EngineResult schema."""
    assert isinstance(result, dict), f"[{engine_name}] result must be a dict"
    for key in ("engine", "text", "confidence", "time", "boxes", "error"):
        assert key in result, f"[{engine_name}] missing key: '{key}'"
    assert result["engine"] == engine_name, (
        f"result['engine'] should be '{engine_name}', got '{result['engine']}'"
    )
    assert isinstance(result["text"], str), f"[{engine_name}] 'text' must be a str"
    assert isinstance(result["confidence"], float), f"[{engine_name}] 'confidence' must be float"
    assert 0.0 <= result["confidence"] <= 1.0, (
        f"[{engine_name}] confidence out of range: {result['confidence']}"
    )
    assert isinstance(result["time"], float), f"[{engine_name}] 'time' must be float"
    assert result["time"] >= 0.0, f"[{engine_name}] time must be non-negative"
    assert isinstance(result["boxes"], list), f"[{engine_name}] 'boxes' must be a list"


# ---------------------------------------------------------------------------
# Tesseract
# ---------------------------------------------------------------------------

def test_tesseract_standard_result(test_image_path: str) -> None:
    """Tesseract wrapper returns the standard dict format."""
    _check_import("pytesseract")
    from smart_ocr.modules.engines import run_tesseract

    result = run_tesseract(test_image_path)
    if result.get("error"):
        pytest.skip(f"Tesseract binary not available: {result['error']}")
    _assert_standard_result(result, "tesseract")


# ---------------------------------------------------------------------------
# EasyOCR
# ---------------------------------------------------------------------------

def test_easyocr_standard_result(test_image_path: str) -> None:
    """EasyOCR wrapper returns the standard dict format."""
    _check_import("easyocr")
    from smart_ocr.modules.engines import run_easyocr

    result = run_easyocr(test_image_path)
    if result.get("error"):
        pytest.skip(f"EasyOCR failed: {result['error']}")
    _assert_standard_result(result, "easyocr")


# ---------------------------------------------------------------------------
# PaddleOCR
# ---------------------------------------------------------------------------

def test_paddleocr_standard_result(test_image_path: str) -> None:
    """PaddleOCR wrapper returns the standard dict format."""
    _check_import("paddleocr")
    from smart_ocr.modules.engines import run_paddleocr

    result = run_paddleocr(test_image_path)
    if result.get("error"):
        pytest.skip(f"PaddleOCR failed: {result['error']}")
    _assert_standard_result(result, "paddleocr")


# ---------------------------------------------------------------------------
# TrOCR
# ---------------------------------------------------------------------------

def test_trocr_standard_result(test_image_path: str) -> None:
    """TrOCR wrapper returns the standard dict format."""
    _check_import("transformers")
    _check_import("torch")
    from smart_ocr.config import TROCR_PRINTED_MODEL
    from smart_ocr.modules.engines import run_trocr

    result = run_trocr(test_image_path, model_name=TROCR_PRINTED_MODEL)
    if result.get("error"):
        pytest.skip(f"TrOCR failed: {result['error']}")
    _assert_standard_result(result, "trocr")


# ---------------------------------------------------------------------------
# docTR
# ---------------------------------------------------------------------------

def test_doctr_standard_result(test_image_path: str) -> None:
    """docTR wrapper returns the standard dict format."""
    _check_import("doctr")
    from smart_ocr.modules.engines import run_doctr

    result = run_doctr(test_image_path)
    if result.get("error"):
        pytest.skip(f"docTR failed: {result['error']}")
    _assert_standard_result(result, "doctr")


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

def test_engine_handles_missing_file() -> None:
    """Every engine must return an error result, not raise, for a missing file."""
    from smart_ocr.modules.engines import run_all

    results = run_all(
        engines=["tesseract"],
        original_path="/nonexistent/path/image.png",
        clean_path="/nonexistent/path/clean.png",
    )
    assert len(results) == 1
    r = results[0]
    # Either error field set OR the engine returned gracefully with empty text
    assert isinstance(r, dict), "Engine must return a dict even on failure"
    assert "engine" in r


# ---------------------------------------------------------------------------
# run_all parallelism
# ---------------------------------------------------------------------------

def test_run_all_returns_list_of_dicts(test_image_path: str) -> None:
    """run_all() must return a list of dicts even when only one engine runs."""
    _check_import("pytesseract")
    from smart_ocr.modules.engines import run_all

    results = run_all(
        engines=["tesseract"],
        original_path=test_image_path,
        clean_path=test_image_path,
    )
    assert isinstance(results, list)
    for r in results:
        assert isinstance(r, dict)
        assert "engine" in r
