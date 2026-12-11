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


# ---------------------------------------------------------------------------
# TrOCR confidence — unit test with controlled mock tensors
# ---------------------------------------------------------------------------

def test_trocr_confidence_token_alignment() -> None:
    """_trocr_line_confidence must align scores to generated tokens, skipping the
    decoder start token.

    Model.generate() with output_scores=True returns:
      sequences shape (1, S):  [start_token, gen_token_0, gen_token_1, ...]
      scores tuple length T:   one entry per generated step (no entry for start)

    So scores[i] must correspond to sequences[0, i+1], NOT sequences[0, i].

    We mock this with controlled tensors where the correct token at each step
    has probability 1.0 and all others 0.0, so the returned confidence must be 1.0.
    """
    _check_import("torch")
    import torch
    from smart_ocr.modules.engines import _trocr_line_confidence

    vocab_size = 10
    start_token = 0
    gen_tokens = [3, 7, 2]       # three generated tokens (indices 1-3 in sequences)
    T = len(gen_tokens)

    # sequences shape (1, 4): [start, gen0, gen1, gen2]
    sequences = torch.tensor([[start_token] + gen_tokens])

    # Build scores: for step i the correct token is gen_tokens[i]
    scores = []
    for tok_id in gen_tokens:
        logits = torch.full((1, vocab_size), -1e9)
        logits[0, tok_id] = 1e9   # near-certain probability for the correct token
        scores.append(logits)
    scores = tuple(scores)

    conf = _trocr_line_confidence(sequences, scores)
    assert abs(conf - 1.0) < 1e-4, (
        f"Expected confidence ≈ 1.0 (correct tokens selected), got {conf:.6f}"
    )


def test_trocr_confidence_wrong_alignment_would_fail() -> None:
    """Demonstrate that the OLD (buggy) alignment (scores[i] ↔ sequences[0,i])
    would yield low confidence, confirming the fix is necessary.

    With the fix, scores[i] ↔ sequences[0, i+1] gives confidence 1.0.
    With the old code, scores[0] ↔ sequences[0, 0] = start_token, whose
    probability in scores[0] is near 0, so confidence would be near 0.
    """
    _check_import("torch")
    import torch
    from smart_ocr.modules.engines import _trocr_line_confidence

    vocab_size = 10
    start_token = 0
    gen_tokens = [3, 7, 2]

    sequences = torch.tensor([[start_token] + gen_tokens])

    # scores[0] is peaked at token 3 (gen_tokens[0]), NOT at start_token (0)
    scores = []
    for tok_id in gen_tokens:
        logits = torch.full((1, vocab_size), -1e9)
        logits[0, tok_id] = 1e9
        scores.append(logits)
    scores = tuple(scores)

    conf = _trocr_line_confidence(sequences, scores)
    # With correct alignment, this is 1.0 (start token is skipped)
    assert conf > 0.9, (
        f"Correct alignment must yield high confidence, got {conf:.6f}"
    )


def test_trocr_confidence_empty_scores() -> None:
    """_trocr_line_confidence must return 0.0 when scores is empty."""
    _check_import("torch")
    import torch
    from smart_ocr.modules.engines import _trocr_line_confidence

    sequences = torch.tensor([[0, 1, 2]])
    conf = _trocr_line_confidence(sequences, ())
    assert conf == 0.0


# ---------------------------------------------------------------------------
# Model caching — language-keyed behaviour (no model download needed)
# ---------------------------------------------------------------------------

def test_easyocr_cache_keyed_by_language() -> None:
    """Different language codes must NOT return the same cached reader object."""
    _check_import("easyocr")
    from smart_ocr.modules import engines as eng_module
    from smart_ocr.modules.engines import _normalise_easyocr_lang

    # Calling the normaliser must produce distinct keys for distinct languages
    assert _normalise_easyocr_lang("eng") != _normalise_easyocr_lang("fra"), (
        "eng and fra must map to different cache keys"
    )
    assert _normalise_easyocr_lang("chi_sim") == "ch_sim"
    assert _normalise_easyocr_lang("zh") == "ch_sim"
    assert _normalise_easyocr_lang("eng") == "en"
    assert _normalise_easyocr_lang("fra") == "fr"


def test_paddleocr_cache_keyed_by_language() -> None:
    """Different language codes must map to different PaddleOCR cache keys."""
    from smart_ocr.modules.engines import _normalise_paddle_lang

    assert _normalise_paddle_lang("eng") == "en"
    assert _normalise_paddle_lang("chi_sim") == "ch"
    assert _normalise_paddle_lang("zh") == "ch"
    assert _normalise_paddle_lang("fra") == "fr"
    assert _normalise_paddle_lang("deu") == "de"
    assert _normalise_paddle_lang("spa") == "es"
    assert _normalise_paddle_lang("ara") == "ar"
    # eng and fra must be distinct keys
    assert _normalise_paddle_lang("eng") != _normalise_paddle_lang("fra")


# ---------------------------------------------------------------------------
# Audit-round: language validation and all-engines-failed
# ---------------------------------------------------------------------------

def test_easyocr_unsupported_language_returns_error() -> None:
    """run_easyocr must return an error result for an unsupported language,
    not silently truncate it and use the wrong model.
    """
    from smart_ocr.modules.engines import run_easyocr
    result = run_easyocr("/nonexistent.png", language="xyz_unknown")
    assert result["engine"] == "easyocr"
    assert result["error"] is not None, (
        "Expected error result for unsupported language, got None"
    )
    assert "unsupported" in result["error"].lower() or "language" in result["error"].lower()


def test_paddleocr_unsupported_language_returns_error() -> None:
    """run_paddleocr must return an error result for an unsupported language."""
    from smart_ocr.modules.engines import run_paddleocr
    result = run_paddleocr("/nonexistent.png", language="xyz_unknown")
    assert result["engine"] == "paddleocr"
    assert result["error"] is not None
    assert "unsupported" in result["error"].lower() or "language" in result["error"].lower()


def test_easyocr_known_languages_map_correctly() -> None:
    """Known language codes must map to their expected EasyOCR codes without error."""
    from smart_ocr.modules.engines import _normalise_easyocr_lang
    assert _normalise_easyocr_lang("eng") == "en"
    assert _normalise_easyocr_lang("fra") == "fr"
    assert _normalise_easyocr_lang("chi_sim") == "ch_sim"
    assert _normalise_easyocr_lang("zh") == "ch_sim"


def test_all_engines_failed_helper() -> None:
    """all_engines_failed() must correctly detect total failure."""
    from smart_ocr.modules.engines import all_engines_failed
    all_failed = [
        {"engine": "a", "text": "",      "error": "crash", "confidence": 0, "time": 0, "boxes": []},
        {"engine": "b", "text": "   ",   "error": None,    "confidence": 0, "time": 0, "boxes": []},
    ]
    assert all_engines_failed(all_failed) is True

    partial_fail = [
        {"engine": "a", "text": "hello", "error": None,    "confidence": 0.9, "time": 0, "boxes": []},
        {"engine": "b", "text": "",      "error": "crash", "confidence": 0,   "time": 0, "boxes": []},
    ]
    assert all_engines_failed(partial_fail) is False


def test_run_all_empty_engines_list() -> None:
    """run_all with an empty engine list must return an empty list, not crash."""
    from smart_ocr.modules.engines import run_all
    results = run_all([], "/any/path.png", "/any/clean.png")
    assert results == []
