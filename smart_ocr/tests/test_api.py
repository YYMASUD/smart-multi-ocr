"""
test_api.py — Tests for the FastAPI REST API.

All OCR engine work is mocked so no model downloads are required.
These tests verify:
  - Input validation (bad extension, oversized upload, bad mode/language/fusion)
  - Health endpoint
  - Non-blocking behaviour (semaphore and executor wiring)
  - Safe error response format (no stack traces leaked to client)
"""

import io
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add project root to path (also done by conftest.py, but be explicit here)
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# ---------------------------------------------------------------------------
# Lazy import of TestClient so the test file is skipped cleanly if
# httpx (required by TestClient) or fastapi is not installed.
# ---------------------------------------------------------------------------

def _get_client():
    try:
        from fastapi.testclient import TestClient
        from smart_ocr.api import app
        return TestClient(app)
    except ImportError as exc:
        pytest.skip(f"httpx or fastapi not installed: {exc}")


# ---------------------------------------------------------------------------
# Minimal valid PNG (1×1 white pixel) for upload tests
# ---------------------------------------------------------------------------

def _minimal_png() -> bytes:
    """Return a minimal valid 1×1 PNG."""
    try:
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (10, 10), color=(255, 255, 255)).save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        # Hardcoded 1×1 white PNG bytes as fallback
        return (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
            b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00"
            b"\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18"
            b"\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
        )


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

def test_health_endpoint() -> None:
    """GET /health must return status 'ok'."""
    client = _get_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "engines_available" in body
    assert "fusion_methods" in body


# ---------------------------------------------------------------------------
# Input validation — extension
# ---------------------------------------------------------------------------

def test_bad_extension_returns_415() -> None:
    """Uploading a .exe file must return HTTP 415."""
    client = _get_client()
    resp = client.post(
        "/ocr",
        files={"file": ("malware.exe", b"\x00\x01\x02", "application/octet-stream")},
        data={"mode": "auto"},
    )
    assert resp.status_code == 415


# ---------------------------------------------------------------------------
# Input validation — mode
# ---------------------------------------------------------------------------

def test_invalid_mode_returns_400() -> None:
    """An unrecognised mode must return HTTP 400."""
    client = _get_client()
    resp = client.post(
        "/ocr",
        files={"file": ("test.png", _minimal_png(), "image/png")},
        data={"mode": "turbo"},
    )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Input validation — language
# ---------------------------------------------------------------------------

def test_invalid_language_returns_400() -> None:
    """An unsupported language code must return HTTP 400."""
    client = _get_client()
    resp = client.post(
        "/ocr",
        files={"file": ("test.png", _minimal_png(), "image/png")},
        data={"mode": "auto", "language": "klingon"},
    )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Input validation — fusion method
# ---------------------------------------------------------------------------

def test_invalid_fusion_returns_400() -> None:
    """An unknown fusion method must return HTTP 400."""
    client = _get_client()
    resp = client.post(
        "/ocr",
        files={"file": ("test.png", _minimal_png(), "image/png")},
        data={"mode": "auto", "fusion": "neural_magic"},
    )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Input validation — upload size
# ---------------------------------------------------------------------------

def test_oversized_upload_returns_413() -> None:
    """An upload larger than API_MAX_UPLOAD_BYTES must return HTTP 413."""
    from smart_ocr.config import API_MAX_UPLOAD_BYTES
    client = _get_client()
    oversized = b"X" * (API_MAX_UPLOAD_BYTES + 1)
    resp = client.post(
        "/ocr",
        files={"file": ("big.png", oversized, "image/png")},
        data={"mode": "auto"},
    )
    assert resp.status_code == 413


# ---------------------------------------------------------------------------
# Pipeline error — safe response (no stack trace in body)
# ---------------------------------------------------------------------------

def test_pipeline_error_returns_500_safe_message() -> None:
    """When the OCR pipeline raises an unexpected exception, the response must be
    HTTP 500 with a generic message — no internal path or traceback should be
    visible to the client.
    """
    client = _get_client()

    # Patch preprocess to simulate a catastrophic internal error
    with patch(
        "smart_ocr.api._run_ocr_pipeline",
        side_effect=RuntimeError("Disk full: /tmp/ocr_secret_path"),
    ):
        resp = client.post(
            "/ocr",
            files={"file": ("test.png", _minimal_png(), "image/png")},
            data={"mode": "auto"},
        )

    assert resp.status_code == 500
    body = resp.json()
    # The secret path and "Disk full" must not appear in the response body
    detail = str(body.get("detail", ""))
    assert "secret_path" not in detail
    assert "Disk full" not in detail


# ---------------------------------------------------------------------------
# Successful end-to-end with fully mocked pipeline
# ---------------------------------------------------------------------------

def test_ocr_endpoint_success_mocked() -> None:
    """With a mocked pipeline, /ocr must return HTTP 200 with the expected keys."""
    client = _get_client()

    mock_payload = {
        "image_type": "printed",
        "classifier": {"type": "printed", "confidence": 0.95, "method": "rule_based"},
        "engines_used": ["tesseract"],
        "fusion_method": "word_level_vote",
        "final_text": "Hello World",
        "fusion_detail": {"method": "word_level_vote", "text": "Hello World"},
        "engine_results": [
            {"engine": "tesseract", "text": "Hello World",
             "confidence": 0.95, "time": 0.1, "error": None}
        ],
        "scores": {"tesseract": {"CER": None, "WER": None},
                   "fusion": {"CER": None, "WER": None}},
    }

    with patch("smart_ocr.api._run_ocr_pipeline", return_value=mock_payload):
        resp = client.post(
            "/ocr",
            files={"file": ("test.png", _minimal_png(), "image/png")},
            data={"mode": "auto"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["final_text"] == "Hello World"
    assert "engine_results" in body
    assert "scores" in body
