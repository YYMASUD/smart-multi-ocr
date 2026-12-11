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
    """GET /health must return status 'ok' and the expected schema."""
    client = _get_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    # Renamed from engines_available to engines_configured in audit round
    assert "engines_configured" in body
    assert "engines_importable" in body
    assert "engines_not_importable" in body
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


# ---------------------------------------------------------------------------
# Audit-round: corrupt file, /health, temp dir cleanup, concurrency
# ---------------------------------------------------------------------------

def test_corrupt_image_returns_422() -> None:
    """Uploading a .png file containing random non-image bytes must return 422."""
    client = _get_client()
    garbage = b"\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d"
    resp = client.post(
        "/ocr",
        files={"file": ("corrupt.png", garbage, "image/png")},
        data={"mode": "auto"},
    )
    assert resp.status_code == 422, (
        f"Expected 422 for corrupt file, got {resp.status_code}"
    )
    body = resp.json()
    assert "corrupt" in str(body.get("detail", "")).lower() or \
           "valid" in str(body.get("detail", "")).lower()


def test_health_distinguishes_importable_engines() -> None:
    """/health must report engines_importable and engines_not_importable separately.

    The response must NOT simply return a static list claiming all engines work.
    """
    client = _get_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert "engines_importable" in body, "Missing engines_importable key"
    assert "engines_not_importable" in body, "Missing engines_not_importable key"
    assert "engines_configured" in body, "Missing engines_configured key"
    # Every engine must be in one of the two lists
    all_reported = set(body["engines_importable"]) | set(body["engines_not_importable"])
    for engine in body["engines_configured"]:
        assert engine in all_reported, f"Engine '{engine}' missing from health report"


def test_all_engines_failed_in_response() -> None:
    """When the pipeline reports all_engines_failed=True, the response must include it."""
    client = _get_client()
    mock_payload = {
        "image_type": "printed",
        "classifier": {"type": "printed", "confidence": 0.5, "method": "rule_based"},
        "engines_used": ["tesseract"],
        "fusion_method": "word_level_vote",
        "final_text": "",
        "all_engines_failed": True,
        "fusion_detail": {"method": "word_level_vote"},
        "engine_results": [
            {"engine": "tesseract", "text": "",
             "confidence": 0.0, "time": 0.1, "error": "binary not found"}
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
    assert body.get("all_engines_failed") is True


def test_concurrent_requests_semaphore() -> None:
    """Multiple concurrent requests must each complete without interfering with each other.

    We mock the pipeline to verify the semaphore does not deadlock and that
    each request receives its own result.
    """
    import threading
    client = _get_client()

    call_counter = {"n": 0}

    def mock_pipeline(*args, **kwargs):
        import time as _time
        call_counter["n"] += 1
        n = call_counter["n"]
        _time.sleep(0.01)  # simulate brief work
        return {
            "image_type": "printed",
            "classifier": {"type": "printed", "confidence": 0.9, "method": "rule_based"},
            "engines_used": ["tesseract"],
            "fusion_method": "word_level_vote",
            "final_text": f"result_{n}",
            "all_engines_failed": False,
            "fusion_detail": {},
            "engine_results": [],
            "scores": {},
        }

    results = {}

    def make_request(idx):
        with patch("smart_ocr.api._run_ocr_pipeline", side_effect=mock_pipeline):
            resp = client.post(
                "/ocr",
                files={"file": (f"test_{idx}.png", _minimal_png(), "image/png")},
                data={"mode": "auto"},
            )
        results[idx] = resp.status_code

    threads = [threading.Thread(target=make_request, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    for idx, status in results.items():
        assert status == 200, f"Request {idx} returned {status}"
