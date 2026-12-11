"""
api.py — FastAPI REST API for Smart Multi-Engine OCR System.

Run with:
    uvicorn smart_ocr.api:app --host 0.0.0.0 --port 8000

Endpoints
---------
POST /ocr    — Accept an uploaded image; return all engine outputs + fused text.
GET  /health — Health check.

Reliability notes
-----------------
* All CPU-bound work (preprocess, OCR engines) is offloaded to a thread-pool
  via ``asyncio.get_event_loop().run_in_executor()`` so the uvicorn event loop
  is never blocked.
* A semaphore limits the number of OCR requests that run concurrently
  (``API_MAX_CONCURRENT_REQUESTS``, default 4, overridable via env var).
* Uploaded files are size-checked before saving (``API_MAX_UPLOAD_BYTES``).
* File extensions are validated against an allowlist.
* Image dimensions are checked after loading (``API_MAX_IMAGE_DIM``).
* Client-facing error messages are safe (no internal paths or stack traces);
  full details are logged server-side.
"""

import asyncio
import logging
import os
import tempfile
from functools import partial
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from smart_ocr.config import (
    ALL_ENGINES,
    API_ALLOWED_EXTENSIONS,
    API_MAX_CONCURRENT_REQUESTS,
    API_MAX_IMAGE_DIM,
    API_MAX_UPLOAD_BYTES,
    DEFAULT_LANGUAGE,
    SUPPORTED_LANGUAGES,
)
from smart_ocr.modules.classifier import classify_image
from smart_ocr.modules.engines import run_all
from smart_ocr.modules.evaluate import evaluate_all
from smart_ocr.modules.fusion import _FUSION_METHODS, fuse
from smart_ocr.modules.preprocess import preprocess
from smart_ocr.modules.router import select_engines
from smart_ocr.modules.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App and concurrency semaphore
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Lifespan (replaces deprecated on_event("startup"))
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _lifespan(application: "FastAPI"):  # noqa: F821
    """Initialise the concurrency semaphore on startup."""
    global _semaphore  # noqa: PLW0603
    _semaphore = asyncio.Semaphore(API_MAX_CONCURRENT_REQUESTS)
    logger.info(
        "OCR API started — max_concurrent=%d, max_upload=%d bytes, max_dim=%d px",
        API_MAX_CONCURRENT_REQUESTS,
        API_MAX_UPLOAD_BYTES,
        API_MAX_IMAGE_DIM,
    )
    yield
    # shutdown: nothing to tear down


app = FastAPI(
    title="Smart Multi-Engine OCR API",
    description=(
        "Comparative analysis and ensemble of five deep learning OCR engines "
        "for robust text extraction."
    ),
    version="1.1.0",
    lifespan=_lifespan,
)

# Fallback: initialise semaphore eagerly so it is available even when the
# lifespan is not triggered (e.g. FastAPI TestClient without lifespan).
_semaphore: asyncio.Semaphore = asyncio.Semaphore(API_MAX_CONCURRENT_REQUESTS)


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------

def _validate_extension(filename: str) -> None:
    """Raise HTTPException 415 if the file extension is not in the allowlist."""
    suffix = Path(filename).suffix.lower()
    if suffix not in API_ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported file type '{suffix}'. "
                f"Allowed: {sorted(API_ALLOWED_EXTENSIONS)}"
            ),
        )


def _validate_image_dimensions(image_path: str) -> None:
    """Raise HTTPException 422 if either image dimension exceeds API_MAX_IMAGE_DIM."""
    try:
        from PIL import Image as PILImage

        with PILImage.open(image_path) as img:
            w, h = img.size
        if w > API_MAX_IMAGE_DIM or h > API_MAX_IMAGE_DIM:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Image dimensions {w}×{h} exceed the maximum allowed "
                    f"{API_MAX_IMAGE_DIM}×{API_MAX_IMAGE_DIM} pixels."
                ),
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Could not read image dimensions from '%s': %s", image_path, exc)


# ---------------------------------------------------------------------------
# Blocking OCR pipeline (runs in executor)
# ---------------------------------------------------------------------------

def _run_ocr_pipeline(
    tmp_path: str,
    mode: str,
    manual_engines_str: Optional[str],
    fusion: str,
    language: str,
    ground_truth: Optional[str],
) -> dict:
    """Execute the full synchronous OCR pipeline and return a JSON-serialisable dict.

    This function is intentionally synchronous; it is called via
    ``run_in_executor`` so it never blocks the event loop.

    Raises:
        ValueError: On invalid parameters (fusion method, engine mode, etc.).
        RuntimeError: On unrecoverable preprocessing errors.
    """
    # Preprocess
    prep = preprocess(tmp_path)
    original_path = prep["original"]
    clean_path = prep["clean"]

    # Dimension check (PIL is available here)
    _validate_image_dimensions(original_path)

    # Classify
    cls_result = classify_image(original_path)
    image_type = cls_result["type"]

    # Route
    manual_list = (
        [e.strip() for e in manual_engines_str.split(",")]
        if manual_engines_str
        else None
    )
    routing = select_engines(
        image_type=image_type,
        mode=mode,
        manual_engines=manual_list,
    )
    engines_to_run = routing["engines"]
    trocr_model = routing["trocr_model"]

    # Run engines
    engine_results = run_all(
        engines=engines_to_run,
        original_path=original_path,
        clean_path=clean_path,
        language=language,
        trocr_model=trocr_model,
    )

    # Fuse (raises ValueError on unknown method — propagated to caller)
    fusion_result = fuse(engine_results, method=fusion)

    # Evaluate
    gt = ground_truth.strip() if ground_truth else None
    scores = evaluate_all(engine_results, fusion_result["text"], gt)

    return {
        "image_type": image_type,
        "classifier": cls_result,
        "engines_used": engines_to_run,
        "fusion_method": fusion,
        "final_text": fusion_result["text"],
        "fusion_detail": {
            k: v for k, v in fusion_result.items() if k != "word_scores"
        },
        "engine_results": [
            {k: v for k, v in r.items() if k != "boxes"} for r in engine_results
        ],
        "scores": scores,
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", summary="Health check")
async def health() -> dict:
    """Return service status."""
    return {
        "status": "ok",
        "engines_available": ALL_ENGINES,
        "fusion_methods": list(_FUSION_METHODS.keys()),
    }


@app.post("/ocr", summary="Run OCR on an uploaded image")
async def ocr_endpoint(
    request: Request,
    file: UploadFile = File(..., description="Image file (JPG, PNG, BMP, TIFF, PDF, WebP)"),
    mode: str = Form("auto", description="Engine mode: auto | all | manual"),
    engines: Optional[str] = Form(
        None,
        description="Comma-separated engine names for manual mode (e.g. 'tesseract,easyocr')",
    ),
    fusion: str = Form("word_level_vote", description="Fusion method"),
    language: str = Form(DEFAULT_LANGUAGE, description="Tesseract language code"),
    ground_truth: Optional[str] = Form(None, description="Ground truth text for scoring"),
) -> JSONResponse:
    """Accept an image upload and return JSON with all engine outputs and the fused result.

    The endpoint is non-blocking: all CPU-bound work runs in a thread-pool executor.
    A concurrency semaphore prevents resource exhaustion under high load.
    """
    # --- Input validation ---------------------------------------------------
    filename = file.filename or "upload.bin"
    _validate_extension(filename)

    if mode not in ("auto", "all", "manual"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode '{mode}'. Must be one of: auto, all, manual.",
        )

    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported language '{language}'. "
                f"Supported: {SUPPORTED_LANGUAGES}"
            ),
        )

    if fusion not in _FUSION_METHODS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown fusion method '{fusion}'. "
                f"Choose from: {list(_FUSION_METHODS.keys())}"
            ),
        )

    # --- Read and size-check upload -----------------------------------------
    content = await file.read(API_MAX_UPLOAD_BYTES + 1)
    if len(content) > API_MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Upload exceeds the maximum allowed size of "
                f"{API_MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
            ),
        )

    suffix = Path(filename).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    # --- Run OCR (non-blocking) ---------------------------------------------
    loop = asyncio.get_event_loop()

    try:
        async with _semaphore:
            pipeline = partial(
                _run_ocr_pipeline,
                tmp_path,
                mode,
                engines,
                fusion,
                language,
                ground_truth,
            )
            payload = await loop.run_in_executor(None, pipeline)
    except HTTPException:
        raise
    except ValueError as exc:
        # Validation errors from the pipeline (e.g. unknown fusion method)
        logger.warning("OCR pipeline validation error: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("OCR pipeline error for '%s': %s", filename, exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="OCR processing failed. See server logs for details.",
        ) from exc
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    return JSONResponse(content=payload)
