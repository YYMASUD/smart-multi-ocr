"""
api.py — FastAPI REST API for Smart Multi-Engine OCR System.

Run with:
    uvicorn smart_ocr.api:app --host 0.0.0.0 --port 8000

Endpoints
---------
POST /ocr    — Accept an uploaded image; return all engine outputs + fused text.
GET  /health — Health check.
"""

import logging
import os
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from smart_ocr.config import ALL_ENGINES, DEFAULT_LANGUAGE
from smart_ocr.modules.classifier import classify_image
from smart_ocr.modules.engines import run_all
from smart_ocr.modules.evaluate import evaluate_all
from smart_ocr.modules.fusion import fuse
from smart_ocr.modules.preprocess import preprocess
from smart_ocr.modules.router import select_engines
from smart_ocr.modules.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Smart Multi-Engine OCR API",
    description=(
        "Comparative analysis and ensemble of five deep learning OCR engines "
        "for robust text extraction."
    ),
    version="1.0.0",
)


@app.get("/health", summary="Health check")
async def health() -> dict:
    """Return service status."""
    return {"status": "ok", "engines_available": ALL_ENGINES}


@app.post("/ocr", summary="Run OCR on an uploaded image")
async def ocr_endpoint(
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

    Args:
        file:         Uploaded image or PDF.
        mode:         Engine routing mode (auto / all / manual).
        engines:      Comma-separated engine names (manual mode only).
        fusion:       Fusion algorithm to apply.
        language:     OCR language code.
        ground_truth: Optional reference text for CER/WER scoring.

    Returns:
        JSONResponse with full OCR results.
    """
    # Save upload to a temporary file
    suffix = Path(file.filename).suffix if file.filename else ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Preprocess
        try:
            prep = preprocess(tmp_path)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Preprocessing error: {exc}") from exc

        original_path = prep["original"]
        clean_path = prep["clean"]

        # Classify
        cls_result = classify_image(original_path)
        image_type = cls_result["type"]

        # Route
        manual_list = [e.strip() for e in engines.split(",")] if engines else None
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

        # Fuse
        try:
            fusion_result = fuse(engine_results, method=fusion)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Evaluate
        gt = ground_truth.strip() if ground_truth else None
        scores = evaluate_all(engine_results, fusion_result["text"], gt)

        payload = {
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
        return JSONResponse(content=payload)

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
