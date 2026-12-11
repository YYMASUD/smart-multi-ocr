"""
engines.py — Module 4: OCR engine wrappers.

Each wrapper:
  - Lazy-loads its model once and caches it.
  - Returns a standard result dict:
    {
        "engine":     str,
        "text":       str,
        "confidence": float (0–1),
        "time":       float (seconds),
        "boxes":      list of [x1, y1, x2, y2],
        "error":      str | None,
    }
  - Is wrapped in try/except so a single failure never crashes the app.

``run_all(engines, original_path, clean_path)`` runs engines in parallel
using ThreadPoolExecutor.
"""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import numpy as np

from smart_ocr.config import (
    MAX_WORKERS,
    TESSERACT_CMD,
    TESSERACT_CONF_THRESHOLD,
    TROCR_PRINTED_MODEL,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Standard result type
# ---------------------------------------------------------------------------
EngineResult = Dict[str, Any]

_EMPTY_RESULT_TEMPLATE: EngineResult = {
    "engine": "",
    "text": "",
    "confidence": 0.0,
    "time": 0.0,
    "boxes": [],
    "error": None,
}


def _make_result(engine: str, **kwargs) -> EngineResult:
    """Build a standard result dict, filling missing fields with defaults."""
    result = dict(_EMPTY_RESULT_TEMPLATE)
    result["engine"] = engine
    result.update(kwargs)
    return result


def _error_result(engine: str, exc: Exception, elapsed: float = 0.0) -> EngineResult:
    """Return an error result without raising."""
    logger.error("[%s] Error: %s", engine, exc, exc_info=True)
    return _make_result(engine, error=str(exc), time=elapsed)


# ---------------------------------------------------------------------------
# GPU detection
# ---------------------------------------------------------------------------

def _use_gpu() -> bool:
    """Return True if a CUDA-capable GPU is available."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


_GPU_AVAILABLE: bool = _use_gpu()
logger.info("GPU available: %s", _GPU_AVAILABLE)


# ---------------------------------------------------------------------------
# Engine caches (module-level singletons)
# ---------------------------------------------------------------------------

# Tesseract: only binary-path config; no per-language cache needed.
_tesseract_configured: bool = False
_tesseract_lock = threading.Lock()

# EasyOCR: keyed by the normalised language code (e.g. "en", "ch_sim").
# Multiple concurrent cold-starts are prevented by _easyocr_lock.
_easyocr_cache: Dict[str, Any] = {}
_easyocr_lock = threading.Lock()

# PaddleOCR full: keyed by normalised paddle language code (e.g. "en", "ch").
_paddleocr_cache: Dict[str, Any] = {}
_paddleocr_lock = threading.Lock()

# PaddleOCR detection-only: single instance (language-agnostic).
_paddleocr_det_instance: Optional[Any] = None
_paddleocr_det_lock = threading.Lock()

# TrOCR: keyed by model name.
_trocr_cache: Dict[str, Any] = {}
_trocr_lock = threading.Lock()

# docTR: single instance.
_doctr_model: Optional[Any] = None
_doctr_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Module 4a: Tesseract
# ---------------------------------------------------------------------------

def _ensure_tesseract() -> None:
    """Configure pytesseract binary path once (thread-safe)."""
    global _tesseract_configured  # noqa: PLW0603
    if _tesseract_configured:
        return
    with _tesseract_lock:
        if _tesseract_configured:  # re-check after acquiring lock
            return
        try:
            import pytesseract
            if TESSERACT_CMD and TESSERACT_CMD != "tesseract":
                pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
            _tesseract_configured = True
        except ImportError as exc:
            raise ImportError("pytesseract is not installed.") from exc


def run_tesseract(image_path: str, language: str = "eng") -> EngineResult:
    """Run Tesseract OCR on the CLEAN (binarised) image.

    Args:
        image_path: Path to the clean preprocessed image.
        language:   Tesseract language code (default "eng").

    Returns:
        Standard EngineResult dict.
    """
    t0 = time.perf_counter()
    try:
        import pytesseract
        from PIL import Image as PILImage

        _ensure_tesseract()
        pil_img = PILImage.open(image_path)
        data = pytesseract.image_to_data(
            pil_img, lang=language, output_type=pytesseract.Output.DICT
        )

        words, confs, boxes = [], [], []
        for i, word in enumerate(data["text"]):
            word = word.strip()
            if not word:
                continue
            raw_conf = float(data["conf"][i])
            if raw_conf < 0:
                continue
            conf_norm = raw_conf / 100.0
            if conf_norm <= TESSERACT_CONF_THRESHOLD:
                continue
            words.append(word)
            confs.append(conf_norm)
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            boxes.append([x, y, x + w, y + h])

        text = " ".join(words)
        avg_conf = float(np.mean(confs)) if confs else 0.0
        elapsed = time.perf_counter() - t0
        return _make_result("tesseract", text=text, confidence=round(avg_conf, 4),
                             time=round(elapsed, 4), boxes=boxes)
    except Exception as exc:
        return _error_result("tesseract", exc, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Module 4b: EasyOCR
# ---------------------------------------------------------------------------

# Explicit mapping of supported Tesseract→EasyOCR language codes.
# Unknown codes are NOT silently truncated; they raise ValueError instead.
_EASYOCR_LANG_MAP: Dict[str, str] = {
    "eng": "en",
    "fra": "fr",
    "deu": "de",
    "spa": "es",
    "chi_sim": "ch_sim",
    "zh": "ch_sim",
    "ara": "ar",
    # Add more mappings here as needed
}


def _normalise_easyocr_lang(language: str) -> str:
    """Map a Tesseract-style language code to an EasyOCR language code.

    Args:
        language: Tesseract-style code (e.g. "eng", "fra", "chi_sim").

    Returns:
        EasyOCR language code string.

    Raises:
        ValueError: If the language is not in the known mapping.
                    Callers can catch this and return an error EngineResult.
    """
    if language in _EASYOCR_LANG_MAP:
        return _EASYOCR_LANG_MAP[language]
    raise ValueError(
        f"EasyOCR: unsupported language '{language}'. "
        f"Supported: {sorted(_EASYOCR_LANG_MAP)}"
    )


def _get_easyocr(language: str = "en") -> Any:
    """Lazy-load and cache the EasyOCR reader, keyed by normalised language code.

    Thread-safe: uses a per-module lock so that two concurrent cold-start
    requests for the same language do not create duplicate Reader instances.
    """
    lang_code = _normalise_easyocr_lang(language)
    if lang_code in _easyocr_cache:
        return _easyocr_cache[lang_code]
    with _easyocr_lock:
        # Re-check inside lock in case another thread populated it
        if lang_code not in _easyocr_cache:
            import easyocr
            reader = easyocr.Reader([lang_code], gpu=_GPU_AVAILABLE, verbose=False)
            _easyocr_cache[lang_code] = reader
            logger.info("EasyOCR reader loaded (lang=%s, gpu=%s).", lang_code, _GPU_AVAILABLE)
    return _easyocr_cache[lang_code]


def run_easyocr(image_path: str, language: str = "eng") -> EngineResult:
    """Run EasyOCR on the ORIGINAL image.

    Args:
        image_path: Path to the original image.
        language:   Language code (Tesseract-style; mapped internally).

    Returns:
        Standard EngineResult dict.  Returns error result for unsupported
        language codes rather than silently using the wrong model.
    """
    t0 = time.perf_counter()
    try:
        try:
            reader = _get_easyocr(language)
        except ValueError as lang_exc:
            logger.warning("EasyOCR language error: %s", lang_exc)
            return _error_result("easyocr", lang_exc, time.perf_counter() - t0)
        results = reader.readtext(image_path, detail=1)

        words, confs, boxes = [], [], []
        for item in results:
            bbox, text, conf = item
            if not text.strip():
                continue
            words.append(text.strip())
            confs.append(float(conf))
            pts = np.array(bbox, dtype=int)
            x1, y1 = pts[:, 0].min(), pts[:, 1].min()
            x2, y2 = pts[:, 0].max(), pts[:, 1].max()
            boxes.append([int(x1), int(y1), int(x2), int(y2)])

        text = " ".join(words)
        avg_conf = float(np.mean(confs)) if confs else 0.0
        elapsed = time.perf_counter() - t0
        return _make_result("easyocr", text=text, confidence=round(avg_conf, 4),
                             time=round(elapsed, 4), boxes=boxes)
    except Exception as exc:
        return _error_result("easyocr", exc, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Module 4c: PaddleOCR
# ---------------------------------------------------------------------------

# Explicit supported PaddleOCR language mapping.
_PADDLE_LANG_MAP: Dict[str, str] = {
    "eng": "en",
    "chi_sim": "ch",
    "zh": "ch",
    "fra": "fr",
    "deu": "de",
    "spa": "es",
    "ara": "ar",
    # Add more mappings here as needed
}


def _normalise_paddle_lang(language: str) -> str:
    """Map a Tesseract-style language code to a PaddleOCR language code.

    Args:
        language: Tesseract-style code.

    Returns:
        PaddleOCR language code string.

    Raises:
        ValueError: If the language is not in the known mapping.
    """
    if language in _PADDLE_LANG_MAP:
        return _PADDLE_LANG_MAP[language]
    raise ValueError(
        f"PaddleOCR: unsupported language '{language}'. "
        f"Supported: {sorted(_PADDLE_LANG_MAP)}"
    )


def _get_paddleocr(language: str = "en", det_only: bool = False) -> Any:
    """Lazy-load and cache PaddleOCR, keyed by language (full) or as a singleton (det-only).

    Thread-safe via per-mode locks.
    """
    global _paddleocr_det_instance  # noqa: PLW0603

    if det_only:
        if _paddleocr_det_instance is not None:
            return _paddleocr_det_instance
        with _paddleocr_det_lock:
            if _paddleocr_det_instance is None:
                from paddleocr import PaddleOCR
                _paddleocr_det_instance = PaddleOCR(
                    use_angle_cls=False, lang="en", use_gpu=_GPU_AVAILABLE,
                    show_log=False, rec=False
                )
                logger.info("PaddleOCR (det-only) loaded.")
        return _paddleocr_det_instance

    paddle_lang = _normalise_paddle_lang(language)
    if paddle_lang in _paddleocr_cache:
        return _paddleocr_cache[paddle_lang]
    with _paddleocr_lock:
        if paddle_lang not in _paddleocr_cache:
            from paddleocr import PaddleOCR
            instance = PaddleOCR(
                use_angle_cls=True, lang=paddle_lang, use_gpu=_GPU_AVAILABLE,
                show_log=False
            )
            _paddleocr_cache[paddle_lang] = instance
            logger.info("PaddleOCR loaded (lang=%s, gpu=%s).", paddle_lang, _GPU_AVAILABLE)
    return _paddleocr_cache[paddle_lang]


def run_paddleocr(image_path: str, language: str = "eng") -> EngineResult:
    """Run PaddleOCR on the ORIGINAL image.

    Args:
        image_path: Path to the original image.
        language:   Language code.

    Returns:
        Standard EngineResult dict.  Returns error result for unsupported
        language codes rather than silently using the wrong model.
    """
    t0 = time.perf_counter()
    try:
        try:
            ocr = _get_paddleocr(language)
        except ValueError as lang_exc:
            logger.warning("PaddleOCR language error: %s", lang_exc)
            return _error_result("paddleocr", lang_exc, time.perf_counter() - t0)
        raw = ocr.ocr(image_path, cls=True)

        words, confs, boxes = [], [], []
        # raw may be [None] when no text is found
        if raw and raw[0] is not None:
            for line in raw[0]:
                if line is None:
                    continue
                bbox, (text, conf) = line
                if not text.strip():
                    continue
                words.append(text.strip())
                confs.append(float(conf))
                pts = np.array(bbox, dtype=int)
                x1, y1 = pts[:, 0].min(), pts[:, 1].min()
                x2, y2 = pts[:, 0].max(), pts[:, 1].max()
                boxes.append([int(x1), int(y1), int(x2), int(y2)])

        text = " ".join(words)
        avg_conf = float(np.mean(confs)) if confs else 0.0
        elapsed = time.perf_counter() - t0
        return _make_result("paddleocr", text=text, confidence=round(avg_conf, 4),
                             time=round(elapsed, 4), boxes=boxes)
    except Exception as exc:
        return _error_result("paddleocr", exc, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Module 4d: TrOCR
# ---------------------------------------------------------------------------

def _get_trocr(model_name: str):
    """Lazy-load and cache the TrOCR processor + model, keyed by model_name.

    Thread-safe via _trocr_lock.
    """
    if model_name in _trocr_cache:
        return _trocr_cache[model_name]
    with _trocr_lock:
        if model_name not in _trocr_cache:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            logger.info("Loading TrOCR model: %s …", model_name)
            processor = TrOCRProcessor.from_pretrained(model_name)
            model = VisionEncoderDecoderModel.from_pretrained(model_name)
            device = "cuda" if _GPU_AVAILABLE else "cpu"
            model = model.to(device)
            _trocr_cache[model_name] = (processor, model)
            logger.info("TrOCR model '%s' loaded on %s.", model_name, device)
    return _trocr_cache[model_name]


def _trocr_line_confidence(sequences, scores) -> float:
    """Compute mean token probability from generate() scores.

    ``model.generate(output_scores=True)`` returns:
      - ``sequences``:  shape ``(1, S)`` where ``S = 1 + T``.
                        ``sequences[0, 0]`` is the decoder *start* token;
                        ``sequences[0, 1:]`` are the T generated tokens.
      - ``scores``:     tuple of T tensors, each ``(1, vocab_size)``,
                        one per generated step (the start token has no
                        corresponding score entry).

    Therefore ``scores[i]`` corresponds to ``sequences[0, i + 1]``.

    Args:
        sequences: Generated token IDs, shape ``(1, S)`` or ``(S,)`` (after [0]).
        scores:    Tuple of per-step logit tensors from generate().

    Returns:
        Mean softmax probability over the generated (non-start) tokens, 0–1.
        Returns 0.0 if ``scores`` is empty.
    """
    import torch

    if not scores:
        return 0.0

    # Accept either (1, S) or (S,) shapes
    if sequences.dim() == 2:
        generated_ids = sequences[0, 1:]  # skip decoder start token
    else:
        generated_ids = sequences[1:]     # already 1-D, skip start token

    token_probs = []
    for step_idx, step_scores in enumerate(scores):
        if step_idx >= generated_ids.shape[0]:
            break
        probs = torch.softmax(step_scores, dim=-1)
        token_id = generated_ids[step_idx].item()
        token_probs.append(float(probs[0, token_id].item()))

    return float(np.mean(token_probs)) if token_probs else 0.0


def _run_trocr_on_crop(crop_pil, processor, model, device: str) -> tuple[str, float]:
    """Run TrOCR on a single-line PIL crop.

    Returns:
        (text, confidence)
    """
    import torch

    pixel_values = processor(images=crop_pil, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        output = model.generate(
            pixel_values,
            output_scores=True,
            return_dict_in_generate=True,
            max_new_tokens=128,
        )
    sequences = output.sequences  # shape (1, S); keep 2-D for alignment
    scores = output.scores        # tuple of T tensors, one per generated token
    text = processor.tokenizer.decode(sequences[0], skip_special_tokens=True)
    conf = _trocr_line_confidence(sequences, scores)
    return text.strip(), conf


def run_trocr(
    image_path: str,
    model_name: str = TROCR_PRINTED_MODEL,
    language: str = "eng",
) -> EngineResult:
    """Run TrOCR on the ORIGINAL image.

    Pipeline:
    1. Use PaddleOCR detection-only to find line bounding boxes.
    2. Sort boxes top-to-bottom, left-to-right.
    3. Crop each line and run TrOCR individually.
    4. Join lines; average confidences.
    5. Fall back to full-image inference if no boxes are detected.

    Args:
        image_path:  Path to the original image.
        model_name:  HuggingFace model ID.
        language:    Unused (TrOCR is English-only by default); kept for API consistency.

    Returns:
        Standard EngineResult dict.
    """
    t0 = time.perf_counter()
    try:
        import torch
        from PIL import Image as PILImage

        processor, model = _get_trocr(model_name)
        device = next(model.parameters()).device.type

        pil_img = PILImage.open(image_path).convert("RGB")
        img_w, img_h = pil_img.size

        # --- Step 1: Detect lines with PaddleOCR ----------------------------
        boxes_raw: List[List[int]] = []
        try:
            det_ocr = _get_paddleocr(det_only=True)
            det_result = det_ocr.ocr(image_path, cls=False)
            if det_result and det_result[0]:
                for line in det_result[0]:
                    if line is None:
                        continue
                    pts = np.array(line, dtype=int)
                    x1, y1 = pts[:, 0].min(), pts[:, 1].min()
                    x2, y2 = pts[:, 0].max(), pts[:, 1].max()
                    # Add a small vertical margin
                    y1 = max(0, y1 - 4)
                    y2 = min(img_h, y2 + 4)
                    boxes_raw.append([int(x1), int(y1), int(x2), int(y2)])
        except Exception as det_exc:
            logger.warning("TrOCR: PaddleOCR detection failed (%s); using full image.", det_exc)

        # --- Step 2: Sort top-to-bottom, left-to-right ----------------------
        boxes_raw.sort(key=lambda b: (b[1], b[0]))

        # --- Steps 3–5: Crop + infer ----------------------------------------
        line_texts, line_confs = [], []

        if boxes_raw:
            for box in boxes_raw:
                x1, y1, x2, y2 = box
                crop = pil_img.crop((x1, y1, x2, y2))
                if crop.width < 4 or crop.height < 4:
                    continue
                txt, conf = _run_trocr_on_crop(crop, processor, model, device)
                if txt:
                    line_texts.append(txt)
                    line_confs.append(conf)
        else:
            # Fallback: whole image
            txt, conf = _run_trocr_on_crop(pil_img, processor, model, device)
            line_texts.append(txt)
            line_confs.append(conf)

        text = "\n".join(line_texts)
        avg_conf = float(np.mean(line_confs)) if line_confs else 0.0
        elapsed = time.perf_counter() - t0
        return _make_result("trocr", text=text, confidence=round(avg_conf, 4),
                             time=round(elapsed, 4), boxes=boxes_raw)
    except Exception as exc:
        return _error_result("trocr", exc, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Module 4e: docTR
# ---------------------------------------------------------------------------

def _get_doctr():
    """Lazy-load and cache the docTR predictor (thread-safe)."""
    global _doctr_model  # noqa: PLW0603
    if _doctr_model is not None:
        return _doctr_model
    with _doctr_lock:
        if _doctr_model is None:
            from doctr.models import ocr_predictor
            _doctr_model = ocr_predictor(pretrained=True)
            if _GPU_AVAILABLE:
                _doctr_model = _doctr_model.cuda()
            logger.info("docTR predictor loaded (gpu=%s).", _GPU_AVAILABLE)
    return _doctr_model


def run_doctr(image_path: str, language: str = "eng") -> EngineResult:
    """Run docTR on the ORIGINAL image.

    Args:
        image_path: Path to the original image.
        language:   Unused (docTR handles multi-script internally).

    Returns:
        Standard EngineResult dict.
    """
    t0 = time.perf_counter()
    try:
        from doctr.io import DocumentFile

        predictor = _get_doctr()
        doc = DocumentFile.from_images([image_path])
        result = predictor(doc)

        words_list, confs, boxes = [], [], []
        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
                        value = word.value.strip()
                        if not value:
                            continue
                        words_list.append(value)
                        confs.append(float(word.confidence))
                        # word.geometry is ((x_min, y_min), (x_max, y_max)) in relative coords
                        g = word.geometry
                        h, w = page.dimensions
                        x1 = int(g[0][0] * w)
                        y1 = int(g[0][1] * h)
                        x2 = int(g[1][0] * w)
                        y2 = int(g[1][1] * h)
                        boxes.append([x1, y1, x2, y2])

        text = " ".join(words_list)
        avg_conf = float(np.mean(confs)) if confs else 0.0
        elapsed = time.perf_counter() - t0
        return _make_result("doctr", text=text, confidence=round(avg_conf, 4),
                             time=round(elapsed, 4), boxes=boxes)
    except Exception as exc:
        return _error_result("doctr", exc, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

_ENGINE_RUNNERS = {
    "tesseract": run_tesseract,
    "easyocr":   run_easyocr,
    "paddleocr": run_paddleocr,
    "trocr":     run_trocr,
    "doctr":     run_doctr,
}


def run_engine(
    engine_name: str,
    image_path: str,
    language: str = "eng",
    trocr_model: str = TROCR_PRINTED_MODEL,
) -> EngineResult:
    """Run a single named engine.

    Args:
        engine_name: One of the keys in _ENGINE_RUNNERS.
        image_path:  Path to pass to the engine (clean for tesseract, original for rest).
        language:    Language code.
        trocr_model: TrOCR model variant (used only when engine_name == "trocr").

    Returns:
        Standard EngineResult dict.
    """
    runner = _ENGINE_RUNNERS.get(engine_name.lower())
    if runner is None:
        return _make_result(engine_name, error=f"Unknown engine '{engine_name}'")
    if engine_name.lower() == "trocr":
        return runner(image_path, model_name=trocr_model, language=language)
    return runner(image_path, language=language)


def all_engines_failed(results: List[EngineResult]) -> bool:
    """Return True if every result in *results* has an error or empty text."""
    return all(bool(r.get("error")) or not r.get("text", "").strip() for r in results)


def run_all(
    engines: List[str],
    original_path: str,
    clean_path: str,
    language: str = "eng",
    trocr_model: str = TROCR_PRINTED_MODEL,
) -> List[EngineResult]:
    """Run multiple engines in parallel using ThreadPoolExecutor.

    Tesseract receives the CLEAN image; all other engines receive the ORIGINAL.
    One engine failing never prevents other engines from running.

    Args:
        engines:       List of engine names to run.
        original_path: Path to the original (colour) image.
        clean_path:    Path to the preprocessed/binarised image.
        language:      Language code.
        trocr_model:   TrOCR model variant.

    Returns:
        List of EngineResult dicts, in the order engines were submitted.
        Always returns one entry per engine; failed engines carry ``error`` != None.
        Call ``all_engines_failed(results)`` to detect total failure.
    """
    if not engines:
        logger.warning("run_all called with empty engine list.")
        return []

    logger.info("Running engines in parallel: %s", engines)
    futures_map = {}

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(engines))) as executor:
        for name in engines:
            img_path = clean_path if name.lower() == "tesseract" else original_path
            future = executor.submit(
                run_engine, name, img_path, language, trocr_model
            )
            futures_map[future] = name

    # Collect in submission order for reproducibility
    results_by_name = {}
    for future in as_completed(futures_map):
        name = futures_map[future]
        try:
            results_by_name[name] = future.result()
        except Exception as exc:
            results_by_name[name] = _error_result(name, exc)

    ordered = [results_by_name[n] for n in engines if n in results_by_name]

    if all_engines_failed(ordered):
        logger.warning("All engines failed for this request: %s", engines)

    return ordered
