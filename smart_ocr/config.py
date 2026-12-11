"""
config.py — Central configuration for Smart Multi-Engine OCR System.

All tuneable values, model names, routing rules, and paths live here.
Import this module throughout the project; never hard-code these values elsewhere.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "samples"

OUTPUTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Tesseract
# ---------------------------------------------------------------------------
# Override with environment variable TESSERACT_CMD or set here directly.
TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", "tesseract")

# ---------------------------------------------------------------------------
# Supported languages (Tesseract language codes)
# ---------------------------------------------------------------------------
SUPPORTED_LANGUAGES: list[str] = ["eng", "fra", "deu", "spa", "chi_sim", "ara"]
DEFAULT_LANGUAGE: str = "eng"

# Language display names for the UI
LANGUAGE_DISPLAY: dict[str, str] = {
    "eng": "English",
    "fra": "French",
    "deu": "German",
    "spa": "Spanish",
    "chi_sim": "Chinese (Simplified)",
    "ara": "Arabic",
}

# ---------------------------------------------------------------------------
# TrOCR model variants
# ---------------------------------------------------------------------------
TROCR_HANDWRITTEN_MODEL: str = "microsoft/trocr-base-handwritten"
TROCR_PRINTED_MODEL: str = "microsoft/trocr-base-printed"

# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------
CLASSIFIER_WEIGHTS_PATH: Path = MODELS_DIR / "classifier.pth"

# Rule-based thresholds (Version A)
CLASSIFIER_WHITE_PIXEL_THRESHOLD: float = 0.75   # ratio of white/near-white pixels
CLASSIFIER_SATURATION_THRESHOLD: float = 30.0    # mean HSV saturation for scene images
CLASSIFIER_EDGE_DENSITY_THRESHOLD: float = 0.08  # Canny edge density
CLASSIFIER_STROKE_VAR_THRESHOLD: float = 0.015   # stroke-width variance (normalised)

# ---------------------------------------------------------------------------
# Engine routing table
# ---------------------------------------------------------------------------
ENGINE_ROUTING: dict[str, list[str]] = {
    "printed":     ["tesseract", "paddleocr", "doctr", "easyocr"],
    "handwritten": ["trocr", "paddleocr", "easyocr"],
    "scene":       ["easyocr", "paddleocr"],
}

ALL_ENGINES: list[str] = ["tesseract", "easyocr", "paddleocr", "trocr", "doctr"]

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
PREPROCESS_MIN_HEIGHT: int = 1000      # upscale images shorter than this
PREPROCESS_DESKEW_THRESHOLD: float = 0.5  # degrees; skip rotation if below
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID: tuple[int, int] = (8, 8)

# ---------------------------------------------------------------------------
# OCR engine confidence thresholds
# ---------------------------------------------------------------------------
# Tesseract word confidence (Tesseract returns 0-100; we convert to 0-1)
TESSERACT_CONF_THRESHOLD: float = 0.0  # skip words with conf <= this (after /100)

# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------
# Similarity ratio for character-level alignment in word_level_vote
FUSION_CHAR_SIMILARITY_THRESHOLD: float = 0.6
# Agreement threshold below which a word is considered "low agreement"
FUSION_LOW_AGREEMENT_THRESHOLD: float = 0.5

# ---------------------------------------------------------------------------
# Parallel execution
# ---------------------------------------------------------------------------
MAX_WORKERS: int = 5  # ThreadPoolExecutor max workers for parallel engine runs

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# ---------------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------------
API_HOST: str = "0.0.0.0"
API_PORT: int = 8000

# Maximum upload size in bytes (default 20 MB)
API_MAX_UPLOAD_BYTES: int = int(os.getenv("API_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))

# Maximum image dimension (width or height) in pixels
API_MAX_IMAGE_DIM: int = int(os.getenv("API_MAX_IMAGE_DIM", "10000"))

# Maximum concurrent OCR requests in-flight (semaphore)
API_MAX_CONCURRENT_REQUESTS: int = int(os.getenv("API_MAX_CONCURRENT_REQUESTS", "4"))

# Allowed image MIME types / file extensions
API_ALLOWED_EXTENSIONS: frozenset = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp", ".pdf"}
)

# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
BENCHMARK_OUTPUT_CSV: Path = OUTPUTS_DIR / "benchmark_report.csv"
BENCHMARK_SUMMARY_CSV: Path = OUTPUTS_DIR / "benchmark_summary.csv"
