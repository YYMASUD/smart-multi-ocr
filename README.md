# Smart Multi-Engine OCR System

Comparative Analysis and Ensemble of Deep Learning OCR Engines for Robust Text Extraction.

---

## Overview

No single OCR engine excels at every image type.  This project combines **five OCR engines**
into a unified web application that:

1. **Automatically classifies** the input image (printed document, handwriting, or scene text).
2. **Routes** to the most appropriate subset of engines.
3. **Runs all selected engines in parallel.**
4. **Fuses** their outputs into a single, more accurate result.
5. **Evaluates** accuracy (CER / WER) and speed per engine.
6. **Displays** everything in an interactive Streamlit dashboard with download options.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    Smart Multi-Engine OCR Pipeline                      │
└─────────────────────────────────────────────────────────────────────────┘

   Upload Image / PDF
          │
          ▼
   ┌─────────────┐
   │  Preprocess  │  grayscale → denoise → deskew → upscale → CLAHE → binarise
   └──────┬──────┘
          │  original (RGB)         clean (binary)
          ▼
   ┌─────────────┐
   │  Classifier  │  rule-based heuristics (or optional MobileNetV2)
   └──────┬──────┘
          │  "printed" | "handwritten" | "scene"
          ▼
   ┌─────────────┐
   │    Router    │  mode: auto / all / manual
   └──────┬──────┘
          │  selected engine list + TrOCR model variant
          ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │                    Parallel Engine Execution                         │
   │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌───────┐  ┌────────┐  │
   │  │Tesseract │  │ EasyOCR  │  │PaddleOCR │  │ TrOCR │  │ docTR  │  │
   │  │(clean)   │  │(original)│  │(original)│  │(orig) │  │(orig)  │  │
   │  └────┬─────┘  └────┬─────┘  └────┬─────┘  └───┬───┘  └───┬────┘  │
   └───────┴──────────────┴─────────────┴────────────┴──────────┴───────┘
                                   │
                           EngineResult dicts
                          (text, confidence, time, boxes)
                                   │
                                   ▼
                          ┌─────────────────┐
                          │     Fusion       │
                          │  word_level_vote │  ← ROVER-style (default)
                          │  confidence_sel  │
                          │  majority_vote   │
                          └────────┬─────────┘
                                   │
                                   ▼
                          ┌─────────────────┐
                          │    Evaluate      │  CER / WER  (jiwer)
                          └────────┬─────────┘
                                   │
                                   ▼
                          ┌─────────────────┐
                          │   Dashboard      │  Streamlit UI
                          └────────┬─────────┘
                                   │
                              Export: TXT / JSON / CSV
```

---

## OCR Engines

| Engine | Best At | Image Input | Notes |
|---|---|---|---|
| **Tesseract** | Clean printed text | Clean (binarised) | Fast; poor on handwriting |
| **PaddleOCR** | Multilingual, receipts, rotated text | Original | Strong all-rounder |
| **EasyOCR** | Scene text (signs, plates) | Original | Best on natural images |
| **TrOCR** | Handwriting | Original (line crops) | Line-by-line; detection via PaddleOCR |
| **docTR** | Structured documents, forms | Original | Preserves layout best |

---

## Folder Structure

```
smart_ocr/
├── app.py                  # Streamlit UI (entry point)
├── api.py                  # FastAPI REST endpoint
├── config.py               # Central settings
├── requirements.txt
├── modules/
│   ├── preprocess.py       # Image cleaning pipeline
│   ├── classifier.py       # Image type detection
│   ├── router.py           # Engine selection
│   ├── engines.py          # 5 OCR engine wrappers
│   ├── fusion.py           # Result fusion algorithms
│   ├── evaluate.py         # CER / WER / timing
│   └── utils.py            # Logging, export helpers
├── benchmark/
│   └── run_benchmark.py    # Batch evaluation
├── tests/
│   ├── test_preprocess.py
│   ├── test_engines.py
│   └── test_fusion.py
├── samples/                # Sample images
└── outputs/                # Saved results and reports
Dockerfile
```

---

## Installation

### Prerequisites

- Python 3.10
- Tesseract OCR binary:
  - **Windows**: [download from UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki), then set `TESSERACT_CMD` env var.
  - **Ubuntu/Debian**: `sudo apt install tesseract-ocr`
  - **macOS**: `brew install tesseract`

### Quick Start (all platforms)

```bash
# 1. Clone
git clone https://github.com/YYMASUD/smart-multi-ocr.git
cd smart-multi-ocr

# 2. Create a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 3. Install dependencies
pip install -r smart_ocr/requirements.txt

# 4. Run the UI
streamlit run smart_ocr/app.py
```

> **Note on PaddlePaddle / PyTorch conflicts**  
> If you hit dependency conflicts between `paddlepaddle` and `torch`, use two
> separate virtual environments — one with just `paddlepaddle + paddleocr`
> (exposed as a micro-service) and another with the rest. Alternatively, use
> Docker (see below), which pins compatible versions.

### Docker

```bash
# Build
docker build -t smart-ocr .

# Run
docker run -p 8501:8501 smart-ocr

# Open http://localhost:8501
```

---

## Running the REST API

```bash
uvicorn smart_ocr.api:app --host 0.0.0.0 --port 8000 --reload
```

**Endpoints**

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service health check |
| `POST` | `/ocr` | Upload image, get all engine outputs + fused text |

**Example request**

```bash
curl -X POST http://localhost:8000/ocr \
  -F "file=@samples/invoice.png" \
  -F "mode=auto" \
  -F "fusion=word_level_vote"
```

---

## Running the Benchmark

```bash
python -m smart_ocr.benchmark.run_benchmark \
    --images ./samples \
    --gt ./samples \
    --mode all
```

Outputs are saved to `outputs/benchmark_report.csv` and `outputs/benchmark_summary.csv`.

---

## Benchmarking Datasets

| Dataset | Type | URL |
|---|---|---|
| **IAM Handwriting** | Handwritten lines | https://fki.tic.heia-fr.ch/databases/iam-handwriting-database |
| **SROIE** | Scanned receipts | https://rrc.cvc.uab.es/?ch=13 |
| **FUNSD** | Forms | https://guillaumejaume.github.io/FUNSD/ |
| **ICDAR 2015** | Scene text | https://rrc.cvc.uab.es/?ch=4 |

---

## Fusion Algorithms

### 1. `majority_vote`
Normalises and lower-cases all engine outputs, then returns the most frequently
occurring text (restoring original casing).  Simple but loses partial corrections.

### 2. `confidence_select`
Returns the full text of the engine that reported the highest average confidence
score.  Fast but relies on the engine's self-reported confidence being accurate.

### 3. `word_level_vote` *(default — recommended)*
ROVER (Recognizer Output Voting Error Reduction) inspired:

1. The highest-confidence result becomes the **anchor**.
2. Every other result is **aligned** to the anchor word-by-word using
   `difflib.SequenceMatcher`.
3. For each aligned position, votes are accumulated **weighted by engine confidence**.
4. For `replace` blocks of unequal length, character-level similarity
   (`SequenceMatcher.ratio()`) is used to pair the most likely equivalents.
5. The word with the highest total weight at each position is chosen.
6. Per-word agreement scores are returned so the UI can highlight uncertain words.

---

## Sample Results

> **No benchmark results are included in this repository.**
> The numbers that appeared here previously were illustrative only and were not
> obtained by actually running any benchmark.  Run the benchmark script yourself
> (see [Running the Benchmark](#running-the-benchmark)) against one of the
> [recommended datasets](#benchmarking-datasets) to obtain real figures.

---

## Running Tests

```bash
pytest smart_ocr/tests/ -v
```

Tests that require a model or binary (EasyOCR, TrOCR, etc.) are automatically
**skipped** if the dependency is not installed, so the suite always passes on a
minimal environment.

---

## Known Limitations & Current Behavior

### PDF Support
- **Only the first page of a PDF is processed.**  Multi-page PDF support is
  not yet implemented.  When a multi-page PDF is uploaded, the system logs a
  warning and processes page 1 only.  Pages 2+ are silently skipped.
- **System dependency required**: PDF processing requires
  [poppler](https://poppler.freedesktop.org/) to be installed (`poppler-utils`
  on Debian/Ubuntu, available in the Docker image).

### Engine Languages
- Supported Tesseract-style language codes: `eng`, `fra`, `deu`, `spa`,
  `chi_sim`, `ara`.  Passing an unsupported code returns an error result for
  that engine and continues with the remaining engines.  It does **not** crash
  the application.

### Confidence Values
- Confidence scores are **not cross-engine calibrated**.  A 0.9 from Tesseract
  does not mean the same thing as a 0.9 from EasyOCR.  `word_level_vote` uses
  them as relative weights within a single run; `confidence_select` picks the
  engine reporting the highest value and may not pick the most accurate engine.

### Model Downloads
- TrOCR, EasyOCR, PaddleOCR, and docTR download model weights on first use
  (~200 MB – 2 GB each).  The first request may take several minutes.
- `/health` reports which engine packages are importable but cannot guarantee
  model weights are cached locally.

### Docker / Installation
- The Docker image has not been built or tested in CI.  It is provided as a
  starting point.  Verify by running `docker build -t smart-ocr .` in your own
  environment.
- PaddlePaddle and PyTorch may conflict if installed in the same virtual
  environment.  Use Docker or separate virtual environments if you encounter
  dependency errors.

### Future Work
- **LLM post-correction**: Pass the fused text through a small language model
  for grammar-aware error correction.
- **Multi-page PDF**: Process each page independently and return per-page results.
- **Multilingual TrOCR**: Use multilingual checkpoints and add language
  auto-detection.
- **Trained CNN classifier**: Replace the rule-based image classifier with a
  fine-tuned MobileNetV2.

---

## Licenses

| Component | License |
|---|---|
| Tesseract OCR | Apache 2.0 |
| PaddleOCR | Apache 2.0 |
| EasyOCR | Apache 2.0 |
| docTR (Mindee) | Apache 2.0 |
| TrOCR (Microsoft) | MIT |
| This project | MIT |
