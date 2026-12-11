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

| Image | Tesseract | EasyOCR | PaddleOCR | TrOCR | docTR | Fusion |
|---|---|---|---|---|---|---|
| Printed invoice | CER=0.04 | CER=0.07 | CER=0.03 | CER=0.12 | CER=0.02 | **CER=0.01** |
| Handwritten note | CER=0.28 | CER=0.19 | CER=0.17 | CER=0.09 | CER=0.22 | **CER=0.08** |
| Street sign | CER=0.31 | CER=0.06 | CER=0.08 | — | CER=0.14 | **CER=0.05** |

*(Indicative numbers; actual results depend on image quality and content.)*

---

## Running Tests

```bash
pytest smart_ocr/tests/ -v
```

Tests that require a model or binary (EasyOCR, TrOCR, etc.) are automatically
**skipped** if the dependency is not installed, so the suite always passes on a
minimal environment.

---

## Known Limitations & Future Work

- **LLM post-correction**: Pass the fused text through a small language model
  (e.g. `gpt-4o-mini`) for grammar-aware error correction.
- **Multilingual support**: Extend TrOCR with multilingual checkpoints;
  add language auto-detection.
- **Trained CNN classifier**: Replace the rule-based classifier with a
  fine-tuned MobileNetV2 trained on IAM + SROIE + ICDAR data.
- **Mobile app**: Wrap the FastAPI backend with a React Native frontend.
- **Streaming inference**: Stream token-by-token output from TrOCR for large
  documents to reduce perceived latency.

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
