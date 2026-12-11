"""
app.py — Streamlit UI entry point for Smart Multi-Engine OCR System.

Run with:
    streamlit run smart_ocr/app.py
"""

import io
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st

# Make sure the package root is importable when run directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from smart_ocr.config import (
    ALL_ENGINES,
    DEFAULT_LANGUAGE,
    LANGUAGE_DISPLAY,
    OUTPUTS_DIR,
    SUPPORTED_LANGUAGES,
    TROCR_HANDWRITTEN_MODEL,
    TROCR_PRINTED_MODEL,
)
from smart_ocr.modules.classifier import classify_image
from smart_ocr.modules.engines import run_all
from smart_ocr.modules.evaluate import evaluate_all
from smart_ocr.modules.fusion import fuse
from smart_ocr.modules.preprocess import preprocess
from smart_ocr.modules.router import select_engines
from smart_ocr.modules.utils import (
    build_comparison_rows,
    draw_boxes,
    export_csv,
    export_json,
    export_txt,
    setup_logging,
)

setup_logging()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Multi-Engine OCR",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Cached model warm-up helpers (lazy — only triggered when an engine is called)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading OCR models… (first run may take a few minutes)")
def _warm_easyocr(lang: str):
    from smart_ocr.modules.engines import _get_easyocr
    return _get_easyocr(lang)


@st.cache_resource(show_spinner="Loading PaddleOCR…")
def _warm_paddle(lang: str):
    from smart_ocr.modules.engines import _get_paddleocr
    return _get_paddleocr(lang)


@st.cache_resource(show_spinner="Loading docTR…")
def _warm_doctr():
    from smart_ocr.modules.engines import _get_doctr
    return _get_doctr()


@st.cache_resource(show_spinner="Loading TrOCR…")
def _warm_trocr(model_name: str):
    from smart_ocr.modules.engines import _get_trocr
    return _get_trocr(model_name)


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def _highlight_low_agreement(word_scores: list) -> str:
    """Build an HTML string with low-agreement words highlighted in amber/red."""
    if not word_scores:
        return ""
    parts = []
    for ws in word_scores:
        word = ws["word"]
        ag = ws["agreement"]
        if ag < 0.35:
            parts.append(f'<span style="background:#fca5a5;border-radius:3px;padding:0 2px">{word}</span>')
        elif ag < 0.60:
            parts.append(f'<span style="background:#fde68a;border-radius:3px;padding:0 2px">{word}</span>')
        else:
            parts.append(word)
    return " ".join(parts)


def _pil_to_bytes(array: np.ndarray, fmt: str = "PNG") -> bytes:
    """Convert a NumPy BGR/gray array to PNG bytes for Streamlit."""
    from PIL import Image as PILImage
    import cv2

    if len(array.shape) == 2:
        pil = PILImage.fromarray(array)
    else:
        rgb = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        pil = PILImage.fromarray(rgb)
    buf = io.BytesIO()
    pil.save(buf, format=fmt)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

def main() -> None:
    st.title("🔍 Smart Multi-Engine OCR System")
    st.markdown(
        "Upload an image or PDF and extract text using five OCR engines "
        "(Tesseract, PaddleOCR, EasyOCR, TrOCR, docTR). "
        "The system automatically picks the right engines and fuses their outputs "
        "into a single, more accurate result."
    )

    # ------------------------------------------------------------------ Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        engine_mode = st.radio(
            "Engine Mode",
            options=["Auto", "All", "Manual"],
            index=0,
            help="Auto: best engines for the detected image type. All: run all five. Manual: pick yourself.",
        )

        manual_engines = []
        if engine_mode == "Manual":
            manual_engines = st.multiselect(
                "Select Engines",
                options=ALL_ENGINES,
                default=["tesseract", "easyocr"],
            )

        fusion_method = st.selectbox(
            "Fusion Method",
            options=["word_level_vote", "confidence_select", "majority_vote"],
            index=0,
            help="word_level_vote: ROVER-style word-level weighted voting (recommended).",
        )

        language = st.selectbox(
            "Language",
            options=SUPPORTED_LANGUAGES,
            index=SUPPORTED_LANGUAGES.index(DEFAULT_LANGUAGE),
            format_func=lambda c: LANGUAGE_DISPLAY.get(c, c),
        )

        ground_truth = st.text_area(
            "Ground Truth (optional)",
            height=100,
            help="Paste the correct text to compute CER / WER accuracy scores.",
        )

        show_preprocess = st.toggle("Show Preprocessing Steps", value=True)

    # --------------------------------------------------------------- File upload
    st.subheader("📁 Input")
    col_upload, col_camera = st.columns([3, 1])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload image or PDF",
            type=["jpg", "jpeg", "png", "bmp", "tiff", "tif", "pdf", "webp"],
        )

    with col_camera:
        camera_image = st.camera_input("Or capture with camera")

    source_file = uploaded_file or camera_image
    if source_file is None:
        st.info("👆 Upload an image or PDF to get started.")
        st.stop()

    # Save upload to a temp file
    suffix = Path(source_file.name).suffix if hasattr(source_file, "name") else ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(source_file.read())
        tmp_path = tmp.name

    # ------------------------------------------------------------ Preprocess
    with st.spinner("Preprocessing image…"):
        try:
            prep = preprocess(tmp_path)
        except Exception as exc:
            st.error(f"Preprocessing failed: {exc}")
            os.unlink(tmp_path)
            st.stop()

    original_path = prep["original"]
    clean_path = prep["clean"]
    original_array = prep["original_array"]
    clean_array = prep["clean_array"]

    if show_preprocess:
        st.subheader("🖼️ Image Preview")
        col_orig, col_clean = st.columns(2)
        with col_orig:
            st.markdown("**Original**")
            st.image(_pil_to_bytes(original_array), use_column_width=True)
        with col_clean:
            st.markdown("**Preprocessed (clean)**")
            st.image(clean_array, use_column_width=True)

    # ------------------------------------------------------------ Classify
    with st.spinner("Classifying image type…"):
        cls_result = classify_image(original_path)

    image_type = cls_result["type"]
    cls_confidence = cls_result["confidence"]

    # ------------------------------------------------------------ Route
    routing = select_engines(
        image_type=image_type,
        mode=engine_mode.lower(),
        manual_engines=manual_engines if engine_mode == "Manual" else None,
    )
    engines_to_run = routing["engines"]
    trocr_model = routing["trocr_model"]

    st.info(
        f"🔎 Detected image type: **{image_type}** "
        f"(confidence {cls_confidence:.0%}, method: {cls_result['method']})  \n"
        f"🤖 Engines selected: **{', '.join(engines_to_run)}**"
    )

    # ------------------------------------------------------------ Run OCR
    if st.button("▶️ Run OCR", type="primary"):
        with st.spinner("Running OCR engines in parallel… (first run loads models)"):
            engine_results = run_all(
                engines=engines_to_run,
                original_path=original_path,
                clean_path=clean_path,
                language=language,
                trocr_model=trocr_model,
            )

        # -------------------------------------------------- Fusion
        with st.spinner("Fusing results…"):
            fusion_result = fuse(engine_results, method=fusion_method)

        # -------------------------------------------------- Evaluate
        gt_text = ground_truth.strip() if ground_truth.strip() else None
        scores = evaluate_all(engine_results, fusion_result["text"], gt_text)

        # ===================================================== Display
        st.markdown("---")
        st.subheader("✅ Final Fused Result")

        word_scores = fusion_result.get("word_scores", [])
        low_ag = fusion_result.get("low_agreement_words", [])

        if word_scores:
            html = _highlight_low_agreement(word_scores)
            st.markdown(
                f'<div style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:8px;'
                f'padding:16px;font-size:1.05em;line-height:1.8">{html}</div>',
                unsafe_allow_html=True,
            )
            if low_ag:
                st.caption(
                    f"⚠️ Low-agreement words highlighted: "
                    f"🟡 moderate, 🔴 low  ({len(low_ag)} words)"
                )
        else:
            st.markdown(
                f'<div style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:8px;'
                f'padding:16px;font-size:1.05em">{fusion_result["text"] or "(no text detected)"}</div>',
                unsafe_allow_html=True,
            )

        # -------------------------------------------------- Comparison table
        st.markdown("---")
        st.subheader("📊 Engine Comparison")

        import pandas as pd

        rows = build_comparison_rows(engine_results, scores)
        df = pd.DataFrame(rows)
        # Rename columns for display
        df.columns = [c.replace("_", " ").title() for c in df.columns]
        st.dataframe(df, use_container_width=True)

        # -------------------------------------------------- Charts
        st.subheader("📈 Charts")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            time_data = {r["engine"]: r["time"] for r in engine_results if not r.get("error")}
            if time_data:
                st.markdown("**Time per Engine (seconds)**")
                st.bar_chart(time_data)

        with chart_col2:
            conf_data = {r["engine"]: r["confidence"] for r in engine_results if not r.get("error")}
            if conf_data:
                st.markdown("**Confidence per Engine**")
                st.bar_chart(conf_data)

        if gt_text:
            cer_data = {
                name: sc["CER"]
                for name, sc in scores.items()
                if sc.get("CER") is not None
            }
            if cer_data:
                st.markdown("**CER per Engine**")
                st.bar_chart(cer_data)

        # -------------------------------------------------- Bounding boxes
        st.markdown("---")
        st.subheader("🗺️ Bounding Boxes (best engine)")
        valid_res = [r for r in engine_results if not r.get("error") and r.get("boxes")]
        if valid_res:
            best_res = max(valid_res, key=lambda r: r.get("confidence", 0.0))
            boxed = draw_boxes(original_array, best_res["boxes"])
            st.image(_pil_to_bytes(boxed), caption=f"Engine: {best_res['engine']}", use_column_width=True)
        else:
            st.info("No bounding boxes available.")

        # -------------------------------------------------- Per-engine raw output
        st.markdown("---")
        st.subheader("🔬 Raw Engine Outputs")
        for r in engine_results:
            with st.expander(f"{r['engine'].upper()} — conf={r.get('confidence', 0):.3f}  time={r.get('time', 0):.2f}s"):
                if r.get("error"):
                    st.error(f"Error: {r['error']}")
                else:
                    st.text_area("Text", value=r.get("text", ""), height=120, key=f"raw_{r['engine']}", disabled=True)

        # -------------------------------------------------- Exports
        st.markdown("---")
        st.subheader("💾 Export")

        full_payload = {
            "image_type": image_type,
            "classifier": cls_result,
            "engines_used": engines_to_run,
            "fusion_method": fusion_method,
            "fusion_result": {k: v for k, v in fusion_result.items() if k != "word_scores"},
            "engine_results": [
                {k: v for k, v in r.items() if k != "boxes"} for r in engine_results
            ],
            "scores": scores,
        }

        col_txt, col_json, col_csv = st.columns(3)

        with col_txt:
            txt_bytes = fusion_result["text"].encode("utf-8")
            st.download_button(
                "📄 Download TXT",
                data=txt_bytes,
                file_name="ocr_result.txt",
                mime="text/plain",
            )

        with col_json:
            json_bytes = json.dumps(full_payload, indent=2, ensure_ascii=False).encode("utf-8")
            st.download_button(
                "📦 Download JSON",
                data=json_bytes,
                file_name="ocr_result.json",
                mime="application/json",
            )

        with col_csv:
            import csv as _csv
            csv_buf = io.StringIO()
            if rows:
                writer = _csv.DictWriter(csv_buf, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            st.download_button(
                "📊 Download CSV",
                data=csv_buf.getvalue().encode("utf-8"),
                file_name="ocr_comparison.csv",
                mime="text/csv",
            )

    # Clean up temp file
    try:
        os.unlink(tmp_path)
    except OSError:
        pass


if __name__ == "__main__":
    main()
