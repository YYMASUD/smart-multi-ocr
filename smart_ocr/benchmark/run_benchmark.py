"""
run_benchmark.py — Batch evaluation of all engines and fusion methods.

Usage
-----
    python -m smart_ocr.benchmark.run_benchmark --images ./samples --gt ./samples

The script expects:
  - ``--images``  directory containing image files (JPG/PNG/etc.)
  - ``--gt``      directory containing .txt files with matching stems
                  (e.g. invoice.jpg → invoice.txt)

Outputs
-------
  outputs/benchmark_report.csv   — per-image, per-engine results
  outputs/benchmark_summary.csv  — average CER / WER / time per engine and fusion
"""

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

# Allow running as __main__ from the project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from smart_ocr.config import (
    ALL_ENGINES,
    BENCHMARK_OUTPUT_CSV,
    BENCHMARK_SUMMARY_CSV,
    DEFAULT_LANGUAGE,
)
from smart_ocr.modules.classifier import classify_image
from smart_ocr.modules.engines import run_all
from smart_ocr.modules.evaluate import evaluate_all
from smart_ocr.modules.fusion import fuse
from smart_ocr.modules.preprocess import preprocess
from smart_ocr.modules.router import select_engines
from smart_ocr.modules.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

FUSION_METHODS = ["word_level_vote", "confidence_select", "majority_vote"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def _load_ground_truth(image_path: Path, gt_dir: Path) -> Optional[str]:
    """Load ground truth text for an image if a matching .txt file exists."""
    gt_file = gt_dir / (image_path.stem + ".txt")
    if gt_file.exists():
        return gt_file.read_text(encoding="utf-8").strip()
    return None


def run_benchmark(
    images_dir: str,
    gt_dir: str,
    language: str = DEFAULT_LANGUAGE,
    mode: str = "all",
) -> None:
    """Evaluate all engines and fusion methods on every image in *images_dir*.

    Args:
        images_dir: Path to directory containing input images.
        gt_dir:     Path to directory containing ground-truth .txt files.
        language:   OCR language code.
        mode:       Engine mode ("all" to run all five on every image,
                    "auto" to route by image type).
    """
    img_dir = Path(images_dir)
    gt_path = Path(gt_dir)

    image_files = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_files:
        logger.error("No images found in '%s'.", images_dir)
        return

    logger.info("Benchmark: %d images in '%s'.", len(image_files), images_dir)

    report_rows: List[Dict] = []
    # accumulator: engine/fusion → {cer_sum, wer_sum, time_sum, count}
    accum: Dict[str, Dict] = {}

    for img_path in image_files:
        logger.info("Processing: %s", img_path.name)

        gt_text = _load_ground_truth(img_path, gt_path)
        if gt_text is None:
            logger.warning("No ground truth for '%s'; skipping.", img_path.name)

        # Preprocess
        try:
            prep = preprocess(str(img_path))
        except Exception as exc:
            logger.error("Preprocess failed for %s: %s", img_path.name, exc)
            continue

        original_path = prep["original"]
        clean_path = prep["clean"]

        # Classify & route
        cls_result = classify_image(original_path)
        image_type = cls_result["type"]
        routing = select_engines(image_type=image_type, mode=mode)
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

        # Evaluate all fusions
        for fm in FUSION_METHODS:
            try:
                fusion_res = fuse(engine_results, method=fm)
            except Exception as exc:
                logger.error("Fusion '%s' failed for %s: %s", fm, img_path.name, exc)
                continue

            scores = evaluate_all(engine_results, fusion_res["text"], gt_text)

            # Per-engine rows
            for r in engine_results:
                engine = r["engine"]
                sc = scores.get(engine, {"CER": None, "WER": None})
                row = {
                    "image":         img_path.name,
                    "image_type":    image_type,
                    "fusion_method": fm,
                    "engine":        engine,
                    "confidence":    r.get("confidence"),
                    "time_s":        r.get("time"),
                    "CER":           sc.get("CER"),
                    "WER":           sc.get("WER"),
                    "error":         r.get("error"),
                }
                report_rows.append(row)

                # Accumulate
                key = engine
                if key not in accum:
                    accum[key] = {"cer": 0.0, "wer": 0.0, "time": 0.0, "n": 0}
                if sc.get("CER") is not None:
                    accum[key]["cer"] += sc["CER"]
                    accum[key]["wer"] += sc.get("WER", 0.0)
                    accum[key]["n"] += 1
                if r.get("time") is not None:
                    accum[key]["time"] += r["time"]

            # Fusion row
            fsc = scores.get("fusion", {"CER": None, "WER": None})
            report_rows.append({
                "image":         img_path.name,
                "image_type":    image_type,
                "fusion_method": fm,
                "engine":        f"fusion:{fm}",
                "confidence":    None,
                "time_s":        None,
                "CER":           fsc.get("CER"),
                "WER":           fsc.get("WER"),
                "error":         None,
            })
            fkey = f"fusion:{fm}"
            if fkey not in accum:
                accum[fkey] = {"cer": 0.0, "wer": 0.0, "time": 0.0, "n": 0}
            if fsc.get("CER") is not None:
                accum[fkey]["cer"] += fsc["CER"]
                accum[fkey]["wer"] += fsc.get("WER", 0.0)
                accum[fkey]["n"] += 1

    # Write report CSV
    if report_rows:
        BENCHMARK_OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        with BENCHMARK_OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(report_rows[0].keys()))
            writer.writeheader()
            writer.writerows(report_rows)
        logger.info("Benchmark report saved: %s", BENCHMARK_OUTPUT_CSV)

    # Write summary CSV
    summary_rows = []
    best_cer = {"engine": None, "cer": float("inf")}
    for key, v in accum.items():
        n = v["n"] or 1
        avg_cer = v["cer"] / n
        avg_wer = v["wer"] / n
        avg_time = v["time"] / max(1, len(image_files))
        summary_rows.append({
            "engine_or_fusion": key,
            "avg_CER":          round(avg_cer, 4),
            "avg_WER":          round(avg_wer, 4),
            "avg_time_s":       round(avg_time, 4),
            "n_images":         n,
        })
        if avg_cer < best_cer["cer"]:
            best_cer = {"engine": key, "cer": avg_cer}

    if summary_rows:
        with BENCHMARK_SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        logger.info("Benchmark summary saved: %s", BENCHMARK_SUMMARY_CSV)

    # Print summary
    print("\n=== BENCHMARK SUMMARY ===")
    for row in sorted(summary_rows, key=lambda r: (r["avg_CER"] or 1)):
        print(
            f"  {row['engine_or_fusion']:<30}  "
            f"CER={row['avg_CER']:.4f}  WER={row['avg_WER']:.4f}  "
            f"time={row['avg_time_s']:.3f}s"
        )
    if best_cer["engine"]:
        print(f"\n🏆 Best overall (lowest CER): {best_cer['engine']}  CER={best_cer['cer']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark all OCR engines.")
    parser.add_argument(
        "--images", required=True, help="Directory containing input images"
    )
    parser.add_argument(
        "--gt", required=True, help="Directory containing .txt ground-truth files"
    )
    parser.add_argument(
        "--language", default=DEFAULT_LANGUAGE, help="Language code (default: eng)"
    )
    parser.add_argument(
        "--mode", default="all", choices=["auto", "all"],
        help="Engine routing mode"
    )
    args = parser.parse_args()
    run_benchmark(args.images, args.gt, args.language, args.mode)
