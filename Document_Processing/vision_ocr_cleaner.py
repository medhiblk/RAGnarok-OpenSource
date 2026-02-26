"""OCR utilities with image pre-processing and PDF rendering fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pytesseract
from PIL import Image

try:
    # Preferred on macOS M1 (no Poppler dependency).
    from Document_Processing.pdf_renderer import render_pdf_to_pil_images
except Exception:  # pragma: no cover - fallback below
    render_pdf_to_pil_images = None

try:
    # Optional fallback if already installed.
    from pdf2image import convert_from_path
except Exception:  # pragma: no cover
    convert_from_path = None


def extract_clean_ocr_text_from_pdf(
    file_path: str,
    min_confidence: int = 60,
    min_words: int = 4,
    dpi: int = 220,
) -> str:
    """
    Performs OCR on PDF pages and filters out low-confidence text.

    Rendering order:
    1. pypdfium2 (via pdf_renderer)
    2. pdf2image (if available)
    """
    pages = _render_pdf_pages(file_path, dpi=dpi)
    if not pages:
        return ""

    clean_texts: List[str] = []
    for image in pages:
        page_text = extract_clean_text_from_slide(
            image=image,
            min_confidence=min_confidence,
            min_words=min_words,
        )
        if page_text:
            clean_texts.append(page_text)

    return "\n\n".join(clean_texts).strip()


def extract_clean_text_from_slide(
    image: Image.Image,
    min_confidence: int = 60,
    min_words: int = 4,
) -> str:
    """
    Performs OCR on a single slide image using Tesseract with image pre-processing.
    """
    processed = _preprocess_for_ocr(image)
    data = pytesseract.image_to_data(processed, output_type=pytesseract.Output.DICT, config="--oem 3 --psm 6")

    lines: Dict[tuple[int, int, int], List[str]] = {}
    confidences: Dict[tuple[int, int, int], List[float]] = {}

    text_values = data.get("text", [])
    for idx, word in enumerate(text_values):
        word = (word or "").strip()
        if not word:
            continue

        conf_raw = str(data.get("conf", ["0"])[idx])
        try:
            confidence = float(conf_raw)
        except ValueError:
            confidence = 0.0

        if confidence < float(min_confidence):
            continue

        key = (
            int(data.get("block_num", [0])[idx]),
            int(data.get("par_num", [0])[idx]),
            int(data.get("line_num", [0])[idx]),
        )
        lines.setdefault(key, []).append(word)
        confidences.setdefault(key, []).append(confidence)

    kept_lines: List[str] = []
    for key in sorted(lines.keys()):
        words = lines[key]
        if len(words) < min_words:
            continue
        # Keep only lines with stable OCR confidence.
        avg_conf = sum(confidences.get(key, [0.0])) / max(len(confidences.get(key, [])), 1)
        if avg_conf >= float(min_confidence):
            kept_lines.append(" ".join(words))

    return "\n".join(kept_lines).strip()


def _preprocess_for_ocr(image: Image.Image) -> np.ndarray:
    """Enhance text contrast before Tesseract."""
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Remove noise while preserving text edges.
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)

    # Adaptive threshold works better on mixed slide backgrounds.
    th = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        11,
    )

    # Mild morphology to connect broken glyphs.
    kernel = np.ones((1, 1), np.uint8)
    cleaned = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
    return cleaned


def _render_pdf_pages(file_path: str, dpi: int = 220) -> List[Image.Image]:
    pdf_path = Path(file_path)
    if not pdf_path.exists():
        return []

    if render_pdf_to_pil_images is not None:
        try:
            return render_pdf_to_pil_images(pdf_path, dpi=dpi)
        except Exception:
            pass

    if convert_from_path is not None:
        try:
            return convert_from_path(str(pdf_path), dpi=dpi)
        except Exception:
            return []

    return []


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python vision_ocr_cleaner.py <pdf_path>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    if not Path(pdf_path).exists():
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    cleaned_text = extract_clean_ocr_text_from_pdf(pdf_path)
    print("\n--- OCR OUTPUT ---\n")
    print(cleaned_text[:5000])
