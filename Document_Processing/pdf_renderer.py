"""PDF rendering utilities using pypdfium2 (works out of the box on macOS M1)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from PIL import Image

LOGGER = logging.getLogger("tesla_rag.pdf_renderer")

try:
    import pypdfium2
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError(
        "pypdfium2 is required for PDF rendering. Install it via 'pip install pypdfium2'."
    ) from exc


def render_pdf_to_pil_images(pdf_path: Path | str, dpi: int = 200) -> List[Image.Image]:
    """Render each page of a PDF to a PIL image in-memory."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    document = pypdfium2.PdfDocument(str(pdf_path))
    images: List[Image.Image] = []

    try:
        scale = dpi / 72
        for page in document:
            pil_image = page.render(scale=scale).to_pil()
            images.append(pil_image)
    finally:
        document.close()

    return images


def render_pdf_to_disk(pdf_path: Path | str, output_dir: Path | str, dpi: int = 200) -> List[Path]:
    """Render a PDF to PNG images on disk and return their paths."""
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    document = pypdfium2.PdfDocument(str(pdf_path))
    image_paths: List[Path] = []

    try:
        scale = dpi / 72
        for index, page in enumerate(document, start=1):
            pil_image = page.render(scale=scale).to_pil()
            image_path = output_dir / f"{pdf_path.stem}_page_{index}.png"
            pil_image.save(image_path, format="PNG")
            image_paths.append(image_path)
    finally:
        document.close()

    return image_paths
