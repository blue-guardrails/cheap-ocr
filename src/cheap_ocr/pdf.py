# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""PDF rendering utilities.

PDFium (`pypdfium2`) is the default renderer because it is suitable for a
permissively licensed open-source SDK. PyMuPDF support is optional and must be
explicitly selected by users who are comfortable with its AGPL licensing.
"""

import importlib
from typing import Any

from PIL import Image

from .settings import PdfRenderer
from .types import Page


def count_pdf_pages(pdf_bytes: bytes, renderer: PdfRenderer = "pdfium") -> int:
    """Return the number of pages in a PDF byte payload."""
    if renderer == "pymupdf":
        return _count_pdf_pages_pymupdf(pdf_bytes)
    return _count_pdf_pages_pdfium(pdf_bytes)


def render_pdf_pages(
    pdf_bytes: bytes,
    page_indices: list[int],
    dpi: int = 200,
    max_width_or_height: int = 3500,
    renderer: PdfRenderer = "pdfium",
) -> list[Page]:
    """Render selected pages sequentially from one PDF document."""
    if renderer == "pymupdf":
        return _render_pdf_pages_pymupdf(pdf_bytes, page_indices, dpi, max_width_or_height)
    return _render_pdf_pages_pdfium(pdf_bytes, page_indices, dpi, max_width_or_height)


def first_n_page_indices(page_count: int, max_pages: int | None) -> list[int]:
    """Return zero-based page indices capped by ``max_pages`` when provided."""
    if max_pages is not None and max_pages > 0:
        page_count = min(page_count, int(max_pages))
    return list(range(page_count))


def _pdfium_module() -> Any:
    try:
        return importlib.import_module("pypdfium2")
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency error path.
        raise RuntimeError("pypdfium2 is required for the default PDF renderer") from exc


def _pymupdf_module() -> Any:
    try:
        return importlib.import_module("fitz")
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency error path.
        raise RuntimeError(
            "PyMuPDF is optional and AGPL-licensed. Install the optional PyMuPDF extra and set "
            "pdf_renderer='pymupdf' only if this fits your licensing requirements."
        ) from exc


def _count_pdf_pages_pdfium(pdf_bytes: bytes) -> int:
    pdfium = _pdfium_module()
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        return int(len(pdf))
    finally:
        pdf.close()


def _render_pdf_pages_pdfium(
    pdf_bytes: bytes,
    page_indices: list[int],
    dpi: int,
    max_width_or_height: int,
) -> list[Page]:
    pdfium = _pdfium_module()
    pdf = pdfium.PdfDocument(pdf_bytes)
    pages: list[Page] = []
    try:
        for page_index in page_indices:
            page = pdf[page_index]
            try:
                width_pt, height_pt = page.get_size()
                scale = dpi / 72.0
                long_side_pt = max(float(width_pt), float(height_pt))
                if long_side_pt * scale > max_width_or_height:
                    scale = max_width_or_height / long_side_pt
                bitmap = page.render(scale=scale)
                try:
                    image = bitmap.to_pil()
                    if image.mode != "RGB":
                        image = image.convert("RGB")
                    pages.append(Page(page_index=page_index, width=image.width, height=image.height, image=image))
                finally:
                    bitmap.close()
            finally:
                page.close()
    finally:
        pdf.close()
    return pages


def _count_pdf_pages_pymupdf(pdf_bytes: bytes) -> int:
    fitz = _pymupdf_module()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return int(doc.page_count)
    finally:
        doc.close()


def _render_pdf_pages_pymupdf(
    pdf_bytes: bytes,
    page_indices: list[int],
    dpi: int,
    max_width_or_height: int,
) -> list[Page]:
    fitz = _pymupdf_module()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        pages: list[Page] = []
        for page_index in page_indices:
            page = doc.load_page(page_index)
            scale = dpi / 72.0
            rect = page.rect
            long_side_pt = max(rect.width, rect.height)
            if long_side_pt * scale > max_width_or_height:
                scale = max_width_or_height / long_side_pt
            mat = fitz.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            pages.append(Page(page_index=page_index, width=pix.width, height=pix.height, image=image))
        return pages
    finally:
        doc.close()
