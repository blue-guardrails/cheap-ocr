"""Storage backends for source PDFs and OCR outputs."""

from cheap_ocr.storage.base import Storage, resolve_storage
from cheap_ocr.storage.local import LocalStorage

__all__ = [
    "LocalStorage",
    "Storage",
    "resolve_storage",
]
