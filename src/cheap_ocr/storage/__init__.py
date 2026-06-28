"""Storage backends for source PDFs and OCR outputs."""

from .base import Storage, output_paths_for_document, resolve_storage, write_result_outputs
from .local import LocalStorage

__all__ = [
    "LocalStorage",
    "Storage",
    "output_paths_for_document",
    "resolve_storage",
    "write_result_outputs",
]
