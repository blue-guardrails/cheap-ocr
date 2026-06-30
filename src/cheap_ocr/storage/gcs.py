"""Google Cloud Storage adapter."""

from cheap_ocr.storage.fsspec import FsspecStorage


class GcsStorage(FsspecStorage):
    """gcsfs/fsspec-backed Google Cloud Storage."""
