"""Google Cloud Storage adapter."""

from .fsspec import FsspecStorage


class GcsStorage(FsspecStorage):
    """gcsfs/fsspec-backed Google Cloud Storage."""
