"""Storage protocol and helpers."""

from pathlib import PurePosixPath
from typing import Any, Protocol
from urllib.parse import urlparse

from cheap_ocr.core.models import DocumentInput


class Storage(Protocol):
    """Small storage interface used by provider-neutral workflows."""

    def list_pdfs(self, source: str) -> list[DocumentInput]:
        """List PDF inputs below ``source``."""
        ...

    def read_bytes(self, uri: str) -> bytes:
        """Read an object as bytes."""
        ...

    def write_bytes(self, uri: str, data: bytes) -> None:
        """Write raw bytes."""
        ...

    def list_files(self, prefix: str) -> list[str]:
        """List the URIs of all files below a prefix (recursively)."""
        ...

    def write_text(self, uri: str, content: str) -> None:
        """Write UTF-8 text."""
        ...

    def read_json(self, uri: str) -> Any:
        """Read a JSON payload."""
        ...

    def write_json(self, uri: str, payload: Any) -> None:
        """Write a JSON payload."""
        ...

    def exists(self, uri: str) -> bool:
        """Return whether a path exists."""
        ...

    def join(self, root: str, relative_path: str) -> str:
        """Join a storage root and relative path."""
        ...


def resolve_storage(uri: str) -> Storage:
    """Return a storage backend for a local path or cloud URI."""
    parsed = urlparse(str(uri))
    scheme = parsed.scheme.lower()
    if scheme in {"", "file"}:
        from cheap_ocr.storage.local import LocalStorage

        return LocalStorage()
    if scheme in {"az", "abfs", "abfss"}:
        from cheap_ocr.storage.azure import AzureStorage

        return AzureStorage()
    if scheme == "s3":
        from cheap_ocr.storage.s3 import S3Storage

        return S3Storage()
    if scheme in {"gs", "gcs"}:
        from cheap_ocr.storage.gcs import GcsStorage

        return GcsStorage()
    raise ValueError(f"Unsupported storage URI scheme: {scheme or 'local'}")


def normalize_relative_path(path: str) -> str:
    """Normalize a relative path for output path construction."""
    parts = [part for part in path.replace("\\", "/").strip("/").split("/") if part and part != "."]
    return str(PurePosixPath(*parts)) if parts else ""
