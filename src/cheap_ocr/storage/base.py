"""Storage protocol and helpers."""

from pathlib import PurePosixPath
from typing import Any, Protocol
from urllib.parse import urlparse

from ..config import OcrConfig
from ..stats import sanitize_layout_json
from ..types import DocumentInput, OutputPaths


class Storage(Protocol):
    """Small storage interface used by the local Modal controller."""

    def list_pdfs(self, source: str) -> list[DocumentInput]:
        """List PDF inputs below ``source``."""
        ...

    def read_bytes(self, uri: str) -> bytes:
        """Read an object as bytes."""
        ...

    def write_text(self, uri: str, content: str) -> None:
        """Write UTF-8 text."""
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
        from .local import LocalStorage

        return LocalStorage()
    if scheme in {"az", "abfs", "abfss"}:
        from .azure import AzureStorage

        return AzureStorage()
    if scheme == "s3":
        from .s3 import S3Storage

        return S3Storage()
    if scheme in {"gs", "gcs"}:
        from .gcs import GcsStorage

        return GcsStorage()
    raise ValueError(f"Unsupported storage URI scheme: {scheme or 'local'}")


def output_paths_for_document(target: str, document: DocumentInput, config: OcrConfig) -> OutputPaths:
    """Build output paths for one document under a target root."""
    storage = resolve_storage(target)
    stem = document.output_stem
    markdown = storage.join(target, f"{stem}.md") if config.output_markdown else None
    layout_json = storage.join(target, f"{stem}.json") if config.output_json else None
    stats = storage.join(target, f"{stem}.stats.json")
    return OutputPaths(markdown=markdown, json=layout_json, stats=stats)


def write_result_outputs(
    *,
    target: str,
    document: DocumentInput,
    result: dict[str, Any],
    stats: dict[str, Any],
    config: OcrConfig,
) -> OutputPaths:
    """Write Markdown, JSON, and stats outputs for one successful document."""
    storage = resolve_storage(target)
    paths = output_paths_for_document(target, document, config)

    if paths.markdown is not None:
        markdown = result.get("markdown_result")
        storage.write_text(paths.markdown, markdown if isinstance(markdown, str) else "")

    if paths.json is not None:
        storage.write_json(paths.json, sanitize_layout_json(result.get("json_result")))

    storage.write_json(paths.stats, stats)
    return paths


def normalize_relative_path(path: str) -> str:
    """Normalize a relative path for output path construction."""
    parts = [part for part in path.replace("\\", "/").strip("/").split("/") if part and part != "."]
    return str(PurePosixPath(*parts)) if parts else ""
