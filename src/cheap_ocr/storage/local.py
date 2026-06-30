"""Local filesystem storage backend."""

import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from cheap_ocr.core.models import DocumentInput
from cheap_ocr.storage.base import normalize_relative_path


class LocalStorage:
    """Storage backend for local folders and files."""

    def list_pdfs(self, source: str) -> list[DocumentInput]:
        """List PDF files below a local source path."""
        root = _local_path(source)
        if root.is_file():
            candidates = [root] if root.suffix.lower() == ".pdf" else []
            base = root.parent
        else:
            candidates = sorted(path for path in root.rglob("*.pdf") if path.is_file()) if root.exists() else []
            base = root

        documents: list[DocumentInput] = []
        for path in candidates:
            relative = normalize_relative_path(str(path.relative_to(base)))
            documents.append(
                DocumentInput(
                    uri=str(path),
                    relative_path=relative,
                    input_id=_input_id(str(path.resolve())),
                    metadata=_metadata(path),
                )
            )
        return documents

    def read_bytes(self, uri: str) -> bytes:
        """Read a local file as bytes."""
        return _local_path(uri).read_bytes()

    def write_bytes(self, uri: str, data: bytes) -> None:
        """Write raw bytes to a local file."""
        path = _local_path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def list_files(self, prefix: str) -> list[str]:
        """List all files below a local prefix (recursively)."""
        root = _local_path(prefix)
        if root.is_file():
            return [str(root)]
        if not root.exists():
            return []
        return sorted(str(path) for path in root.rglob("*") if path.is_file())

    def write_text(self, uri: str, content: str) -> None:
        """Write UTF-8 text to a local file."""
        path = _local_path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def read_json(self, uri: str) -> Any:
        """Read a JSON payload from a local file."""
        return json.loads(self.read_bytes(uri).decode("utf-8"))

    def write_json(self, uri: str, payload: Any) -> None:
        """Write a JSON payload to a local file."""
        self.write_text(uri, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    def exists(self, uri: str) -> bool:
        """Return whether a local path exists."""
        return _local_path(uri).exists()

    def join(self, root: str, relative_path: str) -> str:
        """Join a local root and relative path."""
        return str(_local_path(root) / normalize_relative_path(relative_path))


def _local_path(uri: str) -> Path:
    parsed = urlparse(str(uri))
    if parsed.scheme == "file":
        return Path(unquote(parsed.path)).expanduser()
    return Path(str(uri)).expanduser()


def _input_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _metadata(path: Path) -> dict[str, int | float | str]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "modified_time": stat.st_mtime,
    }
