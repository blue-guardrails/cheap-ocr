# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false
"""fsspec-backed cloud storage backend."""

import hashlib
import json
from pathlib import PurePosixPath
from typing import Any, cast
from urllib.parse import urlparse

from ..types import DocumentInput
from .base import normalize_relative_path


class FsspecStorage:
    """Storage backend for fsspec-compatible cloud URIs."""

    def list_pdfs(self, source: str) -> list[DocumentInput]:
        """List PDF objects below an fsspec URI."""
        fs, root_path = _url_to_fs(source)
        root_path = root_path.rstrip("/")
        if source.lower().endswith(".pdf"):
            candidates = [root_path] if fs.exists(root_path) else []
            base = str(PurePosixPath(root_path).parent)
        else:
            candidates = sorted(str(path) for path in fs.find(root_path) if str(path).lower().endswith(".pdf"))
            base = root_path

        documents: list[DocumentInput] = []
        for path in candidates:
            relative = _relative_cloud_path(path, base)
            uri = _full_uri(source, path)
            documents.append(
                DocumentInput(
                    uri=uri,
                    relative_path=relative,
                    input_id=_input_id(uri),
                    metadata=_metadata(fs, path),
                )
            )
        return documents

    def read_bytes(self, uri: str) -> bytes:
        """Read a cloud object as bytes."""
        fs, path = _url_to_fs(uri)
        with fs.open(path, "rb") as handle:
            return cast(bytes, handle.read())

    def write_text(self, uri: str, content: str) -> None:
        """Write UTF-8 text to a cloud object."""
        fs, path = _url_to_fs(uri)
        parent = str(PurePosixPath(path).parent)
        if parent and parent != ".":
            fs.makedirs(parent, exist_ok=True)
        with fs.open(path, "wb") as handle:
            handle.write(content.encode("utf-8"))

    def write_json(self, uri: str, payload: Any) -> None:
        """Write a JSON payload to a cloud object."""
        self.write_text(uri, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    def exists(self, uri: str) -> bool:
        """Return whether a cloud object exists."""
        fs, path = _url_to_fs(uri)
        return bool(fs.exists(path))

    def join(self, root: str, relative_path: str) -> str:
        """Join a cloud root URI and relative path."""
        return f"{root.rstrip('/')}/{normalize_relative_path(relative_path)}"


def _url_to_fs(uri: str) -> tuple[Any, str]:
    try:
        import fsspec
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency error path.
        raise RuntimeError("Cloud storage requires fsspec and the provider-specific optional extra") from exc
    fs, path = fsspec.core.url_to_fs(uri)
    return fs, str(path)


def _full_uri(source_uri: str, path: str) -> str:
    parsed = urlparse(source_uri)
    scheme = parsed.scheme
    if scheme == "gcs":
        scheme = "gs"
    return f"{scheme}://{path.lstrip('/')}"


def _relative_cloud_path(path: str, base: str) -> str:
    path = path.strip("/")
    base = base.strip("/")
    if base and path.startswith(f"{base}/"):
        return normalize_relative_path(path[len(base) + 1 :])
    return normalize_relative_path(PurePosixPath(path).name)


def _input_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _metadata(fs: Any, path: str) -> dict[str, Any]:
    try:
        info = fs.info(path)
    except Exception:
        return {"path": path}
    return dict(info) if isinstance(info, dict) else {"path": path}
