# pyright: reportAttributeAccessIssue=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false
"""fsspec-backed cloud storage backend."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from pathlib import PurePosixPath
from typing import Any, cast
from urllib.parse import urlparse

from cheap_ocr.core.models import DocumentInput
from cheap_ocr.storage.base import normalize_relative_path


class FsspecStorage:
    """Storage backend for fsspec-compatible cloud URIs."""

    def __init__(self, storage_options: dict[str, Any] | None = None) -> None:
        """Create a backend, optionally passing fsspec storage options.

        ``storage_options`` is forwarded to the underlying filesystem (e.g. a
        custom S3-compatible ``endpoint_url``).
        """
        self._storage_options: dict[str, Any] = dict(storage_options or {})

    def _fs(self, uri: str) -> tuple[Any, str]:
        """Resolve a URI to an (filesystem, path) pair using this backend's options."""
        return _url_to_fs(uri, self._storage_options)

    def list_pdfs(self, source: str) -> list[DocumentInput]:
        """List PDF objects below an fsspec URI."""
        fs, root_path = self._fs(source)
        root_path = root_path.rstrip("/")
        if source.lower().endswith(".pdf"):
            if fs.exists(root_path):
                candidates = {root_path: _metadata(fs, root_path)}
            else:
                candidates = {}
            base = str(PurePosixPath(root_path).parent)
        else:
            candidates = _find_pdf_details(fs, root_path)
            base = root_path

        documents: list[DocumentInput] = []
        for path, metadata in sorted(candidates.items()):
            relative = _relative_cloud_path(path, base)
            uri = _full_uri(source, path)
            documents.append(
                DocumentInput(
                    uri=uri,
                    relative_path=relative,
                    input_id=_input_id(uri),
                    metadata=metadata,
                )
            )
        return documents

    def read_bytes(self, uri: str) -> bytes:
        """Read a cloud object as bytes."""
        fs, path = self._fs(uri)
        with fs.open(path, "rb") as handle:
            return cast(bytes, handle.read())

    def write_bytes(self, uri: str, data: bytes) -> None:
        """Write raw bytes to a cloud object.

        No directory is pre-created: object stores have no real directories, and
        some S3-compatible backends reject bucket/prefix creation.
        """
        fs, path = self._fs(uri)
        with fs.open(path, "wb") as handle:
            handle.write(data)

    def list_files(self, prefix: str) -> list[str]:
        """List the URIs of all objects below a cloud prefix (recursively)."""
        fs, root_path = self._fs(prefix)
        root_path = root_path.rstrip("/")
        try:
            if fs.isfile(root_path):
                paths = [root_path]
            else:
                paths = [str(path) for path in fs.find(root_path)]
        except FileNotFoundError:
            paths = []
        return sorted(_full_uri(prefix, path) for path in paths)

    def write_text(self, uri: str, content: str) -> None:
        """Write UTF-8 text to a cloud object."""
        fs, path = self._fs(uri)
        parent = str(PurePosixPath(path).parent)
        if parent and parent != ".":
            fs.makedirs(parent, exist_ok=True)
        with fs.open(path, "wb") as handle:
            handle.write(content.encode("utf-8"))

    def read_json(self, uri: str) -> Any:
        """Read a JSON payload from a cloud object."""
        return json.loads(self.read_bytes(uri).decode("utf-8"))

    def write_json(self, uri: str, payload: Any) -> None:
        """Write a JSON payload to a cloud object."""
        self.write_text(uri, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    def exists(self, uri: str) -> bool:
        """Return whether a cloud object exists."""
        fs, path = self._fs(uri)
        return bool(fs.exists(path))

    def join(self, root: str, relative_path: str) -> str:
        """Join a cloud root URI and relative path."""
        return f"{root.rstrip('/')}/{normalize_relative_path(relative_path)}"


def _find_pdf_details(fs: Any, root_path: str) -> dict[str, dict[str, Any]]:
    """Return PDF paths with metadata, preferring one detailed listing call."""
    try:
        details = fs.find(root_path, detail=True)
    except TypeError:
        details = None
    except FileNotFoundError:
        return {}
    if isinstance(details, dict):
        result: dict[str, dict[str, Any]] = {}
        for raw_path, raw_info in details.items():
            path = str(raw_path)
            if not path.lower().endswith(".pdf"):
                continue
            result[path] = _json_safe_metadata(raw_info) if isinstance(raw_info, dict) else {"path": path}
        return result

    try:
        paths = fs.find(root_path)
    except FileNotFoundError:
        return {}
    return {str(path): _metadata(fs, str(path)) for path in paths if str(path).lower().endswith(".pdf")}


def _url_to_fs(uri: str, storage_options: dict[str, Any] | None = None) -> tuple[Any, str]:
    try:
        import fsspec
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency error path.
        raise RuntimeError("Cloud storage requires fsspec and the provider-specific optional extra") from exc
    fs, path = fsspec.core.url_to_fs(uri, **(storage_options or {}))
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


def _json_safe_metadata(value: Mapping[Any, Any]) -> dict[str, Any]:
    """Return JSON-serializable object metadata for stats output."""
    return {str(key): _json_safe_value(item) for key, item in value.items()}


def _json_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes(value).hex()
    if isinstance(value, Mapping):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_json_safe_value(item) for item in value]
    return str(value)


def _metadata(fs: Any, path: str) -> dict[str, Any]:
    try:
        info = fs.info(path)
    except Exception:
        return {"path": path}
    return _json_safe_metadata(info) if isinstance(info, dict) else {"path": path}
