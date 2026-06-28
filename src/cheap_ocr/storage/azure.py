"""Azure Blob storage adapter."""

import json
import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any, BinaryIO, cast
from urllib.parse import urlparse

from .base import normalize_relative_path
from .fsspec import FsspecStorage


class AzureStorage(FsspecStorage):
    """ADLFS/fsspec-backed Azure Blob storage for SDK source/target URIs."""


class AzureBlobStorage:
    """ADLFS-backed Azure Blob helper used by preprocessing utilities."""

    def __init__(self, fs: Any):
        """Initialize the storage connection."""
        self.fs = fs

    @classmethod
    def from_env(cls) -> "AzureBlobStorage":
        """Create an ADLFS Azure Blob filesystem from SAS environment variables."""
        try:
            import adlfs
        except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency path.
            raise RuntimeError("Azure storage requires the optional Azure dependencies") from exc

        connection_string = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        if connection_string:
            return cls(fs=cast(Any, adlfs).AzureBlobFileSystem(connection_string=connection_string))

        account_name = os.environ.get("AZURE_STORAGE_ACCOUNT_NAME") or _account_name_from_url(
            os.environ.get("AZURE_STORAGE_ACCOUNT_URL")
        )
        sas_token = os.environ.get("AZURE_STORAGE_SAS_TOKEN") or os.environ.get("AZURE_SAS_TOKEN")
        if account_name and sas_token:
            return cls(
                fs=cast(Any, adlfs).AzureBlobFileSystem(
                    account_name=account_name,
                    sas_token=sas_token.lstrip("?"),
                    assume_container_exists=True,
                )
            )

        raise RuntimeError(
            "Missing Azure Blob SAS credentials. Set AZURE_STORAGE_ACCOUNT_NAME and "
            "AZURE_STORAGE_SAS_TOKEN, or set a SAS AZURE_STORAGE_CONNECTION_STRING."
        )

    @contextmanager
    def open(self, path: str, mode: str) -> Generator[BinaryIO]:
        """Open an ADLFS path in binary mode."""
        handle = self.fs.open(normalize_relative_path(path), mode)
        try:
            yield cast(BinaryIO, handle)
        finally:
            handle.close()

    def exists(self, path: str) -> bool:
        """Return whether a blob exists."""
        return bool(self.fs.exists(normalize_relative_path(path)))

    def read_bytes(self, path: str) -> bytes:
        """Read a blob as bytes."""
        with self.open(path, "rb") as handle:
            return handle.read()

    def write_bytes(self, path: str, payload: bytes) -> None:
        """Write bytes to a blob."""
        with self.open(path, "wb") as handle:
            handle.write(payload)

    def write_json(self, path: str, payload: Any) -> None:
        """Write a JSON payload to a blob."""
        self.write_bytes(path, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))

    def info(self, path: str) -> Mapping[str, Any]:
        """Return blob metadata from ADLFS."""
        return cast(Mapping[str, Any], self.fs.info(normalize_relative_path(path)))


def _account_name_from_url(value: str | None) -> str | None:
    if not value:
        return None
    host = urlparse(value).netloc or value
    for suffix in (".blob.core.windows.net", ".dfs.core.windows.net"):
        if host.endswith(suffix):
            return host[: -len(suffix)]
    return host.split(".", 1)[0] if host else None
