"""Amazon S3 (and S3-compatible) storage adapter."""

import os
from typing import Any

from cheap_ocr.storage.fsspec import FsspecStorage


class S3Storage(FsspecStorage):
    """s3fs/fsspec-backed S3 storage.

    Targets AWS S3 by default. To use an S3-compatible endpoint, pass
    ``endpoint_url`` / ``region`` or set the ``CHEAP_OCR_S3_ENDPOINT_URL`` /
    ``CHEAP_OCR_S3_REGION`` environment variables.
    Credentials are read by s3fs from the standard ``AWS_ACCESS_KEY_ID`` /
    ``AWS_SECRET_ACCESS_KEY`` variables.
    """

    def __init__(self, endpoint_url: str | None = None, region: str | None = None) -> None:
        """Create an S3 backend, optionally targeting a custom endpoint/region."""
        super().__init__(storage_options=_s3_storage_options(endpoint_url, region))


def _s3_storage_options(endpoint_url: str | None, region: str | None) -> dict[str, Any]:
    """Build s3fs storage options from explicit args, falling back to the environment."""
    endpoint = endpoint_url or os.environ.get("CHEAP_OCR_S3_ENDPOINT_URL") or os.environ.get("AWS_ENDPOINT_URL_S3")
    region_name = region or os.environ.get("CHEAP_OCR_S3_REGION") or os.environ.get("AWS_REGION")
    client_kwargs: dict[str, Any] = {}
    if endpoint:
        client_kwargs["endpoint_url"] = endpoint
    if region_name:
        client_kwargs["region_name"] = region_name
    return {"client_kwargs": client_kwargs} if client_kwargs else {}
