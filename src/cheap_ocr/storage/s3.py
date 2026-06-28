"""Amazon S3 storage adapter."""

from .fsspec import FsspecStorage


class S3Storage(FsspecStorage):
    """s3fs/fsspec-backed S3 storage."""
