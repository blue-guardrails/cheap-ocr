"""Batch planning and idempotency helpers for resumable OCR runs."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, cast

from cheap_ocr.config import OcrConfig
from cheap_ocr.core.models import DocumentInput, OutputPaths
from cheap_ocr.output.persistence import output_paths_for_document
from cheap_ocr.storage.base import Storage


@dataclass(frozen=True, slots=True)
class BatchPolicy:
    """Controls how many PDFs are sent to one GPU worker call."""

    max_docs: int = 64
    max_bytes: int = 512 * 1024 * 1024
    max_pages: int | None = None
    retries: int = 3
    retry_backoff_seconds: float = 10.0


@dataclass(frozen=True, slots=True)
class DocumentBatch:
    """A resumable unit of work for one Modal GPU call."""

    batch_id: str
    documents: list[DocumentInput]
    bytes_estimate: int | None = None
    pages_estimate: int | None = None


_SIZE_METADATA_KEYS = (
    "size_bytes",
    "size",
    "Size",
    "ContentLength",
    "content_length",
    "Content-Length",
)
_PAGE_METADATA_KEYS = ("pages", "page_count", "pdf_pages")


def active_documents(
    target_storage: Storage,
    target: str,
    documents: list[DocumentInput],
    config: OcrConfig,
    limit: int | None,
) -> list[DocumentInput]:
    """Return incomplete documents, applying ``limit`` after completion checks."""
    return select_active_documents(target_storage, target, documents, config, limit)[0]


def document_counts(
    target_storage: Storage,
    target: str,
    documents: list[DocumentInput],
    config: OcrConfig,
    limit: int | None,
) -> dict[str, int]:
    """Count total/completed/active documents for startup logging."""
    return select_active_documents(target_storage, target, documents, config, limit)[1]


def select_active_documents(
    target_storage: Storage,
    target: str,
    documents: list[DocumentInput],
    config: OcrConfig,
    limit: int | None,
) -> tuple[list[DocumentInput], dict[str, int]]:
    """Return incomplete docs and counts using one target listing.

    For cloud storage this avoids multiple ``exists`` calls per document. The
    target prefix is listed once, then candidate stats files are read in a small
    thread pool only when all enabled output files are present.
    """
    max_active = None if limit is None else max(0, int(limit))
    if config.overwrite:
        active = documents if max_active is None else documents[:max_active]
        return active, _counts(total=len(documents), completed=0, pending=len(documents), limit=limit)

    existing_files = set(target_storage.list_files(target))
    if not existing_files:
        active = documents if max_active is None else documents[:max_active]
        return active, _counts(total=len(documents), completed=0, pending=len(documents), limit=limit)

    candidates: list[tuple[str, OutputPaths]] = []
    for document in documents:
        paths = output_paths_for_document(target_storage, target, document, config)
        if _output_files_present(existing_files, paths, config):
            candidates.append((document.input_id, paths))

    completed_ids = _read_successful_stats(target_storage, candidates)
    active: list[DocumentInput] = []
    completed = 0
    pending = 0
    for document in documents:
        if document.input_id in completed_ids:
            completed += 1
            continue
        pending += 1
        if max_active is None or len(active) < max_active:
            active.append(document)
    return active, _counts(total=len(documents), completed=completed, pending=pending, limit=limit)


def _counts(*, total: int, completed: int, pending: int, limit: int | None) -> dict[str, int]:
    active = pending if limit is None else min(pending, max(0, int(limit)))
    return {
        "total_documents": total,
        "pending_documents": active,
        "completed_documents": completed,
        "remaining_pending_documents": max(0, pending - active),
    }


def _output_files_present(existing_files: set[str], paths: OutputPaths, config: OcrConfig) -> bool:
    if paths.stats not in existing_files:
        return False
    if config.output_markdown and paths.markdown is not None and paths.markdown not in existing_files:
        return False
    if config.output_json and paths.json is not None and paths.json not in existing_files:
        return False
    return True


def _read_successful_stats(storage: Storage, candidates: list[tuple[str, OutputPaths]]) -> set[str]:
    if not candidates:
        return set()
    workers = max(1, int(os.environ.get("CHEAP_OCR_STORAGE_CHECK_WORKERS", "64")))

    def read_one(item: tuple[str, OutputPaths]) -> str | None:
        input_id, paths = item
        try:
            stats = storage.read_json(paths.stats)
        except Exception:
            return None
        if isinstance(stats, dict):
            stats_mapping = cast(Mapping[str, Any], stats)
            if stats_mapping.get("status") == "succeeded":
                return input_id
        return None

    completed: set[str] = set()
    with ThreadPoolExecutor(max_workers=min(workers, len(candidates))) as executor:
        for input_id in executor.map(read_one, candidates):
            if input_id is not None:
                completed.add(input_id)
    return completed


def plan_document_batches(documents: list[DocumentInput], policy: BatchPolicy) -> list[DocumentBatch]:
    """Pack documents into deterministic batches using metadata size/page hints."""
    max_docs = max(1, int(policy.max_docs))
    max_bytes = max(1, int(policy.max_bytes))
    max_pages = int(policy.max_pages) if policy.max_pages is not None and policy.max_pages > 0 else None

    batches: list[DocumentBatch] = []
    current: list[DocumentInput] = []
    current_bytes = 0
    current_pages = 0
    has_size = False
    has_pages = False

    def flush() -> None:
        nonlocal current, current_bytes, current_pages, has_size, has_pages
        if not current:
            return
        batch_index = len(batches) + 1
        batches.append(
            DocumentBatch(
                batch_id=_batch_id(batch_index, current),
                documents=list(current),
                bytes_estimate=current_bytes if has_size else None,
                pages_estimate=current_pages if has_pages else None,
            )
        )
        current = []
        current_bytes = 0
        current_pages = 0
        has_size = False
        has_pages = False

    for document in documents:
        size = document_size_bytes(document)
        pages = document_page_count(document)
        next_bytes = current_bytes + (size or 0)
        next_pages = current_pages + (pages or 0)
        would_exceed = bool(current) and (
            len(current) >= max_docs
            or (size is not None and next_bytes > max_bytes)
            or (max_pages is not None and pages is not None and next_pages > max_pages)
        )
        if would_exceed:
            flush()
        current.append(document)
        if size is not None:
            current_bytes += size
            has_size = True
        if pages is not None:
            current_pages += pages
            has_pages = True

    flush()
    return batches


def document_size_bytes(document: DocumentInput) -> int | None:
    """Return object/file size from known storage metadata keys, if present."""
    return _metadata_int(document.metadata, _SIZE_METADATA_KEYS)


def document_page_count(document: DocumentInput) -> int | None:
    """Return page count from metadata, if present."""
    return _metadata_int(document.metadata, _PAGE_METADATA_KEYS)


def _metadata_int(metadata: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        raw = metadata.get(key)
        if isinstance(raw, bool) or raw is None:
            continue
        if isinstance(raw, int):
            return raw if raw >= 0 else None
        if isinstance(raw, float):
            value = int(raw)
            return value if value >= 0 else None
        if isinstance(raw, str):
            try:
                value = int(raw)
            except ValueError:
                continue
            return value if value >= 0 else None
    return None


def _batch_id(index: int, documents: list[DocumentInput]) -> str:
    digest = hashlib.sha1("\n".join(document.input_id for document in documents).encode("utf-8")).hexdigest()[:12]
    return f"batch-{index:05d}-{digest}"
