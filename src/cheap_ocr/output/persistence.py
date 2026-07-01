"""Provider-neutral output path, idempotency, and persistence helpers."""

import json
import logging
from typing import Any, cast

from cheap_ocr.config import OcrConfig
from cheap_ocr.core.models import DocumentInput, OutputPaths, ProcessedDoc
from cheap_ocr.output.stats import public_stats, sanitize_layout_json
from cheap_ocr.storage.base import Storage, normalize_relative_path

logger = logging.getLogger(__name__)


def output_paths_for_document(
    storage: Storage,
    target: str,
    document: DocumentInput,
    config: OcrConfig,
) -> OutputPaths:
    """Return the expected output paths for one document."""
    return output_paths_for_stem(storage, target, document.output_stem, config)


def output_paths_for_stem(storage: Storage, target: str, output_stem: str, config: OcrConfig) -> OutputPaths:
    """Return output paths below one directory named after the document stem."""
    document_dir = storage.join(target, normalize_relative_path(output_stem) or "document")
    markdown = storage.join(document_dir, "content.md") if config.output_markdown else None
    layout_json = storage.join(document_dir, "layout.json") if config.output_json else None
    stats = storage.join(document_dir, "stats.json")
    return OutputPaths(markdown=markdown, json=layout_json, stats=stats)


def is_document_complete(storage: Storage, output_paths: OutputPaths, config: OcrConfig) -> bool:
    """Return whether a document has a successful, complete output set.

    The per-document stats file is the completion marker, but it only counts as
    complete when it is readable, has ``status == "succeeded"``, and all enabled
    user-facing output files are present. Failed or corrupt stats are intentionally
    treated as incomplete so resumable runs retry them by default.
    """
    stats = _read_stats(storage, output_paths.stats)
    if stats.get("status") != "succeeded":
        return False
    if config.output_markdown and output_paths.markdown is not None and not storage.exists(output_paths.markdown):
        return False
    if config.output_json and output_paths.json is not None and not storage.exists(output_paths.json):
        return False
    return True


def write_outputs(storage: Storage, processed: ProcessedDoc, config: OcrConfig, *, write_stats: bool = True) -> None:
    """Persist one processed document, writing stats last as the completion marker."""
    paths = processed.output_paths
    result = processed.result
    if result is not None:
        if paths.markdown is not None and config.output_markdown:
            storage.write_text(paths.markdown, result.markdown_result)
        if paths.json is not None and config.output_json:
            storage.write_json(paths.json, sanitize_layout_json(result.json_result))
    if write_stats:
        storage.write_json(paths.stats, processed.stats)


def document_payload(processed: ProcessedDoc) -> dict[str, Any]:
    """Return a transport-friendly payload for a processed document."""
    result = processed.result
    return {
        "relative_path": processed.document.relative_path,
        "output_stem": processed.document.output_stem,
        "markdown": result.markdown_result if result is not None else "",
        "json": sanitize_layout_json(result.json_result if result is not None else []),
        "stats": public_stats(processed.stats),
    }


def _read_stats(storage: Storage, uri: str) -> dict[str, Any]:
    if not storage.exists(uri):
        return {}
    try:
        raw = storage.read_json(uri)
    except AttributeError:
        try:
            raw = json.loads(storage.read_bytes(uri).decode("utf-8"))
        except Exception as exc:
            logger.warning("document_stats_unreadable uri=%s error=%s: %s", uri, type(exc).__name__, exc)
            return {}
    except Exception as exc:
        logger.warning("document_stats_unreadable uri=%s error=%s: %s", uri, type(exc).__name__, exc)
        return {}
    if isinstance(raw, dict):
        return cast(dict[str, Any], raw)
    return {}
