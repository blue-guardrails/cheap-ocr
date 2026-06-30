"""Compact stats helpers for cheap-ocr outputs."""

import traceback
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any, cast

from cheap_ocr.core.models import DocumentInput, DocumentResult, OutputPaths, RecognizedRegion

PRIVATE_JSON_KEYS = frozenset({"_ocr_usage", "_ocr_latency_ms", "_ocr_status_code"})


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def int_or_none(value: Any) -> int | None:
    """Coerce a value to int when possible."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def iter_regions(json_result: Any) -> Iterable[Mapping[str, Any]]:
    """Yield region dictionaries from page-grouped layout JSON."""
    if not isinstance(json_result, list):
        return
    for page in cast(list[Any], json_result):
        if not isinstance(page, list):
            continue
        for region in cast(list[Any], page):
            if isinstance(region, dict):
                yield cast(Mapping[str, Any], region)


def sanitize_layout_json(value: Any) -> Any:
    """Remove private OCR metadata keys from a JSON-like object."""
    if isinstance(value, list):
        return [sanitize_layout_json(item) for item in cast(list[Any], value)]
    if isinstance(value, dict):
        mapping = cast(Mapping[str, Any], value)
        return {key: sanitize_layout_json(item) for key, item in mapping.items() if key not in PRIVATE_JSON_KEYS}
    return value


def aggregate_region_stats(result: DocumentResult) -> dict[str, Any]:
    """Aggregate compact region counts from a document result."""
    regions = list(iter_regions(result.json_result))
    labels = Counter(str(region.get("label", "unknown")) for region in regions)
    return {
        "detected": result.region_count or len(regions),
        "ocr": result.ocr_region_count,
        "skipped": result.skipped_region_count,
        "by_label": dict(sorted(labels.items())),
    }


def token_stats(result: DocumentResult) -> dict[str, int]:
    """Return compact token totals from a document result."""
    tokens = result.tokens
    return {
        "input_tokens": tokens.input_tokens,
        "output_tokens": tokens.output_tokens,
        "total_tokens": tokens.total_tokens,
    }


def aggregate_region_usage(regions: list[RecognizedRegion]) -> dict[str, int]:
    """Aggregate token usage across a document's recognized regions."""
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    for region in regions:
        usage = region.ocr_usage or {}
        input_tokens += usage.get("input_tokens", 0)
        output_tokens += usage.get("output_tokens", 0)
        total_tokens += usage.get("total_tokens", 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def build_success_stats(
    *,
    document: DocumentInput,
    output_paths: OutputPaths,
    result: DocumentResult,
    write_seconds: float,
    total_seconds: float,
) -> dict[str, Any]:
    """Build compact per-document success stats."""
    timings = result.timings
    return {
        "input_id": document.input_id,
        "status": "succeeded",
        "input": asdict(document),
        "output": asdict(output_paths),
        "pages": {"processed": result.page_count},
        "regions": aggregate_region_stats(result),
        "tokens": token_stats(result),
        "durations_seconds": {
            "wait": timings.wait_seconds,
            "read": timings.read_seconds,
            "render": timings.render_seconds,
            "render_queue": timings.render_queue_seconds,
            "render_exec": timings.render_exec_seconds,
            "layout": timings.layout_seconds,
            "layout_queue": timings.layout_queue_seconds,
            "layout_exec": timings.layout_exec_seconds,
            "prepare": timings.prepare_seconds,
            "ocr": timings.ocr_seconds,
            "format": timings.format_seconds,
            "write": write_seconds,
            "total": total_seconds,
        },
        "created_at": utc_now_iso(),
    }


def build_skipped_stats(document: DocumentInput, output_paths: OutputPaths) -> dict[str, Any]:
    """Build compact skipped stats for an already-complete output."""
    return {
        "input_id": document.input_id,
        "status": "skipped",
        "skip_reason": "existing_success_outputs_found",
        "input": asdict(document),
        "output": asdict(output_paths),
        "created_at": utc_now_iso(),
    }


def build_failed_stats(
    *,
    document: DocumentInput,
    output_paths: OutputPaths | None,
    phase: str,
    error: BaseException,
    total_seconds: float,
) -> dict[str, Any]:
    """Build compact per-document failure stats."""
    return {
        "input_id": document.input_id,
        "status": "failed",
        "input": asdict(document),
        "output": asdict(output_paths) if output_paths is not None else {},
        "error": {
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error),
            "traceback_preview": "".join(traceback.format_exception(error))[-2000:],
        },
        "durations_seconds": {"total": total_seconds},
        "created_at": utc_now_iso(),
    }


def build_run_summary(
    *,
    results: Sequence[Mapping[str, Any]],
    source: str,
    target: str,
    wall_seconds: float,
) -> dict[str, Any]:
    """Build a compact run-level summary."""
    documents_total = len(results)
    pages_processed = _sum_nested_int(results, "pages", "processed")
    regions_ocr = _sum_nested_int(results, "regions", "ocr")
    input_tokens = _sum_nested_int(results, "tokens", "input_tokens")
    output_tokens = _sum_nested_int(results, "tokens", "output_tokens")
    total_tokens = _sum_nested_int(results, "tokens", "total_tokens")
    return {
        "scope": "run",
        "status": "completed" if _status_count(results, "failed") == 0 else "completed_with_failures",
        "source": source,
        "target": target,
        "documents": {
            "total": documents_total,
            "succeeded": _status_count(results, "succeeded"),
            "failed": _status_count(results, "failed"),
            "skipped": _status_count(results, "skipped"),
        },
        "pages": {"processed": pages_processed},
        "regions": {"ocr": regions_ocr},
        "tokens": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        },
        "durations_seconds": {"wall": wall_seconds},
        "throughput": {
            "pages_per_second": pages_processed / wall_seconds if wall_seconds > 0 else None,
            "ocr_regions_per_second": regions_ocr / wall_seconds if wall_seconds > 0 else None,
            "input_tokens_per_second": input_tokens / wall_seconds if wall_seconds > 0 else None,
            "output_tokens_per_second": output_tokens / wall_seconds if wall_seconds > 0 else None,
            "total_tokens_per_second": total_tokens / wall_seconds if wall_seconds > 0 else None,
        },
        "created_at": utc_now_iso(),
    }


def add_processing_throughput(summary: dict[str, Any], processing_seconds: float | None) -> None:
    """Add worker-processing throughput beside end-to-end wall throughput."""
    if processing_seconds is None or processing_seconds <= 0:
        return
    raw_durations = summary.get("durations_seconds")
    if not isinstance(raw_durations, dict):
        raw_durations = {}
        summary["durations_seconds"] = raw_durations
    durations = cast(dict[str, Any], raw_durations)
    durations["processing_wall"] = processing_seconds
    wall = durations.get("wall")
    if isinstance(wall, int | float):
        durations["overhead"] = max(0.0, float(wall) - processing_seconds)

    raw_throughput = summary.get("throughput")
    if not isinstance(raw_throughput, dict):
        raw_throughput = {}
        summary["throughput"] = raw_throughput
    throughput = cast(dict[str, Any], raw_throughput)
    pages = _nested_int(summary, "pages", "processed")
    regions = _nested_int(summary, "regions", "ocr")
    input_tokens = _nested_int(summary, "tokens", "input_tokens")
    output_tokens = _nested_int(summary, "tokens", "output_tokens")
    total_tokens = _nested_int(summary, "tokens", "total_tokens")
    throughput["pages_per_second_processing"] = pages / processing_seconds if pages is not None else None
    throughput["ocr_regions_per_second_processing"] = regions / processing_seconds if regions is not None else None
    throughput["input_tokens_per_second_processing"] = (
        input_tokens / processing_seconds if input_tokens is not None else None
    )
    throughput["output_tokens_per_second_processing"] = (
        output_tokens / processing_seconds if output_tokens is not None else None
    )
    throughput["total_tokens_per_second_processing"] = (
        total_tokens / processing_seconds if total_tokens is not None else None
    )


def _status_count(results: Sequence[Mapping[str, Any]], status: str) -> int:
    return sum(1 for result in results if result.get("status") == status)


def _sum_nested_int(results: Sequence[Mapping[str, Any]], section: str, key: str) -> int:
    total = 0
    for result in results:
        raw_section = result.get(section)
        if not isinstance(raw_section, dict):
            continue
        section_mapping = cast(Mapping[str, Any], raw_section)
        total += int_or_none(section_mapping.get(key)) or 0
    return total


def _nested_int(mapping: Mapping[str, Any], section: str, key: str) -> int | None:
    raw_section = mapping.get(section)
    if not isinstance(raw_section, dict):
        return None
    return int_or_none(cast(Mapping[str, Any], raw_section).get(key))
