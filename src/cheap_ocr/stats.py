"""Compact stats helpers for Modal OCR outputs."""

import traceback
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, cast

from .types import DocumentInput, OutputPaths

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


def float_or_none(value: Any) -> float | None:
    """Coerce a value to float when possible."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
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


def aggregate_region_stats(result: Mapping[str, Any]) -> dict[str, Any]:
    """Aggregate compact region counts from a document result."""
    json_result = result.get("json_result")
    regions = list(iter_regions(json_result))
    labels = Counter(str(region.get("label", "unknown")) for region in regions)
    return {
        "detected": int_or_none(result.get("region_count")) or len(regions),
        "ocr": int_or_none(result.get("ocr_region_count")) or 0,
        "skipped": int_or_none(result.get("skipped_region_count")) or 0,
        "by_label": dict(sorted(labels.items())),
    }


def token_stats(result: Mapping[str, Any]) -> dict[str, int | str | None]:
    """Return compact token totals from a document result."""
    tokens = result.get("tokens")
    if not isinstance(tokens, dict):
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None, "source": "not_collected"}
    token_mapping = cast(Mapping[str, Any], tokens)
    return {
        "input_tokens": int_or_none(token_mapping.get("input_tokens")),
        "output_tokens": int_or_none(token_mapping.get("output_tokens")),
        "total_tokens": int_or_none(token_mapping.get("total_tokens")),
        "source": str(token_mapping.get("source") or "result"),
    }


def build_success_stats(
    *,
    document: DocumentInput,
    output_paths: OutputPaths,
    result: Mapping[str, Any],
    write_seconds: float,
    total_seconds: float,
) -> dict[str, Any]:
    """Build compact per-document success stats."""
    timings = _mapping(result.get("timings"))
    page_count = int_or_none(result.get("page_count")) or 0
    return {
        "input_id": document.input_id,
        "status": "succeeded",
        "input": document.to_dict(),
        "output": output_paths.to_dict(),
        "pages": {"processed": page_count},
        "regions": aggregate_region_stats(result),
        "tokens": token_stats(result),
        "durations_seconds": {
            "render": float_or_none(timings.get("render_seconds")),
            "layout": float_or_none(timings.get("layout_seconds")),
            "prepare": float_or_none(timings.get("prepare_seconds")),
            "ocr": float_or_none(timings.get("ocr_seconds")),
            "format": float_or_none(timings.get("format_seconds")),
            "write": write_seconds,
            "total": total_seconds,
        },
        "created_at": utc_now_iso(),
    }


def build_skipped_stats(document: DocumentInput, output_paths: OutputPaths) -> dict[str, Any]:
    """Build compact skipped stats for an existing output."""
    return {
        "input_id": document.input_id,
        "status": "skipped",
        "skip_reason": "existing_stats_found",
        "input": document.to_dict(),
        "output": output_paths.to_dict(),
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
        "input": document.to_dict(),
        "output": output_paths.to_dict() if output_paths is not None else {},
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
        },
        "created_at": utc_now_iso(),
    }


def _mapping(value: Any) -> Mapping[str, Any]:
    return cast(Mapping[str, Any], value) if isinstance(value, dict) else {}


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
