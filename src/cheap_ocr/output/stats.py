"""Compact stats helpers for cheap-ocr outputs."""

import traceback
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any, cast

from cheap_ocr.core.models import DocumentInput, DocumentResult, OutputPaths, RecognizedRegion

PRIVATE_JSON_KEYS = frozenset({"_ocr_usage", "_ocr_latency_ms", "_ocr_status_code"})
PHASE_SPANS_KEY = "_phase_spans"
DETAIL_PHASE_KEYS = (
    "wait",
    "read",
    "render",
    "render_queue",
    "render_exec",
    "layout",
    "layout_queue",
    "layout_exec",
    "crop",
    "prepare",
    "ocr",
    "format",
    "write",
    "total",
)
EFFORT_PHASE_KEYS = ("read", "render", "layout", "crop", "ocr", "format", "write")
WALL_ATTRIBUTION_PHASE_KEYS = EFFORT_PHASE_KEYS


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
            "crop": timings.prepare_seconds,
            # Backward-compatible alias for older consumers; batch summaries use "crop".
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


def add_write_duration(stats: dict[str, Any], write_seconds: float) -> None:
    """Add output-write timing to a per-document stats object in-place."""
    raw_durations = stats.get("durations_seconds")
    if not isinstance(raw_durations, dict):
        return
    durations = cast(dict[str, Any], raw_durations)
    previous = durations.get("write")
    previous_write = float(previous) if isinstance(previous, int | float) else 0.0
    durations["write"] = previous_write + write_seconds
    total = durations.get("total")
    if isinstance(total, int | float):
        durations["total"] = float(total) + write_seconds


def public_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    """Return per-document stats without private in-memory instrumentation keys."""
    return {key: item for key, item in stats.items() if not key.startswith("_")}


def aggregate_phase_seconds(results: Sequence[Mapping[str, Any]], wall_seconds: float | None = None) -> dict[str, Any]:
    """Aggregate per-document timings into batch-level phase summaries.

    ``effort`` sums per-document phase durations, so parallel work can exceed the
    batch wall clock. ``wall_attribution`` uses private in-memory phase spans to
    apportion elapsed batch wall time across concurrently active phases; when
    multiple documents/phases overlap, each interval is split in proportion to
    active document counts per phase.
    """
    totals, counts = _document_phase_totals(results)
    means = {key: totals[key] / counts[key] for key in DETAIL_PHASE_KEYS if counts[key] > 0}
    effort = {key: _phase_total(totals, key) for key in EFFORT_PHASE_KEYS}
    wall_attribution = _phase_wall_attribution(results, wall_seconds)
    wall_denominator = wall_seconds if wall_seconds is not None and wall_seconds > 0 else sum(wall_attribution.values())
    return {
        "effort": effort,
        "effort_percent": _percent_map(effort, sum(effort.values())),
        "wall_attribution": wall_attribution,
        "wall_attribution_percent": _percent_map(wall_attribution, wall_denominator),
        "document_sum": totals,
        "document_mean": means,
        "counts": counts,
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


def _document_phase_totals(
    results: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, float], dict[str, int]]:
    totals: dict[str, float] = dict.fromkeys(DETAIL_PHASE_KEYS, 0.0)
    counts: dict[str, int] = dict.fromkeys(DETAIL_PHASE_KEYS, 0)
    for result in results:
        if result.get("status") != "succeeded":
            continue
        durations = result.get("durations_seconds")
        if not isinstance(durations, dict):
            continue
        duration_map = cast(Mapping[str, Any], durations)
        for key in DETAIL_PHASE_KEYS:
            value = _duration_value(duration_map, key)
            if value is None:
                continue
            totals[key] += value
            counts[key] += 1
    return totals, counts


def _duration_value(durations: Mapping[str, Any], key: str) -> float | None:
    raw = durations.get(key)
    if raw is None and key == "crop":
        raw = durations.get("prepare")
    if raw is None and key == "prepare":
        raw = durations.get("crop")
    if isinstance(raw, int | float):
        return float(raw)
    return None


def _phase_total(totals: Mapping[str, float], key: str) -> float:
    if key == "crop":
        return float(totals.get("crop", 0.0) or totals.get("prepare", 0.0))
    return float(totals.get(key, 0.0))


def _phase_wall_attribution(
    results: Sequence[Mapping[str, Any]], wall_seconds: float | None
) -> dict[str, float]:
    spans = _phase_spans(results, wall_seconds)
    attribution: dict[str, float] = dict.fromkeys(WALL_ATTRIBUTION_PHASE_KEYS, 0.0)
    if wall_seconds is not None and wall_seconds > 0:
        attribution["other"] = 0.0
    if not spans:
        if wall_seconds is not None and wall_seconds > 0:
            attribution["other"] = wall_seconds
        return attribution

    last = wall_seconds if wall_seconds is not None and wall_seconds > 0 else max(end for _, end, _ in spans)
    points = sorted({0.0, last, *(start for start, _, _ in spans), *(end for _, end, _ in spans)})
    for left, right in zip(points, points[1:], strict=False):
        if right <= left:
            continue
        midpoint = (left + right) / 2.0
        active: Counter[str] = Counter(phase for start, end, phase in spans if start <= midpoint < end)
        elapsed = right - left
        if not active:
            attribution["other"] = attribution.get("other", 0.0) + elapsed
            continue
        total_active = sum(active.values())
        for phase, count in active.items():
            attribution[phase] = attribution.get(phase, 0.0) + elapsed * count / total_active
    return attribution


def _phase_spans(
    results: Sequence[Mapping[str, Any]], wall_seconds: float | None
) -> list[tuple[float, float, str]]:
    spans: list[tuple[float, float, str]] = []
    last = wall_seconds if wall_seconds is not None and wall_seconds > 0 else None
    for result in results:
        raw_spans = result.get(PHASE_SPANS_KEY)
        if not isinstance(raw_spans, list):
            continue
        for raw_span in cast(list[Any], raw_spans):
            if not isinstance(raw_span, dict):
                continue
            span = cast(Mapping[str, Any], raw_span)
            raw_phase = span.get("phase")
            raw_start = span.get("start")
            raw_end = span.get("end")
            if not isinstance(raw_phase, str) or not isinstance(raw_start, int | float):
                continue
            if not isinstance(raw_end, int | float):
                continue
            phase = "crop" if raw_phase == "prepare" else raw_phase
            if phase not in WALL_ATTRIBUTION_PHASE_KEYS:
                continue
            start = max(0.0, float(raw_start))
            end = max(0.0, float(raw_end))
            if last is not None:
                start = min(start, last)
                end = min(end, last)
            if end > start:
                spans.append((start, end, phase))
    return spans


def _percent_map(values: Mapping[str, float], denominator: float) -> dict[str, float | None]:
    if denominator <= 0:
        empty: dict[str, float | None] = dict.fromkeys(values, None)
        return empty
    return {key: value * 100.0 / denominator for key, value in values.items()}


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
