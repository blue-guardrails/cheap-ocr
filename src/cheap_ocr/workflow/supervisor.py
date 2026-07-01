# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false
"""Shared resumable batch supervisor for cheap-ocr runs.

Every run mode -- bare-metal in-process, Modal local-supervised, and Modal
cloud-detached -- packs the active documents into batches and drives the *same*
loop: run each batch on a GPU (retrying preempted/failed batches), collect the
per-document stats, then build and persist one run summary. The only thing that
differs between modes is how a batch reaches the GPU and where storage lives,
which the caller supplies as ``run_batch_fn`` and the storage callbacks.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict
from typing import Any, cast

from cheap_ocr.config import OcrConfig
from cheap_ocr.core.models import DocumentInput
from cheap_ocr.output.persistence import output_paths_for_document
from cheap_ocr.output.stats import (
    add_processing_throughput,
    aggregate_phase_seconds,
    build_failed_stats,
    build_run_summary,
)
from cheap_ocr.storage.base import Storage
from cheap_ocr.workflow.planning import BatchPolicy, DocumentBatch, plan_document_batches

logger = logging.getLogger(__name__)

# One batch's worker summary plus its per-document stats, returned by ``run_batch_fn``.
BatchOutcome = tuple[dict[str, Any], list[dict[str, Any]]]
RunBatch = Callable[[list[DocumentInput], DocumentBatch], Awaitable[BatchOutcome]]
FailedStats = Callable[[list[DocumentInput], BaseException], list[dict[str, Any]]]
PersistSummary = Callable[[dict[str, Any]], None]
Refilter = Callable[[list[DocumentInput]], list[DocumentInput]]


async def supervise_batches(
    *,
    source: str,
    target: str,
    policy: BatchPolicy,
    documents: list[DocumentInput],
    counts: dict[str, int],
    run_batch_fn: RunBatch,
    failed_stats_fn: FailedStats,
    persist_summary_fn: PersistSummary,
    refilter_fn: Refilter | None = None,
) -> dict[str, Any]:
    """Drive resumable batches and return one persisted run summary.

    ``documents`` are the already-active (incomplete) documents and ``counts``
    the totals from filtering, used for logging and the completed-documents
    tally. ``run_batch_fn`` runs one batch on the GPU and returns its worker
    summary plus per-document stats; ``failed_stats_fn`` builds (and persists,
    where possible) per-document failure markers for an exhausted batch;
    ``refilter_fn`` (cloud runs only) drops documents finished by a preempted
    attempt before a retry.
    """
    batches = plan_document_batches(documents, policy)
    logger.info(
        "batch_run_start total_documents=%d pending_documents=%d completed_documents=%d "
        "remaining_pending_documents=%d batches=%d batch_policy=%s",
        counts.get("total_documents", 0),
        counts.get("pending_documents", 0),
        counts.get("completed_documents", 0),
        counts.get("remaining_pending_documents", 0),
        len(batches),
        asdict(policy),
    )
    started = time.perf_counter()
    results_by_input_id: dict[str, dict[str, Any]] = {}
    batch_items: list[dict[str, Any]] = []

    for batch in batches:
        summary, stats, status, error = await _run_one_batch(batch, policy, run_batch_fn, failed_stats_fn, refilter_fn)
        for entry in stats:
            input_id = entry.get("input_id")
            if isinstance(input_id, str):
                results_by_input_id[input_id] = entry
        batch_items.append(_batch_summary_item(batch, status, summary, stats, error))

    results = list(results_by_input_id.values())
    summary = build_run_summary(
        results=results, source=source, target=target, wall_seconds=time.perf_counter() - started
    )
    summary["results"] = results
    summary["batches"] = {"total": len(batches), "policy": asdict(policy), "items": batch_items}
    summary["phase_seconds"] = _run_phase_seconds(batch_items)
    _count_completed_documents(summary, counts.get("completed_documents", 0))
    add_processing_throughput(summary, _processing_wall_seconds(batch_items))
    persist_summary_fn(summary)
    logger.info(
        "batch_run_completed documents=%s pages=%s wall_seconds=%.3f",
        summary.get("documents"),
        summary.get("pages"),
        summary["durations_seconds"]["wall"],
    )
    return summary


async def _run_one_batch(
    batch: DocumentBatch,
    policy: BatchPolicy,
    run_batch_fn: RunBatch,
    failed_stats_fn: FailedStats,
    refilter_fn: Refilter | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], str, BaseException | None]:
    """Run one batch with retries; return (worker_summary, stats, status, error)."""
    pending = batch.documents
    for attempt in range(policy.retries + 1):
        # Re-list the target only after a failed/preempted attempt so a retry does
        # not redo documents whose completion marker was already written.
        if attempt > 0 and refilter_fn is not None:
            pending = refilter_fn(pending)
            if not pending:
                return {}, [], "skipped", None
        logger.info(
            "batch_start batch_id=%s documents=%d bytes_estimate=%s pages_estimate=%s attempt=%d",
            batch.batch_id,
            len(pending),
            batch.bytes_estimate,
            batch.pages_estimate,
            attempt + 1,
        )
        try:
            summary, stats = await run_batch_fn(pending, batch)
            logger.info("batch_completed batch_id=%s attempt=%d", batch.batch_id, attempt + 1)
            return summary, stats, "completed", None
        except Exception as exc:
            if attempt >= policy.retries:
                logger.exception("batch_failed batch_id=%s attempts=%d", batch.batch_id, attempt + 1)
                return {}, failed_stats_fn(pending, exc), "failed", exc
            delay = policy.retry_backoff_seconds * (2**attempt)
            logger.warning(
                "batch_retrying batch_id=%s attempt=%d retries=%d delay_seconds=%.1f error=%s: %s",
                batch.batch_id,
                attempt + 1,
                policy.retries,
                delay,
                type(exc).__name__,
                exc,
            )
            await asyncio.sleep(delay)
    raise AssertionError(f"unreachable retry state for {batch.batch_id}")


def batch_summary(response: Mapping[str, Any]) -> dict[str, Any]:
    """Return the worker ``summary`` mapping from a batch response."""
    summary = response.get("summary", {})
    return cast(dict[str, Any], summary) if isinstance(summary, dict) else {}


def summary_results(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the per-document ``results`` list from a worker summary."""
    results = summary.get("results", [])
    if not isinstance(results, list):
        return []
    return [cast(dict[str, Any], item) for item in cast(list[Any], results) if isinstance(item, dict)]


def failed_batch_stats(
    *,
    storage: Storage,
    target: str,
    documents: list[DocumentInput],
    config: OcrConfig,
    error: BaseException,
    phase: str,
    write: bool,
) -> list[dict[str, Any]]:
    """Build per-document failure markers, persisting them when ``write`` is set."""
    stats: list[dict[str, Any]] = []
    for document in documents:
        output_paths = output_paths_for_document(storage, target, document, config)
        item = build_failed_stats(
            document=document, output_paths=output_paths, phase=phase, error=error, total_seconds=0.0
        )
        stats.append(item)
        if write:
            storage.write_json(output_paths.stats, item)
    return stats


def _batch_summary_item(
    batch: DocumentBatch,
    status: str,
    summary: dict[str, Any],
    stats: list[dict[str, Any]],
    error: BaseException | None,
) -> dict[str, Any]:
    durations = summary.get("durations_seconds", {})
    wall_seconds = durations.get("wall") if isinstance(durations, dict) else None
    return {
        "batch_id": batch.batch_id,
        "documents": len(batch.documents),
        "bytes_estimate": batch.bytes_estimate,
        "pages_estimate": batch.pages_estimate,
        "status": status,
        "wall_seconds": wall_seconds,
        "throughput": summary.get("throughput"),
        "phase_seconds": _batch_phase_seconds(summary, stats, wall_seconds),
        "ocr_client": summary.get("ocr_client"),
        "error": f"{type(error).__name__}: {error}" if error is not None else None,
    }


def _batch_phase_seconds(
    summary: Mapping[str, Any], stats: list[dict[str, Any]], wall_seconds: object
) -> dict[str, Any] | object:
    """Return batch phase timings, folding caller-side stats updates into effort views."""
    worker_phase_seconds = summary.get("phase_seconds")
    if not stats:
        return worker_phase_seconds
    wall = float(wall_seconds) if isinstance(wall_seconds, int | float) else None
    stats_phase_seconds = aggregate_phase_seconds(stats, wall)
    if not isinstance(worker_phase_seconds, dict):
        return stats_phase_seconds
    merged = dict(worker_phase_seconds)
    # Local-target Modal runs write returned outputs on the caller after the GPU
    # worker summary is built. Recompute effort/document aggregates from the
    # final stats, while preserving worker-side wall attribution spans.
    for key in ("effort", "effort_percent", "document_sum", "document_mean", "counts"):
        merged[key] = stats_phase_seconds.get(key)
    return merged


def _run_phase_seconds(batch_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate batch phase timings into a run-level view."""
    phase_items = [item.get("phase_seconds") for item in batch_items]
    phase_maps = [cast(Mapping[str, Any], item) for item in phase_items if isinstance(item, dict)]
    processing_wall = _processing_wall_seconds(batch_items)
    return _run_phase_derived(phase_maps, processing_wall)


def _run_phase_derived(phase_maps: list[Mapping[str, Any]], processing_wall: float | None) -> dict[str, Any]:
    effort = _sum_phase_mapping(phase_maps, "effort")
    wall_attribution = _sum_phase_mapping(phase_maps, "wall_attribution")
    document_sum = _sum_phase_mapping(phase_maps, "document_sum")
    counts = _sum_phase_mapping(phase_maps, "counts")
    wall_denominator = (
        processing_wall if processing_wall is not None and processing_wall > 0 else sum(wall_attribution.values())
    )
    return {
        "effort": effort,
        "effort_percent": _percent_mapping(effort, sum(effort.values())),
        "wall_attribution": wall_attribution,
        "wall_attribution_percent": _percent_mapping(wall_attribution, wall_denominator),
        "document_sum": document_sum,
        "document_mean": _mean_mapping(document_sum, counts),
        "counts": counts,
    }


def _sum_phase_mapping(phase_maps: list[Mapping[str, Any]], key: str) -> dict[str, float]:
    total: dict[str, float] = {}
    for phase_map in phase_maps:
        raw = phase_map.get(key)
        if not isinstance(raw, dict):
            continue
        for phase, value in cast(Mapping[str, Any], raw).items():
            if isinstance(value, int | float):
                total[phase] = total.get(phase, 0.0) + float(value)
    return total


def _percent_mapping(values: Mapping[str, float], denominator: float) -> dict[str, float | None]:
    if denominator <= 0:
        return dict.fromkeys(values, None)
    return {key: value * 100.0 / denominator for key, value in values.items()}


def _mean_mapping(totals: Mapping[str, float], counts: Mapping[str, float]) -> dict[str, float]:
    means: dict[str, float] = {}
    for key, total in totals.items():
        count = counts.get(key)
        if count is not None and count > 0:
            means[key] = total / count
    return means


def _count_completed_documents(summary: dict[str, Any], completed: int) -> None:
    """Fold already-complete documents into the summary's skipped tally."""
    if completed <= 0:
        return
    documents = summary.get("documents")
    if isinstance(documents, dict):
        documents["total"] = documents.get("total", 0) + completed
        documents["skipped"] = documents.get("skipped", 0) + completed


def _processing_wall_seconds(batch_items: list[dict[str, Any]]) -> float | None:
    values = [item.get("wall_seconds") for item in batch_items]
    seconds = [float(value) for value in values if isinstance(value, int | float)]
    return sum(seconds) if seconds else None
