"""Provider-neutral async OCR orchestration.

The orchestrator owns the document workflow: read PDF bytes, render pages, run
layout, crop/encode OCR regions, recognize them, format outputs, and hand the
result to a persistence sink. The layout and OCR services can be local GPU
objects, Modal RPC adapters, or any other provider-specific implementation.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, cast

from cheap_ocr.config import OcrConfig
from cheap_ocr.core.models import (
    DocumentInput,
    DocumentResult,
    DocumentTimings,
    OutputPaths,
    Page,
    ProcessedDoc,
    RecognizedRegion,
    Region,
    ResultSettings,
    TokenUsage,
)
from cheap_ocr.core.services import LayoutService, OcrService, RenderService
from cheap_ocr.documents.regions import prepare_regions
from cheap_ocr.output.formatter import format_document
from cheap_ocr.output.persistence import is_document_complete, output_paths_for_document
from cheap_ocr.output.stats import (
    PHASE_SPANS_KEY,
    aggregate_phase_seconds,
    aggregate_region_usage,
    build_failed_stats,
    build_run_summary,
    build_skipped_stats,
    build_success_stats,
    public_stats,
)
from cheap_ocr.storage.base import Storage

logger = logging.getLogger(__name__)

Sink = Callable[[ProcessedDoc], Awaitable[None]]


class SingleGpuOrchestrator:
    """Coordinate render, layout, crop, OCR, format, and persistence."""

    def __init__(
        self,
        *,
        source: str,
        target: str,
        source_storage: Storage,
        target_storage: Storage,
        config: OcrConfig,
        render_engine: RenderService,
        layout_engine: LayoutService,
        ocr_client: OcrService,
        pdf_payloads: dict[str, bytes] | None = None,
        batch_id: str | None = None,
    ) -> None:
        """Initialize the orchestrator."""
        self.source = source
        self.target = target
        self.source_storage = source_storage
        self.target_storage = target_storage
        self.config = config
        self.render_engine = render_engine
        self.layout_engine = layout_engine
        self.ocr_client = ocr_client
        self.pdf_payloads = pdf_payloads or {}
        self.batch_id = batch_id
        self.workflow_settings = config.to_workflow_settings()

    async def run(
        self,
        documents: list[DocumentInput],
        *,
        sink: Sink,
        skip_existing: bool,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Process documents concurrently and return a run summary.

        ``limit`` caps the number of incomplete documents that will be processed.
        Completed documents are skipped before the cap is applied, so resumable
        cloud runs can process "the next N pending PDFs".
        """
        run_started = time.perf_counter()
        stats: list[dict[str, Any]] = []
        active: list[tuple[DocumentInput, OutputPaths]] = []
        max_active = None if limit is None else max(0, int(limit))

        for document in documents:
            output_paths = self._output_paths(document)
            if (
                skip_existing
                and not self.config.overwrite
                and is_document_complete(self.target_storage, output_paths, self.config)
            ):
                stats.append(build_skipped_stats(document, output_paths))
                continue
            if max_active is not None and len(active) >= max_active:
                continue
            active.append((document, output_paths))

        logger.info(
            "batch_documents_selected batch_id=%s active_documents=%d skipped_documents=%d max_inflight_pdfs=%d",
            self.batch_id,
            len(active),
            len(stats),
            self.config.max_inflight_pdfs,
        )
        semaphore = asyncio.Semaphore(max(1, int(self.config.max_inflight_pdfs)))
        processed = await asyncio.gather(
            *(self._run_one(document, output_paths, semaphore, sink, run_started) for document, output_paths in active)
        )
        raw_stats = [item.stats for item in processed]
        stats.extend(public_stats(item) for item in raw_stats)

        wall_seconds = time.perf_counter() - run_started
        summary = build_run_summary(results=stats, source=self.source, target=self.target, wall_seconds=wall_seconds)
        summary["results"] = stats
        summary["phase_seconds"] = aggregate_phase_seconds(raw_stats, wall_seconds)
        summary["ocr_client"] = _ocr_client_metrics(self.ocr_client)
        logger.info(
            "batch_documents_completed batch_id=%s documents=%s pages=%s regions=%s tokens=%s "
            "wall_seconds=%.3f throughput=%s",
            self.batch_id,
            summary.get("documents"),
            summary.get("pages"),
            summary.get("regions"),
            summary.get("tokens"),
            wall_seconds,
            summary.get("throughput"),
        )
        return summary

    async def _run_one(
        self,
        document: DocumentInput,
        output_paths: OutputPaths,
        semaphore: asyncio.Semaphore,
        sink: Sink,
        batch_started: float,
    ) -> ProcessedDoc:
        started = time.perf_counter()
        phase_spans: list[dict[str, float | str]] = []
        phase = "wait_inflight_slot"
        wait_seconds = 0.0
        read_seconds = 0.0
        render_timing: dict[str, Any] = {}
        layout_timing: dict[str, Any] = {}
        input_pdf_bytes = 0
        prepared_image_bytes = 0
        try:
            async with semaphore:
                acquired = time.perf_counter()
                wait_seconds = acquired - started

                phase = "read_input"
                pdf_bytes = self.pdf_payloads.get(document.input_id)
                if pdf_bytes is None:
                    pdf_bytes = await asyncio.to_thread(self.source_storage.read_bytes, document.uri)
                read_done = time.perf_counter()
                read_seconds = read_done - acquired
                input_pdf_bytes = len(pdf_bytes)

                phase = "render"
                pages, render_timing = await self._render_with_timing(pdf_bytes)
                rendered = time.perf_counter()
                page_count = len(pages)
                if not pages:
                    return await self._finish_empty(
                        document,
                        output_paths,
                        started,
                        sink,
                        wait_seconds=wait_seconds,
                        read_seconds=read_seconds,
                    )

                phase = "layout"
                page_regions, layout_timing = await self._layout_with_timing(pages)
                layout_done = time.perf_counter()

                phase = "prepare"
                prepared_regions, skipped_regions = await prepare_regions(pages, page_regions, self.workflow_settings)
                prepared = time.perf_counter()
                prepared_image_bytes = sum(len(region.image_bytes) for region in prepared_regions)

                for page in pages:
                    page.image.close()
                pages.clear()

            phase = "ocr"
            recognized_regions = await self.ocr_client.recognize(prepared_regions)
            ocr_done = time.perf_counter()

            phase = "format"
            all_regions: list[RecognizedRegion] = [*recognized_regions, *skipped_regions]
            json_result, markdown_result = await format_document(page_count, all_regions, self.workflow_settings)
            formatted = time.perf_counter()
            _add_phase_span(phase_spans, "read", acquired, read_done, batch_started)
            _add_phase_span(phase_spans, "render", read_done, rendered, batch_started)
            _add_phase_span(phase_spans, "layout", rendered, layout_done, batch_started)
            _add_phase_span(phase_spans, "crop", layout_done, prepared, batch_started)
            _add_phase_span(phase_spans, "ocr", prepared, ocr_done, batch_started)
            _add_phase_span(phase_spans, "format", ocr_done, formatted, batch_started)

            result = self._result_payload(
                filename=document.filename,
                page_count=page_count,
                page_regions=page_regions,
                recognized_regions=recognized_regions,
                skipped_regions=skipped_regions,
                json_result=json_result,
                markdown_result=markdown_result,
                started=started,
                wait_seconds=wait_seconds,
                read_seconds=read_seconds,
                rendered=rendered,
                render_timing=render_timing,
                layout_done=layout_done,
                layout_timing=layout_timing,
                prepared=prepared,
                ocr_done=ocr_done,
                formatted=formatted,
            )
            stats = build_success_stats(
                document=document,
                output_paths=output_paths,
                result=result,
                write_seconds=0.0,
                total_seconds=time.perf_counter() - started,
            )
            stats["bytes"] = {"input_pdf": input_pdf_bytes, "prepared_images": prepared_image_bytes}
            stats["ocr_requests"] = _ocr_request_stats(recognized_regions)
            logger.info(
                "document_completed batch_id=%s input=%s pages=%d ocr_regions=%d tokens=%d total_seconds=%.3f "
                "wait=%.3f read=%.3f render_wall=%.3f render_queue=%.3f render_exec=%.3f "
                "layout_wall=%.3f layout_queue=%.3f layout_exec=%.3f prepare=%.3f ocr=%.3f",
                self.batch_id,
                document.relative_path,
                page_count,
                len(recognized_regions),
                result.tokens.total_tokens,
                stats["durations_seconds"]["total"],
                wait_seconds,
                read_seconds,
                stats["durations_seconds"].get("render") or 0.0,
                stats["durations_seconds"].get("render_queue") or 0.0,
                stats["durations_seconds"].get("render_exec") or 0.0,
                stats["durations_seconds"].get("layout") or 0.0,
                stats["durations_seconds"].get("layout_queue") or 0.0,
                stats["durations_seconds"].get("layout_exec") or 0.0,
                stats["durations_seconds"].get("prepare") or 0.0,
                stats["durations_seconds"].get("ocr") or 0.0,
            )
            processed = ProcessedDoc(document=document, output_paths=output_paths, stats=stats, result=result)
            sink_started = time.perf_counter()
            await sink(processed)
            sink_done = time.perf_counter()
            _add_phase_span(phase_spans, "write", sink_started, sink_done, batch_started)
            stats[PHASE_SPANS_KEY] = phase_spans
            return processed
        except Exception as exc:
            stats = build_failed_stats(
                document=document,
                output_paths=output_paths,
                phase=phase,
                error=exc,
                total_seconds=time.perf_counter() - started,
            )
            processed = ProcessedDoc(document=document, output_paths=output_paths, stats=stats, result=None)
            await sink(processed)
            return processed

    async def _finish_empty(
        self,
        document: DocumentInput,
        output_paths: OutputPaths,
        started: float,
        sink: Sink,
        *,
        wait_seconds: float = 0.0,
        read_seconds: float = 0.0,
    ) -> ProcessedDoc:
        result = DocumentResult(
            filename=document.filename,
            page_count=0,
            region_count=0,
            ocr_region_count=0,
            skipped_region_count=0,
            json_result=[],
            markdown_result="",
            tokens=TokenUsage(),
            timings=DocumentTimings(
                total_seconds=time.perf_counter() - started,
                wait_seconds=wait_seconds,
                read_seconds=read_seconds,
            ),
            settings=self._result_settings(),
        )
        stats = build_success_stats(
            document=document,
            output_paths=output_paths,
            result=result,
            write_seconds=0.0,
            total_seconds=time.perf_counter() - started,
        )
        processed = ProcessedDoc(document=document, output_paths=output_paths, stats=stats, result=result)
        await sink(processed)
        return processed

    def _output_paths(self, document: DocumentInput) -> OutputPaths:
        return output_paths_for_document(self.target_storage, self.target, document, self.config)

    def _result_payload(
        self,
        *,
        filename: str,
        page_count: int,
        page_regions: dict[int, list[Any]],
        recognized_regions: list[RecognizedRegion],
        skipped_regions: list[RecognizedRegion],
        json_result: list[list[dict[str, Any]]],
        markdown_result: str,
        started: float,
        wait_seconds: float,
        read_seconds: float,
        rendered: float,
        render_timing: Mapping[str, Any],
        layout_done: float,
        layout_timing: Mapping[str, Any],
        prepared: float,
        ocr_done: float,
        formatted: float,
    ) -> DocumentResult:
        region_counts = {str(k): len(v) for k, v in sorted(page_regions.items())}
        detected_region_count = sum(region_counts.values())
        token_usage = aggregate_region_usage(recognized_regions)
        return DocumentResult(
            filename=filename,
            page_count=page_count,
            region_count=detected_region_count,
            region_counts_by_page=region_counts,
            ocr_region_count=len(recognized_regions),
            skipped_region_count=len(skipped_regions),
            json_result=json_result,
            markdown_result=markdown_result,
            tokens=TokenUsage(
                input_tokens=token_usage["input_tokens"],
                output_tokens=token_usage["output_tokens"],
                total_tokens=token_usage["total_tokens"],
            ),
            timings=DocumentTimings(
                wait_seconds=wait_seconds,
                read_seconds=read_seconds,
                render_seconds=_timing_value(render_timing, "wall", rendered - started - wait_seconds - read_seconds),
                render_queue_seconds=_timing_value(render_timing, "queue", None),
                render_exec_seconds=_timing_value(render_timing, "exec", None),
                layout_seconds=_timing_value(layout_timing, "wall", layout_done - rendered),
                layout_queue_seconds=_timing_value(layout_timing, "queue", None),
                layout_exec_seconds=_timing_value(layout_timing, "exec", None),
                prepare_seconds=prepared - layout_done,
                ocr_seconds=ocr_done - prepared,
                format_seconds=formatted - ocr_done,
                total_seconds=formatted - started,
            ),
            settings=self._result_settings(),
        )

    async def _render_with_timing(self, pdf_bytes: bytes) -> tuple[list[Page], dict[str, Any]]:
        render_with_timing = getattr(self.render_engine, "render_with_timing", None)
        if callable(render_with_timing):
            typed_render = cast(
                Callable[[bytes, Any], Awaitable[tuple[list[Page], dict[str, Any]]]], render_with_timing
            )
            return await typed_render(pdf_bytes, self.workflow_settings)
        started = time.perf_counter()
        pages = await self.render_engine.render(pdf_bytes, self.workflow_settings)
        return pages, {"wall": time.perf_counter() - started}

    async def _layout_with_timing(self, pages: list[Page]) -> tuple[dict[int, list[Region]], dict[str, Any]]:
        detect_with_timing = getattr(self.layout_engine, "detect_with_timing", None)
        if callable(detect_with_timing):
            typed_detect = cast(
                Callable[[list[Page]], Awaitable[tuple[dict[int, list[Region]], dict[str, Any]]]], detect_with_timing
            )
            return await typed_detect(pages)
        started = time.perf_counter()
        regions = await self.layout_engine.detect(pages)
        return regions, {"wall": time.perf_counter() - started}

    def _result_settings(self) -> ResultSettings:
        return ResultSettings(
            pdf_renderer=self.workflow_settings.pdf_renderer,
            pdf_dpi=self.workflow_settings.pdf_dpi,
            layout_model=self.workflow_settings.layout_model,
            layout_backend="colocated_gpu",
            ocr_backend="vllm_online_server",
            ocr_request_concurrency=self.config.ocr_request_concurrency,
        )


def _timing_value(timing: Mapping[str, Any], key: str, default: float | None) -> float | None:
    raw = timing.get(key)
    if isinstance(raw, int | float):
        return float(raw)
    return default


def _add_phase_span(
    spans: list[dict[str, float | str]], phase: str, started: float, finished: float, batch_started: float
) -> None:
    if finished <= started:
        return
    spans.append({"phase": phase, "start": started - batch_started, "end": finished - batch_started})


def _ocr_client_metrics(ocr_client: OcrService) -> dict[str, Any]:
    metrics_snapshot = getattr(ocr_client, "metrics_snapshot", None)
    if not callable(metrics_snapshot):
        return {}
    snapshot = metrics_snapshot()
    return cast(dict[str, Any], snapshot) if isinstance(snapshot, dict) else {}


def _ocr_request_stats(regions: list[RecognizedRegion]) -> dict[str, Any]:
    by_task: dict[str, dict[str, Any]] = {}
    for region in regions:
        task = region.task_type
        item = by_task.setdefault(
            task,
            {
                "requests": 0,
                "failed": 0,
                "latencies_ms": [],
                "tokens": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            },
        )
        item["requests"] += 1
        if region.ocr_status_code != 200:
            item["failed"] += 1
        if region.ocr_latency_ms is not None:
            item["latencies_ms"].append(region.ocr_latency_ms)
        usage = region.ocr_usage or {}
        tokens = item["tokens"]
        tokens["input_tokens"] += usage.get("input_tokens", 0)
        tokens["output_tokens"] += usage.get("output_tokens", 0)
        tokens["total_tokens"] += usage.get("total_tokens", 0)

    total_latencies: list[int] = []
    total_tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    failed = 0
    for item in by_task.values():
        latencies = cast(list[int], item.pop("latencies_ms"))
        item["latency_ms"] = _latency_summary(latencies)
        total_latencies.extend(latencies)
        failed += int(item["failed"])
        tokens = cast(dict[str, int], item["tokens"])
        for key in total_tokens:
            total_tokens[key] += tokens.get(key, 0)

    return {
        "requests": len(regions),
        "failed": failed,
        "latency_ms": _latency_summary(total_latencies),
        "tokens": total_tokens,
        "by_task": by_task,
    }


def _latency_summary(values: list[int]) -> dict[str, int | None]:
    return {
        "p50": _percentile(values, 50),
        "p95": _percentile(values, 95),
        "max": max(values) if values else None,
    }


def _percentile(values: list[int], percentile: int) -> int | None:
    if not values:
        return None
    sorted_values = sorted(values)
    index = round((len(sorted_values) - 1) * percentile / 100)
    return sorted_values[index]
