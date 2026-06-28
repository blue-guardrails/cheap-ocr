"""Async single-GPU OCR orchestration that runs inside one Modal container.

Everything happens on one machine: PDF rendering and crop encoding on CPU thread
pools, layout detection on the co-located PyTorch model, and OCR through the
local vLLM server. Many documents are processed concurrently; OCR requests stream
to vLLM as soon as crops are ready, so the engine's continuous batcher keeps the
GPU saturated instead of idling between discrete batches.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .config import SingleGpuConfig
from .document import (
    aggregate_region_usage,
    prepare_regions,
)
from .formatter import format_document
from .layout_engine import LayoutEngine
from .ocr_client import VllmOcrClient
from .render_engine import RenderEngine
from .stats import (
    build_failed_stats,
    build_run_summary,
    build_skipped_stats,
    build_success_stats,
)
from .storage.base import Storage
from .types import (
    DocumentInput,
    OutputPaths,
    RecognizedRegion,
)


@dataclass(slots=True)
class ProcessedDoc:
    """One document's result and stats after the full pipeline."""

    document: DocumentInput
    output_paths: OutputPaths
    stats: dict[str, Any]
    result: dict[str, Any] | None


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
        config: SingleGpuConfig,
        render_engine: RenderEngine,
        layout_engine: LayoutEngine,
        ocr_client: VllmOcrClient,
        pdf_payloads: dict[str, bytes] | None = None,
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
        self.workflow_settings = config.to_workflow_settings()

    async def run(self, documents: list[DocumentInput], *, sink: Sink, skip_existing: bool) -> dict[str, Any]:
        """Process documents concurrently and return a run summary."""
        run_started = time.perf_counter()
        stats: list[dict[str, Any]] = []
        active: list[tuple[DocumentInput, OutputPaths]] = []

        for document in documents:
            output_paths = self._output_paths(document)
            if skip_existing and not self.config.overwrite and self.target_storage.exists(output_paths.stats):
                stats.append(build_skipped_stats(document, output_paths))
                continue
            active.append((document, output_paths))

        semaphore = asyncio.Semaphore(max(1, int(self.config.max_inflight_pdfs)))
        processed = await asyncio.gather(
            *(self._run_one(document, output_paths, semaphore, sink) for document, output_paths in active)
        )
        stats.extend(item.stats for item in processed)

        wall_seconds = time.perf_counter() - run_started
        summary = build_run_summary(results=stats, source=self.source, target=self.target, wall_seconds=wall_seconds)
        summary["results"] = stats
        return summary

    async def _run_one(
        self,
        document: DocumentInput,
        output_paths: OutputPaths,
        semaphore: asyncio.Semaphore,
        sink: Sink,
    ) -> ProcessedDoc:
        started = time.perf_counter()
        phase = "read_input"
        try:
            async with semaphore:
                pdf_bytes = self.pdf_payloads.get(document.input_id)
                if pdf_bytes is None:
                    pdf_bytes = await asyncio.to_thread(self.source_storage.read_bytes, document.uri)

                phase = "render"
                pages = await self.render_engine.render(pdf_bytes, self.workflow_settings)
                rendered = time.perf_counter()
                page_count = len(pages)
                if not pages:
                    return await self._finish_empty(document, output_paths, started, sink)

                phase = "layout"
                page_regions = await self.layout_engine.detect(pages)
                layout_done = time.perf_counter()

                phase = "prepare"
                prepared_regions, skipped_regions = await prepare_regions(pages, page_regions, self.workflow_settings)
                prepared = time.perf_counter()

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

            result = self._result_payload(
                filename=document.filename,
                page_count=page_count,
                page_regions=page_regions,
                recognized_regions=recognized_regions,
                skipped_regions=skipped_regions,
                json_result=json_result,
                markdown_result=markdown_result,
                started=started,
                rendered=rendered,
                layout_done=layout_done,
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
            processed = ProcessedDoc(document=document, output_paths=output_paths, stats=stats, result=result)
            await sink(processed)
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
    ) -> ProcessedDoc:
        result: dict[str, Any] = {
            "filename": document.filename,
            "page_count": 0,
            "region_count": 0,
            "ocr_region_count": 0,
            "skipped_region_count": 0,
            "json_result": [],
            "markdown_result": "",
            "tokens": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "source": "vllm_online_server"},
            "timings": {"total_seconds": time.perf_counter() - started},
        }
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
        stem = document.output_stem
        markdown = self.target_storage.join(self.target, f"{stem}.md") if self.config.output_markdown else None
        layout_json = self.target_storage.join(self.target, f"{stem}.json") if self.config.output_json else None
        stats = self.target_storage.join(self.target, f"{stem}.stats.json")
        return OutputPaths(markdown=markdown, json=layout_json, stats=stats)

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
        rendered: float,
        layout_done: float,
        prepared: float,
        ocr_done: float,
        formatted: float,
    ) -> dict[str, Any]:
        region_counts = {str(k): len(v) for k, v in sorted(page_regions.items())}
        detected_region_count = sum(region_counts.values())
        token_usage = aggregate_region_usage(recognized_regions)
        return {
            "filename": filename,
            "page_count": page_count,
            "region_count": detected_region_count,
            "region_counts_by_page": region_counts,
            "ocr_region_count": len(recognized_regions),
            "skipped_region_count": len(skipped_regions),
            "json_result": json_result,
            "markdown_result": markdown_result,
            "tokens": {
                "input_tokens": token_usage["prompt_tokens"],
                "output_tokens": token_usage["completion_tokens"],
                "total_tokens": token_usage["total_tokens"],
                "source": "vllm_online_server",
            },
            "timings": {
                "render_seconds": rendered - started,
                "layout_seconds": layout_done - rendered,
                "prepare_seconds": prepared - layout_done,
                "ocr_seconds": ocr_done - prepared,
                "format_seconds": formatted - ocr_done,
                "total_seconds": formatted - started,
            },
            "settings": {
                "pdf_renderer": self.workflow_settings.pdf_renderer,
                "pdf_dpi": self.workflow_settings.pdf_dpi,
                "pdf_max_pages": self.workflow_settings.pdf_max_pages,
                "layout_model": self.workflow_settings.layout_model,
                "layout_backend": "colocated_gpu",
                "ocr_backend": "vllm_online_server",
                "ocr_request_concurrency": self.config.ocr_request_concurrency,
            },
        }
