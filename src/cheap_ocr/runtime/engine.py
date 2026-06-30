"""Provider-agnostic single-GPU OCR engine.

One process holds both models on one GPU: PP-DocLayoutV3 layout detection
(PyTorch/ONNX) and GLM-OCR recognition served by an in-process vLLM
OpenAI-compatible server. The layout model is loaded first so vLLM measures the
remaining free GPU memory correctly. An async orchestrator processes many
documents concurrently, streaming OCR requests to the local server so vLLM's
continuous batcher keeps the GPU saturated.

This class has no provider SDK dependency. Bare metal and the all-remote Modal
workflow wrap the same lifecycle: :meth:`start`, then :meth:`process_cloud` or
:meth:`process_pdfs`, then :meth:`stop`.
"""

import asyncio
import faulthandler
import logging
import subprocess
import time
from typing import Any, cast

import aiohttp

from cheap_ocr.config import OcrConfig
from cheap_ocr.config.env import LAYOUT_BATCH_SIZE, SERVED_MODEL_NAME, VLLM_HEALTH_TIMEOUT
from cheap_ocr.config.workflow import WorkflowSettings
from cheap_ocr.core.models import DocumentInput, Page, PdfInput, PreparedRegion, ProcessedDoc, RecognizedRegion, Region
from cheap_ocr.documents.renderer import RenderEngine
from cheap_ocr.layout.service import LayoutEngine
from cheap_ocr.ocr.client import VllmOcrClient
from cheap_ocr.ocr.vllm_server import base_url, start_vllm_server, stop_vllm_server, wait_for_health
from cheap_ocr.output.persistence import document_payload, write_outputs
from cheap_ocr.output.stats import add_processing_throughput, build_run_summary
from cheap_ocr.storage import resolve_storage
from cheap_ocr.storage.base import Storage
from cheap_ocr.storage.local import LocalStorage
from cheap_ocr.workflow.orchestrator import SingleGpuOrchestrator
from cheap_ocr.workflow.planning import BatchPolicy, plan_document_batches, select_active_documents

# Dump native + Python tracebacks for all threads on a fatal signal (e.g. a
# SIGSEGV from a CUDA fault), which otherwise leaves no Python traceback.
faulthandler.enable(all_threads=True)

logger = logging.getLogger(__name__)


class OcrEngine:
    """One GPU process running both the layout and OCR models."""

    def __init__(self) -> None:
        """Create an unstarted engine. Call :meth:`start` before processing."""
        self.render_engine: RenderEngine | None = None
        self.layout_engine: LayoutEngine | None = None
        self.vllm_process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        """Load the layout model, then start and warm the vLLM OCR server."""
        self.render_engine = RenderEngine()
        layout_settings = WorkflowSettings(layout_device="cuda", layout_batch_size=LAYOUT_BATCH_SIZE)
        logger.info("loading_layout_detector")
        self.layout_engine = LayoutEngine(layout_settings)
        self.layout_engine.warmup()
        logger.info("layout_ready backend=%s", self.layout_engine.backend)

        logger.info("starting_vllm_ocr_server")
        self.vllm_process = start_vllm_server()
        wait_for_health(self.vllm_process, timeout=VLLM_HEALTH_TIMEOUT)
        logger.info("gpu_worker_ready")

    async def process_pdfs(
        self,
        items: list[PdfInput],
        config: OcrConfig,
        source: str,
        target: str,
        *,
        skip_existing: bool = False,
        batch_id: str | None = None,
        write_outputs_in_worker: bool = False,
        return_outputs: bool = True,
    ) -> dict[str, Any]:
        """Process in-memory PDFs and optionally return/write their outputs."""
        documents, payloads = _documents_from_items(items)
        total_bytes = sum(len(data) for data in payloads.values())
        logger.info(
            "process_pdfs_start batch_id=%s documents=%d total_mb=%.1f",
            batch_id,
            len(documents),
            total_bytes / 1024 / 1024,
        )
        return await self.process_document_batch(
            documents=documents,
            config=config,
            source=source,
            target=target,
            skip_existing=skip_existing,
            batch_id=batch_id,
            pdf_payloads=payloads,
            write_outputs_in_worker=write_outputs_in_worker,
            return_outputs=return_outputs,
        )

    async def process_document_batch(
        self,
        *,
        documents: list[DocumentInput],
        config: OcrConfig,
        source: str,
        target: str,
        skip_existing: bool = False,
        batch_id: str | None = None,
        pdf_payloads: dict[str, bytes] | None = None,
        write_outputs_in_worker: bool = True,
        return_outputs: bool = False,
    ) -> dict[str, Any]:
        """Process one document batch, using bytes or source-storage references."""
        cfg = config
        source_storage = LocalStorage() if pdf_payloads is not None else resolve_storage(source)
        target_storage = resolve_storage(target)
        logger.info(
            "process_document_batch_start batch_id=%s documents=%d source_mode=%s write_outputs_in_worker=%s",
            batch_id,
            len(documents),
            "payloads" if pdf_payloads is not None else "storage",
            write_outputs_in_worker,
        )
        collected: list[ProcessedDoc] = []

        async def sink(processed: ProcessedDoc) -> None:
            if write_outputs_in_worker:
                await asyncio.to_thread(_write_outputs_with_timing, target_storage, processed, cfg)
            if return_outputs:
                collected.append(processed)

        async with self._session(cfg) as session:
            orchestrator = self._orchestrator(
                cfg,
                session,
                source=source,
                target=target,
                source_storage=source_storage,
                target_storage=target_storage,
                pdf_payloads=pdf_payloads,
                batch_id=batch_id,
            )
            summary = await orchestrator.run(documents, sink=sink, skip_existing=skip_existing)

        summary["batch_id"] = batch_id
        return {
            "batch_id": batch_id,
            "summary": summary,
            "documents": [document_payload(item) for item in collected] if return_outputs else [],
        }

    async def process_cloud(
        self,
        source: str,
        target: str,
        config: OcrConfig,
        limit: int | None = None,
        batch_policy: BatchPolicy | None = None,
    ) -> dict[str, Any]:
        """Process PDFs from a source location and write outputs back to a target.

        ``source`` and ``target`` are local paths or cloud URIs (``s3://``,
        ``gs://``, ``az://``); the matching storage backend is resolved for each.
        """
        cfg = config
        policy = batch_policy or BatchPolicy()
        source_storage = resolve_storage(source)
        target_storage = resolve_storage(target)
        documents = source_storage.list_pdfs(source)
        active, _counts = select_active_documents(target_storage, target, documents, cfg, limit)
        batches = plan_document_batches(active, policy)
        run_started = asyncio.get_running_loop().time()
        results: list[dict[str, Any]] = []
        batch_items: list[dict[str, Any]] = []

        for batch in batches:
            logger.info(
                "process_cloud_batch_start batch_id=%s documents=%d bytes_estimate=%s pages_estimate=%s",
                batch.batch_id,
                len(batch.documents),
                batch.bytes_estimate,
                batch.pages_estimate,
            )
            response = await self.process_document_batch(
                documents=batch.documents,
                config=cfg,
                source=source,
                target=target,
                skip_existing=True,
                batch_id=batch.batch_id,
                write_outputs_in_worker=True,
                return_outputs=False,
            )
            summary_obj: object = response.get("summary", {})
            if isinstance(summary_obj, dict):
                summary_mapping = cast(dict[str, Any], summary_obj)
                durations_obj = summary_mapping.get("durations_seconds")
                durations = cast(dict[str, Any], durations_obj) if isinstance(durations_obj, dict) else {}
                batch_items.append(
                    {
                        "batch_id": batch.batch_id,
                        "documents": len(batch.documents),
                        "bytes_estimate": batch.bytes_estimate,
                        "pages_estimate": batch.pages_estimate,
                        "status": summary_mapping.get("status"),
                        "wall_seconds": durations.get("wall"),
                        "throughput": summary_mapping.get("throughput"),
                        "phase_seconds": summary_mapping.get("phase_seconds"),
                        "ocr_client": summary_mapping.get("ocr_client"),
                    }
                )
                batch_results_obj: object = summary_mapping.get("results", [])
                if isinstance(batch_results_obj, list):
                    batch_results = cast(list[Any], batch_results_obj)
                    for item_obj in batch_results:
                        if isinstance(item_obj, dict):
                            results.append(cast(dict[str, Any], item_obj))

        summary = build_run_summary(
            results=results,
            source=source,
            target=target,
            wall_seconds=asyncio.get_running_loop().time() - run_started,
        )
        summary["results"] = results
        summary["batches"] = {"total": len(batches), "items": batch_items}
        add_processing_throughput(summary, _processing_wall_seconds(batch_items))
        await asyncio.to_thread(target_storage.write_json, target_storage.join(target, "_run_summary.json"), summary)
        return summary

    async def detect_layout(self, pages: list[Page]) -> dict[int, list[Region]]:
        """Detect layout regions with the in-process layout engine."""
        if self.layout_engine is None:
            raise RuntimeError("OcrEngine.start() must be called before detecting layout")
        return await self.layout_engine.detect(pages)

    async def recognize_regions(
        self,
        regions: list[PreparedRegion],
        config: OcrConfig,
    ) -> list[RecognizedRegion]:
        """Recognize prepared regions with the in-process vLLM OCR server."""
        cfg = config
        async with self._session(cfg) as session:
            ocr_client = self._ocr_client(cfg, session)
            return await ocr_client.recognize(regions)

    def stop(self) -> None:
        """Tear down the vLLM server and layout worker thread."""
        stop_vllm_server(self.vllm_process)
        if self.layout_engine is not None:
            self.layout_engine.close()
        if self.render_engine is not None:
            self.render_engine.close()

    def _session(self, cfg: OcrConfig) -> aiohttp.ClientSession:
        connector = aiohttp.TCPConnector(limit=cfg.ocr_request_concurrency + 16, ttl_dns_cache=300)
        return aiohttp.ClientSession(connector=connector)

    # Built per call, not in __init__: each run binds a fresh aiohttp session
    # (created inside the request's event loop) plus that call's source/target,
    # storage backends, and in-memory PDF payloads, all of which vary per request.
    def _orchestrator(
        self,
        cfg: OcrConfig,
        session: aiohttp.ClientSession,
        *,
        source: str,
        target: str,
        source_storage: Storage,
        target_storage: Storage,
        pdf_payloads: dict[str, bytes] | None = None,
        batch_id: str | None = None,
    ) -> SingleGpuOrchestrator:
        if self.render_engine is None or self.layout_engine is None:
            raise RuntimeError("OcrEngine.start() must be called before processing documents")
        ocr_client = self._ocr_client(cfg, session)
        return SingleGpuOrchestrator(
            source=source,
            target=target,
            source_storage=source_storage,
            target_storage=target_storage,
            config=cfg,
            render_engine=self.render_engine,
            layout_engine=self.layout_engine,
            ocr_client=ocr_client,
            pdf_payloads=pdf_payloads,
            batch_id=batch_id,
        )

    def _ocr_client(self, cfg: OcrConfig, session: aiohttp.ClientSession) -> VllmOcrClient:
        return VllmOcrClient(
            session=session,
            base_url=base_url(),
            model=SERVED_MODEL_NAME,
            generation=cfg.generation(),
            concurrency=cfg.ocr_request_concurrency,
        )


def _processing_wall_seconds(batch_items: list[dict[str, Any]]) -> float | None:
    values = [item.get("wall_seconds") for item in batch_items]
    seconds = [float(value) for value in values if isinstance(value, int | float)]
    return sum(seconds) if seconds else None


def _write_outputs_with_timing(storage: Storage, processed: ProcessedDoc, config: OcrConfig) -> None:
    """Write outputs and update in-memory stats with output-write timing."""
    started = time.perf_counter()
    write_outputs(storage, processed, config, write_stats=False)
    write_seconds = time.perf_counter() - started
    durations_obj = processed.stats.get("durations_seconds")
    if isinstance(durations_obj, dict):
        durations = cast(dict[str, Any], durations_obj)
        durations["write"] = write_seconds
        total = durations.get("total")
        if isinstance(total, int | float):
            durations["total"] = float(total) + write_seconds
    storage.write_json(processed.output_paths.stats, processed.stats)


def _documents_from_items(items: list[PdfInput]) -> tuple[list[DocumentInput], dict[str, bytes]]:
    documents: list[DocumentInput] = []
    payloads: dict[str, bytes] = {}
    for item in items:
        document = DocumentInput(
            uri=item.relative_path, relative_path=item.relative_path, input_id=item.relative_path, metadata={}
        )
        documents.append(document)
        payloads[item.relative_path] = item.data
    return documents, payloads
