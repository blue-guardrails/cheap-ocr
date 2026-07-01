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
from typing import Any

import aiohttp

from cheap_ocr.config import OcrConfig
from cheap_ocr.config.env import LAYOUT_BATCH_SIZE, SERVED_MODEL_NAME, VLLM_HEALTH_TIMEOUT
from cheap_ocr.config.workflow import WorkflowSettings
from cheap_ocr.core.models import DocumentInput, PdfInput, ProcessedDoc
from cheap_ocr.documents.renderer import RenderEngine
from cheap_ocr.layout.service import LayoutEngine
from cheap_ocr.ocr.client import VllmOcrClient
from cheap_ocr.ocr.vllm_server import base_url, start_vllm_server, stop_vllm_server, wait_for_health
from cheap_ocr.output.persistence import document_payload, write_outputs
from cheap_ocr.output.stats import add_write_duration
from cheap_ocr.storage import resolve_storage
from cheap_ocr.storage.base import Storage
from cheap_ocr.storage.local import LocalStorage
from cheap_ocr.workflow.orchestrator import SingleGpuOrchestrator
from cheap_ocr.workflow.planning import BatchPolicy, DocumentBatch, select_active_documents
from cheap_ocr.workflow.supervisor import batch_summary, failed_batch_stats, summary_results, supervise_batches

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
        startup_started = time.perf_counter()
        self.render_engine = RenderEngine()
        layout_settings = WorkflowSettings(layout_device="cuda", layout_batch_size=LAYOUT_BATCH_SIZE)
        logger.info("loading_layout_detector")
        layout_load_started = time.perf_counter()
        self.layout_engine = LayoutEngine(layout_settings)
        logger.info("layout_detector_loaded seconds=%.3f", time.perf_counter() - layout_load_started)
        layout_warmup_started = time.perf_counter()
        self.layout_engine.warmup()
        logger.info(
            "layout_ready backend=%s warmup_seconds=%.3f",
            self.layout_engine.backend,
            time.perf_counter() - layout_warmup_started,
        )

        logger.info("starting_vllm_ocr_server")
        vllm_startup_started = time.perf_counter()
        self.vllm_process = start_vllm_server()
        wait_for_health(self.vllm_process, timeout=VLLM_HEALTH_TIMEOUT)
        logger.info(
            "gpu_worker_ready vllm_startup_seconds=%.3f startup_seconds=%.3f",
            time.perf_counter() - vllm_startup_started,
            time.perf_counter() - startup_started,
        )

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
        policy = batch_policy or BatchPolicy()
        source_storage = resolve_storage(source)
        target_storage = resolve_storage(target)
        documents = source_storage.list_pdfs(source)
        active, counts = select_active_documents(target_storage, target, documents, config, limit)

        async def run_batch_fn(
            batch_documents: list[DocumentInput], batch: DocumentBatch
        ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            response = await self.process_document_batch(
                documents=batch_documents,
                config=config,
                source=source,
                target=target,
                skip_existing=True,
                batch_id=batch.batch_id,
                write_outputs_in_worker=True,
                return_outputs=False,
            )
            summary = batch_summary(response)
            return summary, summary_results(summary)

        def failed_stats_fn(batch_documents: list[DocumentInput], error: BaseException) -> list[dict[str, Any]]:
            return failed_batch_stats(
                storage=target_storage,
                target=target,
                documents=batch_documents,
                config=config,
                error=error,
                phase="process_cloud_batch",
                write=True,
            )

        def persist_summary_fn(summary: dict[str, Any]) -> None:
            target_storage.write_json(target_storage.join(target, "_run_summary.json"), summary)

        return await supervise_batches(
            source=source,
            target=target,
            policy=policy,
            documents=active,
            counts=counts,
            run_batch_fn=run_batch_fn,
            failed_stats_fn=failed_stats_fn,
            persist_summary_fn=persist_summary_fn,
        )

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


def _write_outputs_with_timing(storage: Storage, processed: ProcessedDoc, config: OcrConfig) -> None:
    """Write outputs and update in-memory stats with output-write timing."""
    started = time.perf_counter()
    write_outputs(storage, processed, config, write_stats=False)
    write_seconds = time.perf_counter() - started
    add_write_duration(processed.stats, write_seconds)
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
