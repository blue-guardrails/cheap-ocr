# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUntypedClassDecorator=false, reportUntypedFunctionDecorator=false
"""Modal worker: a thin GpuWorker that delegates to the OcrEngine.

The container loads the layout model first, then starts the vLLM OCR server (both
on one GPU), then serves many documents concurrently through the shared
:class:`cheap_ocr.runtime.engine.OcrEngine`.
"""

import asyncio
import logging
from typing import Any

import modal

from cheap_ocr.config import OcrConfig
from cheap_ocr.core.models import DocumentInput, PdfInput
from cheap_ocr.integrations.modal.runtime import (
    CALL_TIMEOUT,
    CPU_CORES,
    GPU,
    MAX_CONTAINERS,
    MODAL_SECRETS,
    SCALEDOWN_WINDOW,
    STARTUP_TIMEOUT,
    app,
    hf_cache_vol,
    image,
    storage_image,
    vllm_cache_vol,
)
from cheap_ocr.observability.logging import configure_logging
from cheap_ocr.runtime.engine import OcrEngine
from cheap_ocr.storage import resolve_storage
from cheap_ocr.workflow.planning import BatchPolicy, DocumentBatch, active_documents, select_active_documents
from cheap_ocr.workflow.supervisor import batch_summary, failed_batch_stats, summary_results, supervise_batches

logger = logging.getLogger(__name__)


@app.cls(
    image=image,
    gpu=GPU,
    cpu=CPU_CORES,
    timeout=CALL_TIMEOUT,
    startup_timeout=STARTUP_TIMEOUT,
    scaledown_window=SCALEDOWN_WINDOW,
    max_containers=MAX_CONTAINERS,
    secrets=MODAL_SECRETS,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
class GpuWorker:
    """One GPU container running both the layout and OCR models."""

    @modal.enter()
    def start(self) -> None:
        """Load the layout model, then start and warm the vLLM OCR server."""
        configure_logging()
        self.engine = OcrEngine()
        self.engine.start()

    @modal.method()
    async def process_pdfs(
        self,
        items: list[PdfInput],
        config: OcrConfig,
        source: str,
        target: str,
        skip_existing: bool = False,
        batch_id: str | None = None,
        write_outputs_in_worker: bool = False,
        return_outputs: bool = True,
    ) -> dict[str, Any]:
        """Process in-memory PDFs and optionally write outputs in the worker."""
        return await self.engine.process_pdfs(
            items,
            config,
            source,
            target,
            skip_existing=skip_existing,
            batch_id=batch_id,
            write_outputs_in_worker=write_outputs_in_worker,
            return_outputs=return_outputs,
        )

    @modal.method()
    async def process_cloud_batch(
        self,
        documents: list[DocumentInput],
        source: str,
        target: str,
        config: OcrConfig,
        batch_id: str | None = None,
        write_outputs_in_worker: bool = True,
        return_outputs: bool = False,
    ) -> dict[str, Any]:
        """Process cloud-referenced PDFs without routing bytes through the caller."""
        return await self.engine.process_document_batch(
            documents=documents,
            config=config,
            source=source,
            target=target,
            skip_existing=write_outputs_in_worker,
            batch_id=batch_id,
            write_outputs_in_worker=write_outputs_in_worker,
            return_outputs=return_outputs,
        )

    @modal.exit()
    def stop(self) -> None:
        """Tear down the vLLM server and layout worker thread."""
        engine = getattr(self, "engine", None)
        if engine is not None:
            engine.stop()


@app.cls(
    image=storage_image,
    cpu=1.0,
    timeout=CALL_TIMEOUT,
    startup_timeout=STARTUP_TIMEOUT,
    scaledown_window=SCALEDOWN_WINDOW,
    secrets=MODAL_SECRETS,
    nonpreemptible=True,
)
class StorageWorker:
    """Small Modal-side storage helper for cloud listing/filtering/writes."""

    @modal.enter()
    def start(self) -> None:
        """Configure logging for storage helper calls."""
        configure_logging()

    @modal.method()
    def list_pdfs(self, source: str) -> list[DocumentInput]:
        """List source PDFs using Modal-side cloud credentials."""
        return resolve_storage(source).list_pdfs(source)

    @modal.method()
    def filter_active(
        self,
        documents: list[DocumentInput],
        target: str,
        config: OcrConfig,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Filter documents against a target using Modal-side cloud credentials."""
        target_storage = resolve_storage(target)
        active, counts = select_active_documents(target_storage, target, documents, config, limit)
        return {"documents": active, "counts": counts}

    @modal.method()
    def write_run_summary(self, target: str, summary: dict[str, Any]) -> None:
        """Write the run summary using Modal-side cloud credentials."""
        storage = resolve_storage(target)
        storage.write_json(storage.join(target, "_run_summary.json"), summary)

    @modal.method()
    def run_detached(
        self,
        source: str,
        target: str,
        config: OcrConfig,
        limit: int | None = None,
        batch_policy: BatchPolicy | None = None,
    ) -> dict[str, Any]:
        """Non-preemptible CPU supervisor that pulls cloud batches to GPU workers.

        Lives on a cheap, non-preemptible container so the run survives GPU
        preemption: each batch is a separate ``process_cloud_batch`` call on a
        fresh GPU container, and a preempted batch is retried (re-filtering the
        target first so finished documents are not redone).
        """
        policy = batch_policy or BatchPolicy()
        source_storage = resolve_storage(source)
        target_storage = resolve_storage(target)
        documents = source_storage.list_pdfs(source)
        active, counts = select_active_documents(target_storage, target, documents, config, limit)
        gpu_worker = GpuWorker()

        async def run_batch_fn(
            batch_documents: list[DocumentInput], batch: DocumentBatch
        ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            response = await asyncio.to_thread(
                gpu_worker.process_cloud_batch.remote,
                batch_documents,
                source,
                target,
                config,
                batch.batch_id,
                True,
                False,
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
                phase="modal_cloud_batch",
                write=True,
            )

        def persist_summary_fn(summary: dict[str, Any]) -> None:
            target_storage.write_json(target_storage.join(target, "_run_summary.json"), summary)

        def refilter_fn(batch_documents: list[DocumentInput]) -> list[DocumentInput]:
            return active_documents(target_storage, target, batch_documents, config, None)

        return asyncio.run(
            supervise_batches(
                source=source,
                target=target,
                policy=policy,
                documents=active,
                counts=counts,
                run_batch_fn=run_batch_fn,
                failed_stats_fn=failed_stats_fn,
                persist_summary_fn=persist_summary_fn,
                refilter_fn=refilter_fn,
            )
        )
