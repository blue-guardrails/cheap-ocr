# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUntypedClassDecorator=false, reportUntypedFunctionDecorator=false
"""Modal worker: a thin GpuWorker that delegates to the OcrEngine.

The container loads the layout model first, then starts the vLLM OCR server (both
on one GPU), then serves many documents concurrently through the shared
:class:`cheap_ocr.runtime.engine.OcrEngine`.
"""

import logging
import time
from dataclasses import asdict
from typing import Any, cast

import modal

from cheap_ocr.config import OcrConfig
from cheap_ocr.core.models import DocumentInput, PagePayload, PdfInput, PreparedRegion, RecognizedRegion, Region
from cheap_ocr.documents.transport import payloads_to_pages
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
from cheap_ocr.output.persistence import output_paths_for_document
from cheap_ocr.output.stats import add_processing_throughput, build_failed_stats, build_run_summary
from cheap_ocr.runtime.engine import OcrEngine
from cheap_ocr.storage import resolve_storage
from cheap_ocr.workflow.planning import (
    BatchPolicy,
    DocumentBatch,
    active_documents,
    plan_document_batches,
    select_active_documents,
)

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
    async def detect_layout(self, page_payloads: list[PagePayload]) -> dict[int, list[Region]]:
        """Run the layout detector for rendered pages sent by the local controller."""
        pages = payloads_to_pages(page_payloads)
        try:
            return await self.engine.detect_layout(pages)
        finally:
            for page in pages:
                page.image.close()

    @modal.method()
    async def recognize_regions(
        self,
        regions: list[PreparedRegion],
        config: OcrConfig,
    ) -> list[RecognizedRegion]:
        """Run GLM-OCR for prepared region crops sent by the local controller."""
        return await self.engine.recognize_regions(regions, config)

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

    @modal.method()
    async def process_cloud(
        self,
        source: str,
        target: str,
        config: OcrConfig,
        limit: int | None = None,
        batch_policy: BatchPolicy | None = None,
    ) -> dict[str, Any]:
        """Process PDFs from cloud storage and write outputs back to cloud storage."""
        return await self.engine.process_cloud(source, target, config, limit, batch_policy)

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
    def process_cloud_batches(
        self,
        source: str,
        target: str,
        config: OcrConfig,
        limit: int | None = None,
        batch_policy: BatchPolicy | None = None,
    ) -> dict[str, Any]:
        """Non-preemptible CPU supervisor for cloud-source/cloud-target GPU batches."""
        policy = batch_policy or BatchPolicy()
        source_storage = resolve_storage(source)
        target_storage = resolve_storage(target)
        documents = source_storage.list_pdfs(source)
        active, counts = select_active_documents(target_storage, target, documents, config, limit)
        batches = plan_document_batches(active, policy)
        logger.info(
            "cloud_batch_supervisor_start total_documents=%d pending_documents=%d completed_documents=%d "
            "remaining_pending_documents=%d batches=%d batch_policy=%s",
            counts.get("total_documents", 0),
            counts.get("pending_documents", 0),
            counts.get("completed_documents", 0),
            counts.get("remaining_pending_documents", 0),
            len(batches),
            asdict(policy),
        )
        started = time.perf_counter()
        gpu_worker = GpuWorker()
        results_by_input_id: dict[str, dict[str, Any]] = {}
        batch_items: list[dict[str, Any]] = []

        for batch in batches:
            logger.info(
                "cloud_batch_start batch_id=%s documents=%d bytes_estimate=%s pages_estimate=%s",
                batch.batch_id,
                len(batch.documents),
                batch.bytes_estimate,
                batch.pages_estimate,
            )
            pending = batch.documents
            for attempt in range(policy.retries + 1):
                # The initial run was already filtered once for the whole target.
                # Re-list the target only after a failed/preempted attempt so a
                # retry does not redo documents whose stats marker was written.
                if attempt > 0:
                    pending = active_documents(target_storage, target, pending, config, None)
                    if not pending:
                        batch_items.append(_supervisor_batch_item(batch, "skipped", None))
                        break
                try:
                    response = gpu_worker.process_cloud_batch.remote(
                        pending,
                        source,
                        target,
                        config,
                        batch.batch_id,
                        True,
                        False,
                    )
                    batch_summary = _response_summary(response)
                    for stats in _summary_results(batch_summary):
                        input_id = stats.get("input_id")
                        if isinstance(input_id, str):
                            results_by_input_id[input_id] = stats
                    batch_items.append(_supervisor_batch_item(batch, "completed", batch_summary))
                    logger.info("cloud_batch_completed batch_id=%s attempt=%d", batch.batch_id, attempt + 1)
                    break
                except Exception as exc:
                    if attempt >= policy.retries:
                        failed = _failed_batch_stats(target_storage, target, pending, config, exc)
                        for stats in failed:
                            input_id = stats.get("input_id")
                            if isinstance(input_id, str):
                                results_by_input_id[input_id] = stats
                        batch_items.append(_supervisor_batch_item(batch, "failed", None, exc))
                        logger.exception("cloud_batch_failed batch_id=%s attempts=%d", batch.batch_id, attempt + 1)
                        break
                    delay = policy.retry_backoff_seconds * (2**attempt)
                    logger.warning(
                        "cloud_batch_retrying batch_id=%s attempt=%d retries=%d delay_seconds=%.1f error=%s: %s",
                        batch.batch_id,
                        attempt + 1,
                        policy.retries,
                        delay,
                        type(exc).__name__,
                        exc,
                    )
                    time.sleep(delay)

        results = list(results_by_input_id.values())
        summary = build_run_summary(
            results=results,
            source=source,
            target=target,
            wall_seconds=time.perf_counter() - started,
        )
        summary["results"] = results
        summary["batches"] = {"total": len(batches), "policy": asdict(policy), "items": batch_items}
        add_processing_throughput(summary, _processing_wall_seconds(batch_items))
        target_storage.write_json(target_storage.join(target, "_run_summary.json"), summary)
        logger.info(
            "cloud_batch_supervisor_completed documents=%s pages=%s wall_seconds=%.3f",
            summary.get("documents"),
            summary.get("pages"),
            summary["durations_seconds"]["wall"],
        )
        return summary


def _response_summary(response: dict[str, Any]) -> dict[str, Any]:
    summary_obj: object = response.get("summary", {})
    return cast(dict[str, Any], summary_obj) if isinstance(summary_obj, dict) else {}


def _summary_results(summary: dict[str, Any]) -> list[dict[str, Any]]:
    results_obj: object = summary.get("results", [])
    if not isinstance(results_obj, list):
        return []
    return [cast(dict[str, Any], item) for item in cast(list[Any], results_obj) if isinstance(item, dict)]


def _failed_batch_stats(
    target_storage: Any,
    target: str,
    documents: list[DocumentInput],
    config: OcrConfig,
    error: BaseException,
) -> list[dict[str, Any]]:
    stats: list[dict[str, Any]] = []
    for document in documents:
        output_paths = output_paths_for_document(target_storage, target, document, config)
        item = build_failed_stats(
            document=document,
            output_paths=output_paths,
            phase="modal_cloud_batch",
            error=error,
            total_seconds=0.0,
        )
        stats.append(item)
        target_storage.write_json(output_paths.stats, item)
    return stats


def _processing_wall_seconds(batch_items: list[dict[str, Any]]) -> float | None:
    values = [item.get("wall_seconds") for item in batch_items]
    seconds = [float(value) for value in values if isinstance(value, int | float)]
    return sum(seconds) if seconds else None


def _supervisor_batch_item(
    batch: DocumentBatch,
    status: str,
    summary: dict[str, Any] | None,
    error: BaseException | None = None,
) -> dict[str, Any]:
    durations = summary.get("durations_seconds", {}) if summary is not None else {}
    return {
        "batch_id": batch.batch_id,
        "documents": len(batch.documents),
        "bytes_estimate": batch.bytes_estimate,
        "pages_estimate": batch.pages_estimate,
        "status": status,
        "wall_seconds": durations.get("wall") if isinstance(durations, dict) else None,
        "throughput": summary.get("throughput") if summary is not None else None,
        "phase_seconds": summary.get("phase_seconds") if summary is not None else None,
        "ocr_client": summary.get("ocr_client") if summary is not None else None,
        "error": f"{type(error).__name__}: {error}" if error is not None else None,
    }
