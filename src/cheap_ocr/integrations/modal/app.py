# pyright: reportAttributeAccessIssue=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUntypedFunctionDecorator=false
"""Modal entrypoint for cheap-ocr.

Both run modes drive the same batch supervisor; they differ only in where
batches are prepared and stored:

* Default: the local machine supervises the batches. Local-source PDFs are
  uploaded batch-by-batch; cloud-source PDFs are listed/read inside Modal via
  Modal secrets so they do not bounce through the caller. Outputs are written by
  the worker for a cloud target, or returned and written locally for a local one.
* ``--detach`` (cloud source and target only): a non-preemptible Modal
  supervisor pulls batches from cloud storage and the call returns immediately.
"""

import asyncio
import json
import logging
import time
from pathlib import PurePosixPath
from typing import Any, cast
from urllib.parse import urlparse

from cheap_ocr.config import OcrConfig
from cheap_ocr.config.workflow import PdfRenderer
from cheap_ocr.core.models import DocumentInput, PdfInput
from cheap_ocr.integrations.modal.runtime import app
from cheap_ocr.integrations.modal.workers import GpuWorker, StorageWorker
from cheap_ocr.observability.logging import configure_logging
from cheap_ocr.output.persistence import output_paths_for_stem
from cheap_ocr.output.stats import add_write_duration, sanitize_layout_json
from cheap_ocr.storage import Storage, resolve_storage
from cheap_ocr.workflow.planning import BatchPolicy, DocumentBatch, select_active_documents
from cheap_ocr.workflow.supervisor import batch_summary, failed_batch_stats, summary_results, supervise_batches

logger = logging.getLogger(__name__)

__all__ = ["GpuWorker", "StorageWorker", "app", "run"]


@app.local_entrypoint()
def run(
    source: str = "./input",
    target: str = "./output",
    force: bool = False,
    limit: int | None = None,
    pdf_renderer: str = "pdfium",
    pdf_dpi: int = 100,
    max_tokens_text: int = 2048,
    max_tokens_formula: int = 2048,
    max_tokens_table: int = 4096,
    temperature: float = 0.0,
    top_p: float = 0.00001,
    max_inflight_pdfs: int = 32,
    ocr_request_concurrency: int = 1024,
    batch_docs: int = 64,
    batch_bytes_mb: int = 512,
    batch_retries: int = 3,
    batch_retry_backoff_seconds: float = 10.0,
    detach: bool = False,
) -> None:
    """Run cheap-ocr on Modal with resumable all-in-worker batches.

    With ``--detach`` (cloud source and target only) a non-preemptible Modal
    supervisor pulls batches from cloud storage and the call returns immediately;
    otherwise the local machine supervises the batches.
    """
    configure_logging()
    config = OcrConfig(
        overwrite=force,
        pdf_renderer=cast(PdfRenderer, pdf_renderer),
        pdf_dpi=pdf_dpi,
        max_tokens_text=max_tokens_text,
        max_tokens_formula=max_tokens_formula,
        max_tokens_table=max_tokens_table,
        temperature=temperature,
        top_p=top_p,
        max_inflight_pdfs=max_inflight_pdfs,
        ocr_request_concurrency=ocr_request_concurrency,
    )
    policy = BatchPolicy(
        max_docs=max(1, batch_docs),
        max_bytes=max(1, batch_bytes_mb) * 1024 * 1024,
        retries=max(0, batch_retries),
        retry_backoff_seconds=max(0.0, batch_retry_backoff_seconds),
    )

    if detach:
        if _is_local(source) or _is_local(target):
            raise ValueError("--detach requires both --source and --target to be cloud storage URIs")
        call = StorageWorker().run_detached.spawn(source, target, config, limit, policy)
        print(json.dumps({"status": "submitted", "function_call_id": getattr(call, "object_id", None)}))
        return

    summary = asyncio.run(_supervise_locally(source, target, config, limit, policy))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


async def _supervise_locally(
    source: str,
    target: str,
    config: OcrConfig,
    limit: int | None,
    policy: BatchPolicy,
) -> dict[str, Any]:
    """Supervise batches from the local machine, farming each to a GPU worker."""
    source_is_local = _is_local(source)
    target_is_local = _is_local(target)
    documents = _list_documents(source, source_is_local)
    active, counts = _select_active(target, target_is_local, documents, config, limit)

    worker = GpuWorker()
    # Cloud target storage is never constructed locally (its credentials live in
    # Modal secrets); the worker writes outputs and StorageWorker writes summaries.
    source_storage = resolve_storage(source) if source_is_local else None
    target_storage = resolve_storage(target) if target_is_local else None
    write_in_worker = not target_is_local
    return_outputs = target_is_local

    async def run_batch_fn(
        batch_documents: list[DocumentInput], batch: DocumentBatch
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if source_is_local:
            if source_storage is None:
                raise RuntimeError("source_storage is required for local-source batches")
            items = await asyncio.to_thread(_read_pdf_items, source_storage, batch_documents)
            response = await asyncio.to_thread(
                worker.process_pdfs.remote,
                items,
                config,
                source,
                target,
                write_in_worker,
                batch.batch_id,
                write_in_worker,
                return_outputs,
            )
        else:
            response = await asyncio.to_thread(
                worker.process_cloud_batch.remote,
                batch_documents,
                source,
                target,
                config,
                batch.batch_id,
                write_in_worker,
                return_outputs,
            )
        summary = batch_summary(response)
        if target_is_local:
            if target_storage is None:
                raise RuntimeError("target_storage is required for local-target batches")
            return summary, _write_local_outputs(target_storage, target, response, config)
        return summary, summary_results(summary)

    def failed_stats_fn(batch_documents: list[DocumentInput], error: BaseException) -> list[dict[str, Any]]:
        return failed_batch_stats(
            storage=target_storage or resolve_storage(target),
            target=target,
            documents=batch_documents,
            config=config,
            error=error,
            phase="modal_batch",
            write=target_is_local,
        )

    def persist_summary_fn(summary: dict[str, Any]) -> None:
        if target_storage is not None:
            target_storage.write_json(target_storage.join(target, "_run_summary.json"), summary)
        else:
            StorageWorker().write_run_summary.remote(target, summary)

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


def _read_pdf_items(storage: Storage, documents: list[DocumentInput]) -> list[PdfInput]:
    return [
        PdfInput(relative_path=document.relative_path, data=storage.read_bytes(document.uri)) for document in documents
    ]


def _list_documents(source: str, source_is_local: bool) -> list[DocumentInput]:
    if source_is_local:
        return resolve_storage(source).list_pdfs(source)
    return StorageWorker().list_pdfs.remote(source)


def _select_active(
    target: str,
    target_is_local: bool,
    documents: list[DocumentInput],
    config: OcrConfig,
    limit: int | None,
) -> tuple[list[DocumentInput], dict[str, int]]:
    if target_is_local:
        return select_active_documents(resolve_storage(target), target, documents, config, limit)
    response = StorageWorker().filter_active.remote(documents, target, config, limit)
    response_documents: object = response.get("documents", [])
    response_counts: object = response.get("counts", {})
    active = (
        [doc for doc in response_documents if isinstance(doc, DocumentInput)]
        if isinstance(response_documents, list)
        else []
    )
    counts = cast(dict[str, int], response_counts) if isinstance(response_counts, dict) else {}
    return active, counts


def _write_local_outputs(
    storage: Storage, target: str, response: dict[str, Any], config: OcrConfig
) -> list[dict[str, Any]]:
    """Write worker-returned outputs to the local target and return their stats."""
    stats: list[dict[str, Any]] = []
    for entry in response.get("documents", []):
        if not isinstance(entry, dict):
            continue
        stem = _entry_output_stem(entry)
        output_paths = output_paths_for_stem(storage, target, stem, config)
        doc_stats = entry.get("stats")
        if not isinstance(doc_stats, dict):
            continue
        written = dict(doc_stats)
        write_started = time.perf_counter()
        if written.get("status") == "succeeded":
            if output_paths.markdown is not None:
                storage.write_text(output_paths.markdown, str(entry.get("markdown") or ""))
            if output_paths.json is not None:
                storage.write_json(output_paths.json, sanitize_layout_json(entry.get("json") or []))
        add_write_duration(written, time.perf_counter() - write_started)
        output = written.get("output")
        paths = {"markdown": output_paths.markdown, "json": output_paths.json, "stats": output_paths.stats}
        if isinstance(output, dict):
            output.update(paths)
        else:
            written["output"] = paths
        storage.write_json(output_paths.stats, written)
        stats.append(written)
    return stats


def _entry_output_stem(entry: dict[str, Any]) -> str:
    raw = str(entry.get("output_stem") or entry.get("relative_path") or "document")
    path = PurePosixPath(raw)
    if path.suffix.lower() == ".pdf":
        return str(path.with_suffix(""))
    return raw


def _is_local(uri: str) -> bool:
    return urlparse(str(uri)).scheme.lower() in {"", "file"}
