# pyright: reportAttributeAccessIssue=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUntypedFunctionDecorator=false
"""Modal entrypoints for cheap-ocr.

The Modal path uses a local supervisor plus all-in-worker GPU batches. Local
sources are uploaded batch-by-batch. Cloud sources are listed/read inside Modal
using Modal secrets, so PDFs do not bounce through the caller's machine. Outputs
are written by the worker when the target is cloud storage, or returned to the
caller when the target is local.
"""

import json
import logging
import time
from dataclasses import asdict
from pathlib import PurePosixPath
from typing import Any, cast
from urllib.parse import urlparse

from cheap_ocr.config import OcrConfig
from cheap_ocr.config.workflow import PdfRenderer
from cheap_ocr.core.models import DocumentInput, PdfInput
from cheap_ocr.integrations.modal.runtime import GPU, app
from cheap_ocr.integrations.modal.workers import GpuWorker, StorageWorker
from cheap_ocr.observability.logging import configure_logging
from cheap_ocr.output.persistence import output_paths_for_document
from cheap_ocr.output.stats import (
    add_processing_throughput,
    build_failed_stats,
    build_run_summary,
    sanitize_layout_json,
)
from cheap_ocr.storage import resolve_storage
from cheap_ocr.storage.base import Storage
from cheap_ocr.workflow.planning import (
    BatchPolicy,
    DocumentBatch,
    plan_document_batches,
    select_active_documents,
)

logger = logging.getLogger(__name__)

__all__ = ["GpuWorker", "StorageWorker", "app", "run", "run_cloud"]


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
) -> None:
    """Run cheap-ocr on Modal with resumable all-in-worker batches."""
    config = _config_from_args(
        force=force,
        pdf_renderer=pdf_renderer,
        pdf_dpi=pdf_dpi,
        max_tokens_text=max_tokens_text,
        max_tokens_formula=max_tokens_formula,
        max_tokens_table=max_tokens_table,
        temperature=temperature,
        top_p=top_p,
        max_inflight_pdfs=max_inflight_pdfs,
        ocr_request_concurrency=ocr_request_concurrency,
    )
    policy = _batch_policy_from_args(
        batch_docs=batch_docs,
        batch_bytes_mb=batch_bytes_mb,
        batch_retries=batch_retries,
        batch_retry_backoff_seconds=batch_retry_backoff_seconds,
    )
    configure_logging()
    summary = _run_batched_modal(source, target, config, limit, policy)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


@app.local_entrypoint()
def run_cloud(
    source: str,
    target: str,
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
    """Backward-compatible remote entrypoint.

    Non-detached execution uses the same batched supervisor as :func:`run`.
    Detached execution is only supported for cloud-source/cloud-target runs,
    where the GPU worker can read and write storage entirely from Modal secrets.
    """
    config = _config_from_args(
        force=force,
        pdf_renderer=pdf_renderer,
        pdf_dpi=pdf_dpi,
        max_tokens_text=max_tokens_text,
        max_tokens_formula=max_tokens_formula,
        max_tokens_table=max_tokens_table,
        temperature=temperature,
        top_p=top_p,
        max_inflight_pdfs=max_inflight_pdfs,
        ocr_request_concurrency=ocr_request_concurrency,
    )
    policy = _batch_policy_from_args(
        batch_docs=batch_docs,
        batch_bytes_mb=batch_bytes_mb,
        batch_retries=batch_retries,
        batch_retry_backoff_seconds=batch_retry_backoff_seconds,
    )
    configure_logging()

    if detach:
        if _is_local_uri(source) or _is_local_uri(target):
            raise ValueError("--detach requires both --source and --target to be cloud storage URIs")
        call = StorageWorker().process_cloud_batches.spawn(source, target, config, limit, policy)
        print(json.dumps({"status": "submitted", "function_call_id": getattr(call, "object_id", None)}))
        return

    summary = _run_batched_modal(source, target, config, limit, policy)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _config_from_args( # TODO: this should be inlined
    *,
    force: bool,
    pdf_renderer: str,
    pdf_dpi: int,
    max_tokens_text: int,
    max_tokens_formula: int,
    max_tokens_table: int,
    temperature: float,
    top_p: float,
    max_inflight_pdfs: int,
    ocr_request_concurrency: int,
) -> OcrConfig:
    return OcrConfig(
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


def _batch_policy_from_args( # TODO: inline
    *,
    batch_docs: int,
    batch_bytes_mb: int,
    batch_retries: int,
    batch_retry_backoff_seconds: float,
) -> BatchPolicy:
    return BatchPolicy(
        max_docs=max(1, int(batch_docs)),
        max_bytes=max(1, int(batch_bytes_mb)) * 1024 * 1024,
        retries=max(0, int(batch_retries)),
        retry_backoff_seconds=max(0.0, float(batch_retry_backoff_seconds)),
    )


def _run_batched_modal(
    source: str,
    target: str,
    config: OcrConfig,
    limit: int | None,
    policy: BatchPolicy,
) -> dict[str, Any]:
    """Run a resumable local-supervised Modal batch workflow."""
    source_is_local = _is_local_uri(source)
    target_is_local = _is_local_uri(target)
    documents = _list_source_documents(source, source_is_local)
    active, counts = _filter_active_documents(target, target_is_local, documents, config, limit)
    batches = plan_document_batches(active, policy)
    _print_batched_runtime_note(counts, len(batches), source_is_local, target_is_local, policy)

    if not active:
        summary = _empty_summary(source, target, counts)
        _persist_run_summary(target, target_is_local, summary)
        return summary

    worker = GpuWorker()
    source_storage = resolve_storage(source) if source_is_local else None
    target_storage = resolve_storage(target) if target_is_local else None
    run_started = time.perf_counter()
    results_by_input_id: dict[str, dict[str, Any]] = {}
    batch_summaries: list[dict[str, Any]] = []

    for batch in batches:
        try:
            response = _run_batch_with_retries(
                worker=worker,
                source_storage=source_storage,
                target_storage=target_storage,
                source=source,
                target=target,
                source_is_local=source_is_local,
                target_is_local=target_is_local,
                batch=batch,
                config=config,
                policy=policy,
            )
        except Exception as exc:
            failed_stats = _failed_batch_stats(batch.documents, target, target_storage, config, exc)
            for stats in failed_stats:
                results_by_input_id[str(stats.get("input_id"))] = stats
            continue

        summary = response.get("summary", {})
        if isinstance(summary, dict):
            batch_summaries.append(_compact_batch_summary(summary, batch))

        for stats in _extract_and_persist_response_stats(response, target, target_is_local, target_storage, config):
            input_id = stats.get("input_id")
            if isinstance(input_id, str):
                results_by_input_id[input_id] = stats

    results = list(results_by_input_id.values())
    summary = build_run_summary(
        results=results,
        source=source,
        target=target,
        wall_seconds=time.perf_counter() - run_started,
    )
    summary["results"] = results
    summary["batches"] = {
        "total": len(batches),
        "policy": asdict(policy),
        "items": batch_summaries,
    }
    add_processing_throughput(summary, _processing_wall_seconds(batch_summaries))
    _persist_run_summary(target, target_is_local, summary)
    return summary


def _list_source_documents(source: str, source_is_local: bool) -> list[DocumentInput]:
    if source_is_local:
        return resolve_storage(source).list_pdfs(source)
    return StorageWorker().list_pdfs.remote(source)


def _filter_active_documents(
    target: str,
    target_is_local: bool,
    documents: list[DocumentInput],
    config: OcrConfig,
    limit: int | None,
) -> tuple[list[DocumentInput], dict[str, int]]:
    if target_is_local:
        target_storage = resolve_storage(target)
        return select_active_documents(target_storage, target, documents, config, limit)
    response = StorageWorker().filter_active.remote(documents, target, config, limit)
    response_documents: object = response.get("documents", [])
    response_counts: object = response.get("counts", {})
    return (
        [document for document in response_documents if isinstance(document, DocumentInput)]
        if isinstance(response_documents, list)
        else [],
        cast(dict[str, int], response_counts) if isinstance(response_counts, dict) else {},
    )


def _run_batch_with_retries(
    *,
    worker: GpuWorker,
    source_storage: Storage | None,
    target_storage: Storage | None,
    source: str,
    target: str,
    source_is_local: bool,
    target_is_local: bool,
    batch: DocumentBatch,
    config: OcrConfig,
    policy: BatchPolicy,
) -> dict[str, Any]:
    last_error: BaseException | None = None
    for attempt in range(policy.retries + 1):
        try:
            return _call_batch(
                worker=worker,
                source_storage=source_storage,
                source=source,
                target=target,
                source_is_local=source_is_local,
                target_is_local=target_is_local,
                batch=batch,
                config=config,
            )
        except Exception as exc:
            last_error = exc
            if attempt >= policy.retries:
                break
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
            time.sleep(delay)
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"unreachable retry state for {batch.batch_id}")


def _call_batch(
    *,
    worker: GpuWorker,
    source_storage: Storage | None,
    source: str,
    target: str,
    source_is_local: bool,
    target_is_local: bool,
    batch: DocumentBatch,
    config: OcrConfig,
) -> dict[str, Any]:
    write_outputs_in_worker = not target_is_local
    return_outputs = target_is_local
    if source_is_local:
        if source_storage is None:
            raise RuntimeError("source_storage is required for local-source batches")
        items = [
            PdfInput(relative_path=document.relative_path, data=source_storage.read_bytes(document.uri))
            for document in batch.documents
        ]
        return worker.process_pdfs.remote(
            items,
            config,
            source,
            target,
            write_outputs_in_worker,
            batch.batch_id,
            write_outputs_in_worker,
            return_outputs,
        )
    return worker.process_cloud_batch.remote(
        batch.documents,
        source,
        target,
        config,
        batch.batch_id,
        write_outputs_in_worker,
        return_outputs,
    )


def _extract_and_persist_response_stats(
    response: dict[str, Any],
    target: str,
    target_is_local: bool,
    target_storage: Storage | None,
    config: OcrConfig,
) -> list[dict[str, Any]]:
    if target_is_local:
        if target_storage is None:
            raise RuntimeError("target_storage is required for local-target batches")
        stats: list[dict[str, Any]] = []
        for entry in response.get("documents", []):
            if isinstance(entry, dict):
                written = _write_returned_outputs(target_storage, target, entry, config)
                if written is not None:
                    stats.append(written)
        return stats

    summary = response.get("summary", {})
    results = summary.get("results", []) if isinstance(summary, dict) else []
    return [cast(dict[str, Any], item) for item in results if isinstance(item, dict)]


def _write_returned_outputs(
    storage: Storage, target: str, entry: dict[str, Any], config: OcrConfig
) -> dict[str, Any] | None:
    stem = _entry_output_stem(entry)
    markdown_path = storage.join(target, f"{stem}.md") if config.output_markdown else None
    json_path = storage.join(target, f"{stem}.json") if config.output_json else None
    stats_path = storage.join(target, f"{stem}.stats.json")
    stats = entry.get("stats")
    succeeded = isinstance(stats, dict) and stats.get("status") == "succeeded"
    if succeeded:
        if markdown_path is not None:
            storage.write_text(markdown_path, str(entry.get("markdown") or ""))
        if json_path is not None:
            storage.write_json(json_path, sanitize_layout_json(entry.get("json") or []))
    if isinstance(stats, dict):
        written_stats = dict(stats)
        output = written_stats.get("output")
        if isinstance(output, dict):
            output.update({"markdown": markdown_path, "json": json_path, "stats": stats_path})
        else:
            written_stats["output"] = {"markdown": markdown_path, "json": json_path, "stats": stats_path}
        storage.write_json(stats_path, written_stats)
        return written_stats
    return None


def _failed_batch_stats(
    documents: list[DocumentInput],
    target: str,
    target_storage: Storage | None,
    config: OcrConfig,
    error: BaseException,
) -> list[dict[str, Any]]:
    storage = target_storage or resolve_storage(target)
    stats: list[dict[str, Any]] = []
    for document in documents:
        output_paths = output_paths_for_document(storage, target, document, config)
        item = build_failed_stats(
            document=document,
            output_paths=output_paths,
            phase="modal_batch",
            error=error,
            total_seconds=0.0,
        )
        stats.append(item)
        if target_storage is not None:
            target_storage.write_json(output_paths.stats, item)
    return stats


def _compact_batch_summary(summary: dict[str, Any], batch: DocumentBatch) -> dict[str, Any]: # TODO: inline
    return {
        "batch_id": batch.batch_id,
        "documents": len(batch.documents),
        "bytes_estimate": batch.bytes_estimate,
        "pages_estimate": batch.pages_estimate,
        "status": summary.get("status"),
        "wall_seconds": (summary.get("durations_seconds") or {}).get("wall")
        if isinstance(summary.get("durations_seconds"), dict)
        else None,
        "throughput": summary.get("throughput"),
        "phase_seconds": summary.get("phase_seconds"),
        "ocr_client": summary.get("ocr_client"),
    }


def _processing_wall_seconds(batch_items: list[dict[str, Any]]) -> float | None:
    values = [item.get("wall_seconds") for item in batch_items]
    seconds = [float(value) for value in values if isinstance(value, int | float)]
    return sum(seconds) if seconds else None


def _persist_run_summary(target: str, target_is_local: bool, summary: dict[str, Any]) -> None:
    if target_is_local:
        storage = resolve_storage(target)
        storage.write_json(storage.join(target, "_run_summary.json"), summary)
        return
    StorageWorker().write_run_summary.remote(target, summary)


def _empty_summary(source: str, target: str, counts: dict[str, int]) -> dict[str, Any]:
    summary = build_run_summary(results=[], source=source, target=target, wall_seconds=0.0)
    summary["documents"] = {
        "total": counts.get("completed_documents", 0),
        "succeeded": 0,
        "failed": 0,
        "skipped": counts.get("completed_documents", 0),
    }
    summary["results"] = []
    summary["batches"] = {"total": 0}
    return summary


def _entry_output_stem(entry: dict[str, Any]) -> str:
    raw = str(entry.get("output_stem") or entry.get("relative_path") or "document")
    path = PurePosixPath(raw)
    if path.suffix.lower() == ".pdf":
        return str(path.with_suffix(""))
    return raw


def _is_local_uri(uri: str) -> bool: # TODO: inline
    return urlparse(str(uri)).scheme.lower() in {"", "file"}


def _print_batched_runtime_note( # TODO: inline
    counts: dict[str, int],
    batch_count: int,
    source_is_local: bool,
    target_is_local: bool,
    policy: BatchPolicy,
) -> None:
    logger.info(
        "starting_cheap_ocr_batched_modal_run total_documents=%d pending_documents=%d completed_documents=%d "
        "remaining_pending_documents=%d batches=%d gpu=%s source_mode=%s target_mode=%s batch_policy=%s",
        counts.get("total_documents", 0),
        counts.get("pending_documents", 0),
        counts.get("completed_documents", 0),
        counts.get("remaining_pending_documents", 0),
        batch_count,
        GPU,
        "local_upload_batches" if source_is_local else "cloud_refs_modal_reads",
        "local_returned_outputs" if target_is_local else "cloud_worker_writes",
        asdict(policy),
    )
