# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false, reportAttributeAccessIssue=false, reportUnusedFunction=false, reportCallIssue=false
"""Modal entrypoints for the cheap-ocr pipeline.

``run`` reads local PDFs, ships their bytes to the single GPU container (which
renders, detects layout, OCRs, and formats), and writes results locally.
``run_cloud`` runs the whole pipeline inside the container against cloud storage.

    modal run -m cheap_ocr.launchers.modal_app::run --source ./input --target ./output
    modal run -m cheap_ocr.launchers.modal_app::run_cloud --source s3://in --target s3://out --detach
"""

import json
from typing import Any, cast

from ..config import GPU, OcrConfig
from ..settings import PdfRenderer
from ..stats import sanitize_layout_json
from ..storage.local import LocalStorage
from .modal_runtime import app
from .modal_workers import GpuWorker

__all__ = ["GpuWorker", "app", "run", "run_cloud"]


@app.local_entrypoint()
def run(
    source: str = "./input",
    target: str = "./output",
    force: bool = False,
    limit: int | None = None,
    max_pages: int | None = None,
    pdf_renderer: str = "pdfium",
    pdf_dpi: int = 100,
    max_tokens_text: int = 2048,
    max_tokens_formula: int = 2048,
    max_tokens_table: int = 4096,
    temperature: float = 0.0,
    top_p: float = 0.00001,
    max_inflight_pdfs: int = 16,
    ocr_request_concurrency: int = 512,
) -> None:
    """Run cheap-ocr over a local folder, writing outputs locally."""
    config = _config_from_args(
        force=force,
        max_pages=max_pages,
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
    storage = LocalStorage()
    documents = storage.list_pdfs(source)
    if limit is not None:
        documents = documents[: max(0, int(limit))]

    pending = [
        doc for doc in documents if force or not storage.exists(storage.join(target, f"{doc.output_stem}.stats.json"))
    ]
    skipped = len(documents) - len(pending)
    if not pending:
        print(json.dumps({"status": "nothing_to_do", "documents": len(documents), "skipped": skipped}))
        return

    items = [(doc.relative_path, storage.read_bytes(doc.uri)) for doc in pending]
    _print_runtime_note(len(items), skipped)

    response = GpuWorker().process_pdfs.remote(items, config.to_dict(), source, target)
    for entry in response.get("documents", []):
        _write_local_outputs(storage, target, entry, config)
    summary = response.get("summary", {})
    storage.write_json(storage.join(target, "_run_summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


@app.local_entrypoint()
def run_cloud(
    source: str,
    target: str,
    force: bool = False,
    limit: int | None = None,
    max_pages: int | None = None,
    pdf_renderer: str = "pdfium",
    pdf_dpi: int = 100,
    max_tokens_text: int = 2048,
    max_tokens_formula: int = 2048,
    max_tokens_table: int = 4096,
    temperature: float = 0.0,
    top_p: float = 0.00001,
    max_inflight_pdfs: int = 16,
    ocr_request_concurrency: int = 512,
    detach: bool = False,
) -> None:
    """Run cheap-ocr fully inside the container against cloud storage."""
    config = _config_from_args(
        force=force,
        max_pages=max_pages,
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
    if detach:
        call = GpuWorker().process_cloud.spawn(source, target, config.to_dict(), limit)
        print(json.dumps({"status": "submitted", "function_call_id": getattr(call, "object_id", None)}))
        return
    summary = GpuWorker().process_cloud.remote(source, target, config.to_dict(), limit)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _config_from_args(
    *,
    force: bool,
    max_pages: int | None,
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
        max_pages=max_pages,
        max_tokens_text=max_tokens_text,
        max_tokens_formula=max_tokens_formula,
        max_tokens_table=max_tokens_table,
        temperature=temperature,
        top_p=top_p,
        max_inflight_pdfs=max_inflight_pdfs,
        ocr_request_concurrency=ocr_request_concurrency,
    )


def _write_local_outputs(storage: LocalStorage, target: str, entry: dict[str, Any], config: OcrConfig) -> None:
    stem = str(entry.get("output_stem") or entry.get("relative_path") or "document")
    if config.output_markdown:
        storage.write_text(storage.join(target, f"{stem}.md"), str(entry.get("markdown") or ""))
    if config.output_json:
        storage.write_json(storage.join(target, f"{stem}.json"), sanitize_layout_json(entry.get("json") or []))
    stats = entry.get("stats")
    if isinstance(stats, dict):
        storage.write_json(storage.join(target, f"{stem}.stats.json"), stats)


def _print_runtime_note(pending: int, skipped: int) -> None:
    print(
        json.dumps(
            {
                "status": "starting_cheap_ocr_run",
                "pending_documents": pending,
                "skipped_documents": skipped,
                "gpu": GPU,
                "note": "Layout (PyTorch/ONNX) and GLM-OCR (vLLM online server) share one GPU. GPU/vLLM resources "
                "are set via CHEAP_OCR_* environment variables before modal run/deploy.",
            },
            ensure_ascii=False,
        )
    )
