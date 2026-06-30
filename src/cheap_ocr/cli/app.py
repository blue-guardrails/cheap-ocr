"""Command-line interface for cheap-ocr.

The default command runs the whole pipeline in-process on the current GPU box
(no provider SDK). SSH into a GPU instance, install the package, and run::

    cheap-ocr --source ./input --target ./output
    cheap-ocr --source s3://bucket/in --target s3://bucket/out --limit 100

The ``modal`` subcommand instead runs the Modal-backed workflow by shelling out
to ``modal run`` (install the ``cheap-ocr[modal]`` extra)::

    cheap-ocr modal --source ./input --target ./output           # batched Modal GPU workflow
    cheap-ocr modal --source s3://in --target s3://out --detach   # cloud run detached in Modal

Local paths and cloud URIs (``s3://``, ``gs://``, ``az://``) both work; install
the matching storage extra (``cheap-ocr[s3]`` etc.) for cloud URIs.
"""

import asyncio
import json
import shutil
import subprocess
from typing import Annotated

import typer

from cheap_ocr.config import OcrConfig
from cheap_ocr.config.workflow import PdfRenderer
from cheap_ocr.observability.logging import configure_logging

app = typer.Typer(
    add_completion=False,
    help=(
        "cheap, fast single-GPU PDF OCR. The default command runs the pipeline in-process on the local GPU; "
        "the 'modal' subcommand runs the Modal-backed workflow. Source/target may be local paths or cloud URIs."
    ),
)


@app.callback(invoke_without_command=True)
def run(
    ctx: typer.Context,
    source: Annotated[str, typer.Option(help="Local folder/file or cloud URI containing PDFs.")] = "./input",
    target: Annotated[str, typer.Option(help="Local folder or cloud URI for OCR outputs.")] = "./output",
    force: Annotated[bool, typer.Option(help="Overwrite existing per-document stats outputs.")] = False,
    limit: Annotated[int | None, typer.Option(help="Maximum number of incomplete PDFs to process.")] = None,
    pdf_renderer: Annotated[PdfRenderer, typer.Option(help="PDF renderer.")] = "pdfium",
    pdf_dpi: Annotated[int, typer.Option(help="PDF render DPI (100 is throughput-tuned).")] = 100,
    max_tokens_text: Annotated[int, typer.Option(help="Max generated tokens for text regions.")] = 2048,
    max_tokens_formula: Annotated[int, typer.Option(help="Max generated tokens for formulae.")] = 2048,
    max_tokens_table: Annotated[int, typer.Option(help="Max generated tokens for tables.")] = 4096,
    temperature: Annotated[float, typer.Option(help="Generation temperature.")] = 0.0,
    top_p: Annotated[float, typer.Option(help="Generation top_p.")] = 0.00001,
    max_inflight_pdfs: Annotated[int, typer.Option(help="Documents rendered/cropped concurrently.")] = 16,
    ocr_request_concurrency: Annotated[
        int, typer.Option(help="Concurrent OCR requests to the local vLLM server.")
    ] = 512,
) -> None:
    """Run single-GPU (co-located layout + OCR) PDF OCR on the local machine."""
    if ctx.invoked_subcommand is not None:
        return

    configure_logging()

    config = OcrConfig(
        overwrite=force,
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

    # Imported here (not at module load) so `cheap-ocr --help` works without the
    # GPU stack installed. This loads the layout model and starts the vLLM server
    # on each invocation, so it suits one-shot CLI runs; a long-lived worker
    # should reuse one OcrEngine instead.
    from cheap_ocr.runtime.engine import OcrEngine

    engine = OcrEngine()
    engine.start()
    try:
        summary = asyncio.run(engine.process_cloud(source, target, config, limit=limit))
    finally:
        engine.stop()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


@app.command()
def modal(
    source: Annotated[str, typer.Option(help="Local folder/file or cloud URI containing PDFs.")] = "./input",
    target: Annotated[str, typer.Option(help="Local folder or cloud URI for OCR outputs.")] = "./output",
    remote: Annotated[
        bool,
        typer.Option(help="Compatibility flag; Modal now always uses all-in-worker GPU batches."),
    ] = False,
    detach: Annotated[bool, typer.Option(help="Detach the run (cloud source and cloud target only).")] = False,
    force: Annotated[bool, typer.Option(help="Overwrite existing per-document stats outputs.")] = False,
    limit: Annotated[int | None, typer.Option(help="Maximum number of incomplete PDFs to process.")] = None,
    pdf_renderer: Annotated[PdfRenderer, typer.Option(help="PDF renderer.")] = "pdfium",
    pdf_dpi: Annotated[int, typer.Option(help="PDF render DPI (100 is throughput-tuned).")] = 100,
    max_tokens_text: Annotated[int, typer.Option(help="Max generated tokens for text regions.")] = 2048,
    max_tokens_formula: Annotated[int, typer.Option(help="Max generated tokens for formulae.")] = 2048,
    max_tokens_table: Annotated[int, typer.Option(help="Max generated tokens for tables.")] = 4096,
    temperature: Annotated[float, typer.Option(help="Generation temperature.")] = 0.0,
    top_p: Annotated[float, typer.Option(help="Generation top_p.")] = 0.00001,
    max_inflight_pdfs: Annotated[
        int, typer.Option(help="Documents rendered/cropped concurrently inside a batch.")
    ] = 32,
    ocr_request_concurrency: Annotated[int, typer.Option(help="Concurrent OCR requests to the vLLM server.")] = 1024,
    batch_docs: Annotated[int, typer.Option(help="Maximum PDFs per Modal GPU batch.")] = 64,
    batch_bytes_mb: Annotated[int, typer.Option(help="Approximate maximum input MB per Modal GPU batch.")] = 512,
    batch_retries: Annotated[int, typer.Option(help="Retries for a failed/preempted Modal GPU batch.")] = 3,
    batch_retry_backoff_seconds: Annotated[
        float, typer.Option(help="Initial retry backoff for failed batches.")
    ] = 10.0,
) -> None:
    """Run the Modal-backed batched all-in-worker workflow."""
    if shutil.which("modal") is None:
        raise typer.BadParameter(
            "The `modal` CLI is not installed. Install the Modal extra: pip install 'cheap-ocr[modal]'."
        )

    _ = remote  # Kept for CLI compatibility; both entrypoints use the batched all-worker path.
    entrypoint = "run_cloud" if detach else "run"
    command = ["modal", "run"]
    if detach:
        # Modal's own detach flag must appear before FUNC_REF; the later
        # `--detach` is the cheap-ocr entrypoint flag that submits the
        # non-preemptible cloud supervisor and returns immediately.
        command.append("--detach")
    command += ["-m", f"cheap_ocr.integrations.modal.app::{entrypoint}"]
    command += ["--source", source, "--target", target]
    if force:
        command.append("--force")
    if limit is not None:
        command += ["--limit", str(limit)]
    command += ["--pdf-renderer", pdf_renderer]
    command += ["--pdf-dpi", str(pdf_dpi)]
    command += ["--max-tokens-text", str(max_tokens_text)]
    command += ["--max-tokens-formula", str(max_tokens_formula)]
    command += ["--max-tokens-table", str(max_tokens_table)]
    command += ["--temperature", str(temperature)]
    command += ["--top-p", str(top_p)]
    command += ["--max-inflight-pdfs", str(max_inflight_pdfs)]
    command += ["--ocr-request-concurrency", str(ocr_request_concurrency)]
    command += ["--batch-docs", str(batch_docs)]
    command += ["--batch-bytes-mb", str(batch_bytes_mb)]
    command += ["--batch-retries", str(batch_retries)]
    command += ["--batch-retry-backoff-seconds", str(batch_retry_backoff_seconds)]
    if detach:
        command.append("--detach")

    result = subprocess.run(command, check=False)
    raise typer.Exit(code=result.returncode)


def main() -> None:
    """Run the cheap-ocr CLI (the ``cheap-ocr`` console script)."""
    app()


if __name__ == "__main__":
    main()
