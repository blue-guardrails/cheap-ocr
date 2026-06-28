"""Bare-metal CLI for cheap-ocr.

Runs the whole pipeline in-process on the current GPU box (no provider SDK).
SSH into a GPU instance, install the package, and run::

    cheap-ocr --source ./input --target ./output
    cheap-ocr --source s3://bucket/in --target s3://bucket/out --limit 100

Local paths and cloud URIs (``s3://``, ``gs://``, ``az://``) both work; install
the matching storage extra (``cheap-ocr[s3]`` etc.) for cloud URIs.
"""

import argparse
import json
from collections.abc import Sequence
from typing import cast

from .config import OcrConfig
from .settings import PdfRenderer


def main(argv: Sequence[str] | None = None) -> None:
    """Run single-GPU (co-located layout + OCR) PDF OCR on the local machine."""
    parser = argparse.ArgumentParser(description="Run single-GPU (co-located layout + OCR) PDF OCR on this GPU box.")
    parser.add_argument("--source", default="./input", help="Local folder/file or cloud URI containing PDFs.")
    parser.add_argument("--target", default="./output", help="Local folder or cloud URI for OCR outputs.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing per-document stats outputs.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of PDFs to process.")
    parser.add_argument("--max-pages", type=int, default=None, help="Maximum pages per PDF.")
    parser.add_argument("--pdf-renderer", choices=["pdfium", "pymupdf"], default="pdfium", help="PDF renderer.")
    parser.add_argument("--pdf-dpi", type=int, default=100, help="PDF render DPI (100 is throughput-tuned).")
    parser.add_argument("--max-tokens-text", type=int, default=2048, help="Max generated tokens for text regions.")
    parser.add_argument("--max-tokens-formula", type=int, default=2048, help="Max generated tokens for formulae.")
    parser.add_argument("--max-tokens-table", type=int, default=4096, help="Max generated tokens for tables.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Generation temperature.")
    parser.add_argument("--top-p", type=float, default=0.00001, help="Generation top_p.")
    parser.add_argument("--max-inflight-pdfs", type=int, default=16, help="Documents rendered/cropped concurrently.")
    parser.add_argument(
        "--ocr-request-concurrency", type=int, default=512, help="Concurrent OCR requests to the local vLLM server."
    )
    args = parser.parse_args(argv)

    # Imported here (not at module load) so `cheap-ocr --help` works without the
    # GPU stack installed.
    from .pipeline import run_documents

    config = OcrConfig(
        overwrite=bool(args.force),
        pdf_renderer=cast(PdfRenderer, args.pdf_renderer),
        pdf_dpi=int(args.pdf_dpi),
        max_pages=args.max_pages,
        max_tokens_text=int(args.max_tokens_text),
        max_tokens_formula=int(args.max_tokens_formula),
        max_tokens_table=int(args.max_tokens_table),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        max_inflight_pdfs=int(args.max_inflight_pdfs),
        ocr_request_concurrency=int(args.ocr_request_concurrency),
    )
    summary = run_documents(args.source, args.target, config, limit=args.limit)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
