"""User-facing per-run configuration for cheap-ocr."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

from cheap_ocr.config.workflow import PdfRenderer, WorkflowSettings


@dataclass(frozen=True, slots=True)
class OcrConfig:
    """User-facing configuration for one cheap-ocr run.

    GPU/runtime resource settings (GPU type, vLLM server flags, CPU cores) are
    read from ``CHEAP_OCR_*`` environment variables in :mod:`cheap_ocr.config.env`
    rather than from this object, because launchers evaluate them at import time.
    This config carries the orchestration and generation knobs that the running
    container reads at call time.

    Defaults are tuned for throughput on a single A100-40GB (see the project
    README): 100 DPI rendering and OCR request concurrency matched to vLLM's
    ``max_num_seqs``. Raise ``pdf_dpi`` if your documents need higher OCR
    accuracy than 100 DPI provides.
    """

    # Input/output behavior. # TODO: naming can be more clear, overwrite does not tell us much about what this flag does
    overwrite: bool = False
    output_markdown: bool = True
    output_json: bool = True

    # PDF rendering. PDFium is the permissive default; PyMuPDF is optional/AGPL.
    pdf_renderer: PdfRenderer = "pdfium"
    pdf_dpi: int = 100

    # Generation behavior.
    max_tokens_text: int = 2048
    max_tokens_formula: int = 2048
    max_tokens_table: int = 4096
    temperature: float = 0.0
    top_p: float = 0.00001

    # Concurrency. ``max_inflight_pdfs`` bounds how many documents are rendered,
    # laid out, and cropped at once. ``ocr_request_concurrency`` bounds how many
    # OCR requests are in flight against the local vLLM server at once; this is
    # what keeps the engine's continuous batcher fed. Keep it near
    # ``CHEAP_OCR_MAX_NUM_SEQS``.
    max_inflight_pdfs: int = 16
    ocr_request_concurrency: int = 1024

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> Self:
        """Create config from a serializable mapping."""
        valid = set(cls.__dataclass_fields__)
        clean = {key: item for key, item in dict(value).items() if key in valid and item is not None}
        return cls(**clean)

    def to_workflow_settings(self) -> WorkflowSettings:
        """Return internal document-workflow settings for this run.

        Layout runs on the same GPU as vLLM, so ``layout_device`` is CUDA.
        """
        return WorkflowSettings(
            pdf_renderer=self.pdf_renderer,
            pdf_dpi=self.pdf_dpi,
            layout_device="cuda",
            max_tokens_text=self.max_tokens_text,
            max_tokens_formula=self.max_tokens_formula,
            max_tokens_table=self.max_tokens_table,
            temperature=self.temperature,
            top_p=self.top_p,
        )

    def generation(self) -> dict[str, Any]:
        """Return generation settings for the OCR client."""
        return {
            "max_tokens_text": self.max_tokens_text,
            "max_tokens_formula": self.max_tokens_formula,
            "max_tokens_table": self.max_tokens_table,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
