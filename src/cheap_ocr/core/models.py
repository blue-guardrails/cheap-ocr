"""Serializable data models for cheap-ocr workflows and launchers."""

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image


def _empty_metadata() -> dict[str, Any]:
    """Return a typed empty metadata dict (keeps strict pyright happy)."""
    return {}


def _empty_region_counts() -> dict[str, int]:
    """Return a typed empty per-page region-count mapping (keeps strict pyright happy)."""
    return {}


@dataclass(slots=True)
class Page:
    """Rendered PDF page with its image dimensions."""

    page_index: int
    width: int
    height: int
    image: "Image.Image"


@dataclass(frozen=True, slots=True)
class PagePayload:
    """Serializable rendered page payload for provider RPC boundaries."""

    page_index: int
    width: int
    height: int
    image_format: str
    data: bytes


@dataclass(slots=True, frozen=True)
class Region:
    """Detected document region to OCR, skip, or format."""

    page_index: int
    region_index: int
    label: str
    task_type: str  # text | table | formula | skip
    bbox_2d: list[int]  # normalised [x1, y1, x2, y2], 0..1000
    score: float = 1.0


@dataclass(slots=True)
class PreparedRegion:
    """Region crop encoded as compressed image bytes for direct vLLM generation."""

    page_index: int
    region_index: int
    label: str
    task_type: str
    bbox_2d: list[int]
    image_bytes: bytes


@dataclass(slots=True)
class RecognizedRegion:
    """OCR result for one detected region."""

    page_index: int
    region_index: int
    label: str
    task_type: str
    bbox_2d: list[int]
    content: str | None
    score: float = 1.0
    ocr_status_code: int | None = None
    ocr_latency_ms: int | None = None
    ocr_usage: dict[str, int] | None = None


@dataclass(frozen=True, slots=True)
class PdfInput:
    """One in-memory PDF to OCR: its relative path and raw bytes."""

    relative_path: str
    data: bytes


@dataclass(frozen=True, slots=True)
class DocumentInput:
    """One source PDF discovered by a storage backend."""

    uri: str
    relative_path: str
    input_id: str
    metadata: dict[str, Any] = field(default_factory=_empty_metadata)

    @property
    def filename(self) -> str:
        """Return the input PDF file name."""
        return PurePosixPath(self.relative_path).name or PurePosixPath(self.uri).name

    @property
    def output_stem(self) -> str:
        """Return the relative output stem without the PDF suffix."""
        path = PurePosixPath(self.relative_path)
        suffix = path.suffix
        if suffix.lower() == ".pdf":
            return str(path.with_suffix(""))
        return str(path)


@dataclass(frozen=True, slots=True)
class OutputPaths:
    """Output paths for one OCR document."""

    markdown: str | None
    json: str | None
    stats: str


@dataclass(slots=True)
class TokenUsage:
    """Token counts for one document's OCR, named to match the API convention."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass(slots=True)
class DocumentTimings:
    """Per-phase wall-clock timings (seconds) for one document.

    Only ``total_seconds`` is always set; the per-phase fields are ``None`` for
    documents that skipped the pipeline (e.g. an empty PDF). ``render_seconds``
    and ``layout_seconds`` are end-to-end service-call timings; the queue/exec
    fields split those calls when the concrete service exposes detailed timing.
    """

    total_seconds: float
    wait_seconds: float | None = None
    read_seconds: float | None = None
    render_seconds: float | None = None
    render_queue_seconds: float | None = None
    render_exec_seconds: float | None = None
    layout_seconds: float | None = None
    layout_queue_seconds: float | None = None
    layout_exec_seconds: float | None = None
    prepare_seconds: float | None = None
    ocr_seconds: float | None = None
    format_seconds: float | None = None


@dataclass(slots=True)
class ResultSettings:
    """The effective settings one document was processed with."""

    pdf_renderer: str
    pdf_dpi: int
    layout_model: str
    layout_backend: str
    ocr_backend: str
    ocr_request_concurrency: int


@dataclass(slots=True)
class DocumentResult:
    """One document's OCR output produced by the orchestrator.

    This is the in-process result handed to stats building and output writing; it
    usually stays inside one Python process; provider launchers may convert it to
    transport-friendly payloads when crossing an RPC boundary.
    """

    filename: str
    page_count: int
    region_count: int
    ocr_region_count: int
    skipped_region_count: int
    json_result: list[list[dict[str, Any]]]
    markdown_result: str
    tokens: TokenUsage
    timings: DocumentTimings
    settings: ResultSettings
    # Keyed by page index (as a string); dynamic, so it stays a mapping.
    region_counts_by_page: dict[str, int] = field(default_factory=_empty_region_counts)


@dataclass(slots=True)
class ProcessedDoc:
    """One document's result and stats after the workflow finishes or skips."""

    document: DocumentInput
    output_paths: OutputPaths
    stats: dict[str, Any]
    result: DocumentResult | None
