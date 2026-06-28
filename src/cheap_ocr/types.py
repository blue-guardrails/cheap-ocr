"""Serializable data models for the Modal OCR SDK."""

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image


def _empty_metadata() -> dict[str, Any]:
    """Return a typed empty metadata dict (keeps strict pyright happy)."""
    return {}


@dataclass(slots=True)
class Page:
    """Rendered PDF page with its image dimensions."""

    page_index: int
    width: int
    height: int
    image: "Image.Image"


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
    image_format: str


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
class DocumentInput:
    """One source PDF discovered by a storage backend."""

    uri: str
    relative_path: str
    input_id: str
    metadata: dict[str, Any] = field(default_factory=_empty_metadata)

    @property
    def filename(self) -> str:
        """Return the input PDF file name."""
        return PurePosixPath(self.relative_path).name or PurePosixPath(self.uri).name or "document.pdf"

    @property
    def output_stem(self) -> str:
        """Return the relative output stem without the PDF suffix."""
        path = PurePosixPath(self.relative_path)
        suffix = path.suffix
        if suffix.lower() == ".pdf":
            return str(path.with_suffix(""))
        return str(path)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable document input mapping."""
        return {
            "uri": self.uri,
            "relative_path": self.relative_path,
            "input_id": self.input_id,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class OutputPaths:
    """Output paths for one OCR document."""

    markdown: str | None
    json: str | None
    stats: str

    def to_dict(self) -> dict[str, str | None]:
        """Return a JSON-serializable output path mapping."""
        return {
            "markdown": self.markdown,
            "json": self.json,
            "stats": self.stats,
        }
