"""Internal document-workflow settings for cheap-ocr."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, Final, Literal, Self

LAYOUT_MODEL: Final = "PaddlePaddle/PP-DocLayoutV3_safetensors"
"""Fixed layout model. The SDK is purpose-built for PP-DocLayoutV3."""

OCR_MODEL: Final = "zai-org/GLM-OCR"
"""Default OCR model used by the Modal vLLM worker."""

CROP_ENCODE_WORKERS: Final = 8
"""Fixed thread-pool size for crop/resize/compressed-image preparation."""

PdfRenderer = Literal["pdfium", "pymupdf"]


@dataclass(frozen=True, slots=True)
class WorkflowSettings:
    """Internal settings for one document OCR workflow."""

    # PDF rendering.
    pdf_renderer: PdfRenderer = "pdfium"
    pdf_dpi: int = 200
    pdf_max_side: int = 3500
    pdf_max_pages: int | None = None

    # Layout detection. The model is fixed because post-processing and task
    # mapping are designed specifically for PP-DocLayoutV3.
    layout_model: str = LAYOUT_MODEL
    layout_device: str = "cpu"
    layout_batch_size: int = 8
    layout_threshold: float = 0.3
    layout_threshold_by_class: dict[int | str, float] | None = None
    layout_unclip_ratio: Any | None = None
    torch_num_threads: int = 4

    # Rendered page transport to the remote layout worker.
    layout_image_format: str = "JPEG"
    layout_jpeg_quality: int = 90

    # Region image processing.
    image_format: str = "JPEG"
    jpeg_quality: int = 90
    min_pixels: int = 112 * 112
    max_pixels: int = 14 * 14 * 4 * 1280
    t_patch_size: int = 2
    patch_expand_factor: int = 1

    # Client-side OCR grouping.
    vllm_batch_size: int = 2048
    vllm_submit_concurrency: int = 64

    # Generation limits.
    max_tokens_text: int = 2048
    max_tokens_formula: int = 2048
    max_tokens_table: int = 4096
    temperature: float = 0.0
    top_p: float = 0.00001

    def with_overrides(self, overrides: Mapping[str, Any] | None) -> Self:
        """Return a copy with non-None valid override values applied."""
        if not overrides:
            return self
        valid = set(self.__dataclass_fields__) - {"layout_model"}
        clean = {key: value for key, value in dict(overrides).items() if key in valid and value is not None}
        return replace(self, **clean)

    def to_dict(self) -> dict[str, Any]:
        """Return a Modal-serializable settings mapping."""
        return asdict(self)
