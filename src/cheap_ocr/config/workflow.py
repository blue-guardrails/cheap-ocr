"""Internal document-workflow settings for cheap-ocr."""

import os
from dataclasses import dataclass
from typing import Any, Final, Literal

LAYOUT_MODEL: Final = "PaddlePaddle/PP-DocLayoutV3_safetensors"
"""Fixed layout model. The SDK is purpose-built for PP-DocLayoutV3."""

CROP_ENCODE_WORKERS: Final = int(os.environ.get("CHEAP_OCR_CROP_ENCODE_WORKERS", "8"))
"""Shared thread-pool size for crop/resize/compressed-image preparation."""

PdfRenderer = Literal["pdfium", "pymupdf"]

# TODO: looks like some vars here duplicate with env.py - e.g. LAYOUT_BATCH_SIZE
@dataclass(frozen=True, slots=True)
class WorkflowSettings:
    """Internal settings for one document OCR workflow."""

    # PDF rendering.
    pdf_renderer: PdfRenderer = "pdfium"
    pdf_dpi: int = 100
    pdf_max_side: int = 3500

    # Layout detection. The model is fixed because post-processing and task
    # mapping are designed specifically for PP-DocLayoutV3.
    layout_model: str = LAYOUT_MODEL
    layout_device: str = "cpu" # TODO: I believe this should be GPU
    layout_batch_size: int = 4
    layout_threshold: float = 0.3
    layout_threshold_by_class: dict[int | str, float] | None = None
    layout_unclip_ratio: Any | None = None
    torch_num_threads: int = 4

    # Region image processing. Crops are always JPEG-encoded for vLLM.
    jpeg_quality: int = 90
    min_pixels: int = 112 * 112
    max_pixels: int = 14 * 14 * 4 * 1280
    t_patch_size: int = 2
    patch_expand_factor: int = 1

    # Generation limits.
    max_tokens_text: int = 2048
    max_tokens_formula: int = 2048
    max_tokens_table: int = 4096
    temperature: float = 0.0
    top_p: float = 0.00001
