"""cheap-ocr: cheap, fast single-GPU PDF OCR.

Co-locates the PP-DocLayoutV3 layout detector and the GLM-OCR recognizer (served
by an in-process vLLM OpenAI server with continuous batching) on a single GPU,
with an async orchestrator that keeps the GPU saturated. Runs on any GPU box and
ships a thin launcher for Modal.

The heavy engine objects are imported lazily so ``import cheap_ocr`` (and reading
:class:`OcrConfig`) works without torch/vLLM installed.
"""

from typing import TYPE_CHECKING

from cheap_ocr.config import OcrConfig

if TYPE_CHECKING:
    from cheap_ocr.runtime.engine import OcrEngine

__all__ = ["OcrConfig", "OcrEngine"]


def __getattr__(name: str) -> object:
    """Lazily import GPU-heavy objects on first access.

    Importing :class:`OcrEngine` pulls in the GPU stack (torch/vLLM via
    :mod:`cheap_ocr.runtime.engine`), so it is deferred to first access (PEP 562).
    This keeps ``import cheap_ocr`` and reading :class:`OcrConfig` working without
    those heavy, Linux/GPU-only dependencies installed.
    """
    if name == "OcrEngine":
        from cheap_ocr.runtime.engine import OcrEngine

        return OcrEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
