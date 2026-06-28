"""cheap-ocr: cheap, fast single-GPU PDF OCR.

Co-locates the PP-DocLayoutV3 layout detector and the GLM-OCR recognizer (served
by an in-process vLLM OpenAI server with continuous batching) on a single GPU,
with an async orchestrator that keeps the GPU saturated. Runs on any GPU box and
ships thin launchers for Modal and RunPod.

The heavy engine objects are imported lazily so ``import cheap_ocr`` (and reading
:class:`OcrConfig`) works without torch/vLLM installed.
"""

from typing import TYPE_CHECKING

from .config import OcrConfig

if TYPE_CHECKING:
    from .engine import OcrEngine
    from .pipeline import run_documents

__all__ = ["OcrConfig", "OcrEngine", "run_documents"]


def __getattr__(name: str) -> object:
    """Lazily import GPU-heavy objects on first access."""
    if name == "OcrEngine":
        from .engine import OcrEngine

        return OcrEngine
    if name == "run_documents":
        from .pipeline import run_documents

        return run_documents
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
