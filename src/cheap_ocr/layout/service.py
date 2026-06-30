"""Async wrapper around the GPU-co-located layout detector.

The detector (TensorRT/ONNX RT-DETR by default, or the PyTorch PP-DocLayoutV3)
shares the GPU with the vLLM OCR server. Its forward passes are serialized on a
single worker thread so two documents never run it concurrently, while the event
loop stays free to render PDFs, crop regions, and stream OCR requests.
"""

import asyncio
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

from PIL import Image

from cheap_ocr.config.env import LAYOUT_BACKEND, TRT_LAYOUT_CACHE
from cheap_ocr.config.workflow import WorkflowSettings
from cheap_ocr.core.models import Page, Region

logger = logging.getLogger(__name__)


class _Detector(Protocol):
    def detect_pages(self, pages: list[Page]) -> dict[int, list[Region]]: ...


def _build_detector(settings: WorkflowSettings) -> _Detector:
    if LAYOUT_BACKEND == "onnx":
        try:
            from cheap_ocr.layout.backends.onnx_trt import OnnxLayoutDetector, tensorrt_providers

            os.makedirs(TRT_LAYOUT_CACHE, exist_ok=True)
            providers = tensorrt_providers(
                TRT_LAYOUT_CACHE, opt_batch=settings.layout_batch_size, max_batch=settings.layout_batch_size
            )
            return OnnxLayoutDetector(providers=providers, batch_size=settings.layout_batch_size)
        except Exception as exc:
            logger.warning("onnx_layout_init_failed falling_back_to_transformers error=%s: %s", type(exc).__name__, exc)

    from cheap_ocr.layout.backends.transformers import get_layout_detector

    return get_layout_detector(settings)


class LayoutEngine:
    """Serialize layout detection on a single worker thread."""

    def __init__(self, settings: WorkflowSettings) -> None:
        """Initialize the engine and load the configured detector."""
        self._detector = _build_detector(settings)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="layout")

    @property
    def backend(self) -> str:
        """Return the active layout backend and, for ONNX, its execution providers."""
        active = getattr(self._detector, "active_providers", None)
        return f"{LAYOUT_BACKEND}:{active}" if active else LAYOUT_BACKEND

    def warmup(self) -> None:
        """Run one tiny forward pass to settle GPU memory / build the TRT engine before vLLM."""
        image = Image.new("RGB", (256, 256), color="white")
        page = Page(page_index=0, width=256, height=256, image=image)
        try:
            self._detector.detect_pages([page])
        except Exception as exc:  # pragma: no cover - warmup is best-effort.
            logger.warning("layout_warmup_failed error=%s: %s", type(exc).__name__, exc)
        finally:
            image.close()

    async def detect(self, pages: list[Page]) -> dict[int, list[Region]]:
        """Detect layout regions for one document's rendered pages."""
        regions, _timing = await self.detect_with_timing(pages)
        return regions

    async def detect_with_timing(self, pages: list[Page]) -> tuple[dict[int, list[Region]], dict[str, Any]]:
        """Detect layout regions and return queue/exec timing for diagnostics."""
        if not pages:
            return {}, {"queue": 0.0, "exec": 0.0, "wall": 0.0}
        loop = asyncio.get_running_loop()
        submitted = time.perf_counter()

        def _detect() -> tuple[dict[int, list[Region]], dict[str, Any]]:
            started = time.perf_counter()
            regions = self._detector.detect_pages(pages)
            finished = time.perf_counter()
            return regions, {"queue": started - submitted, "exec": finished - started, "wall": finished - submitted}

        return await loop.run_in_executor(self._executor, _detect)

    def close(self) -> None:
        """Shut down the layout worker thread."""
        self._executor.shutdown(wait=False)
