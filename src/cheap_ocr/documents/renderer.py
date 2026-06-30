"""Serialized PDF rendering for the single-GPU pipeline.

PDFium (``pypdfium2``) is NOT thread-safe: concurrent calls from multiple threads
corrupt its global state and crash the process with a native SIGSEGV. All PDF
rendering is therefore funneled through a single dedicated worker thread. This
does not bottleneck the pipeline: rendering is far faster than the GPU-bound
layout+OCR stages, and benchmarking a process-pool renderer showed no throughput
gain (the limiter is the shared GPU / serialized layout feed, not rendering).
"""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from cheap_ocr.config.workflow import WorkflowSettings
from cheap_ocr.core.models import Page
from cheap_ocr.documents.pdf import render_pdf_pages


class RenderEngine:
    """Serialize PDF rendering on a single worker thread (PDFium is not thread-safe)."""

    def __init__(self) -> None:
        """Create the single-thread render executor."""
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="render")

    async def render(self, pdf_bytes: bytes, settings: WorkflowSettings) -> list[Page]:
        """Render all pages of one PDF on the dedicated render thread."""
        pages, _timing = await self.render_with_timing(pdf_bytes, settings)
        return pages

    async def render_with_timing(
        self, pdf_bytes: bytes, settings: WorkflowSettings
    ) -> tuple[list[Page], dict[str, Any]]:
        """Render all pages and return queue/exec timing for diagnostics."""
        loop = asyncio.get_running_loop()
        submitted = time.perf_counter()

        def _render() -> tuple[list[Page], dict[str, Any]]:
            started = time.perf_counter()
            pages = render_pdf_pages(
                pdf_bytes,
                settings.pdf_dpi,
                settings.pdf_max_side,
                settings.pdf_renderer,
            )
            finished = time.perf_counter()
            return pages, {"queue": started - submitted, "exec": finished - started, "wall": finished - submitted}

        return await loop.run_in_executor(self._executor, _render)

    def close(self) -> None:
        """Shut down the render worker thread."""
        self._executor.shutdown(wait=False)
