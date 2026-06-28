"""Serialized PDF rendering for the single-GPU pipeline.

PDFium (``pypdfium2``) is NOT thread-safe: concurrent calls from multiple threads
corrupt its global state and crash the process with a native SIGSEGV. All PDF
rendering is therefore funneled through a single dedicated worker thread. This
does not bottleneck the pipeline: rendering is far faster than the GPU-bound
layout+OCR stages, and benchmarking a process-pool renderer showed no throughput
gain (the limiter is the shared GPU / serialized layout feed, not rendering).
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor

from .document import render_pages
from .settings import WorkflowSettings
from .types import Page


class RenderEngine:
    """Serialize PDF rendering on a single worker thread (PDFium is not thread-safe)."""

    def __init__(self) -> None:
        """Create the single-thread render executor."""
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="render")

    async def render(self, pdf_bytes: bytes, settings: WorkflowSettings) -> list[Page]:
        """Render the configured pages of one PDF on the dedicated render thread."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, render_pages, pdf_bytes, settings)

    def close(self) -> None:
        """Shut down the render worker thread."""
        self._executor.shutdown(wait=False)
