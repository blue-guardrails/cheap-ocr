# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false, reportUntypedClassDecorator=false, reportUnusedFunction=false, reportCallIssue=false
"""Modal worker: a thin GpuWorker that delegates to the OcrEngine.

The container loads the layout model first, then starts the vLLM OCR server (both
on one GPU), then serves many documents concurrently through the shared
:class:`cheap_ocr.engine.OcrEngine`.
"""

from typing import Any

import modal

from ..config import CALL_TIMEOUT, CPU_CORES, GPU, SCALEDOWN_WINDOW, STARTUP_TIMEOUT
from ..engine import OcrEngine
from .modal_runtime import app, hf_cache_vol, image, vllm_cache_vol


@app.cls(
    image=image,
    gpu=GPU,
    cpu=CPU_CORES,
    timeout=CALL_TIMEOUT,
    startup_timeout=STARTUP_TIMEOUT,
    scaledown_window=SCALEDOWN_WINDOW,
    max_containers=1,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
class GpuWorker:
    """One GPU container running both the layout and OCR models."""

    @modal.enter()
    def start(self) -> None:
        """Load the layout model, then start and warm the vLLM OCR server."""
        self.engine = OcrEngine()
        self.engine.start()

    @modal.method()
    async def process_pdfs(
        self,
        items: list[tuple[str, bytes]],
        config: dict[str, Any],
        source: str,
        target: str,
    ) -> dict[str, Any]:
        """Process in-memory PDFs and return results for the caller to persist."""
        return await self.engine.process_pdfs(items, config, source, target)

    @modal.method()
    async def process_cloud(
        self,
        source: str,
        target: str,
        config: dict[str, Any],
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Process PDFs from cloud storage and write outputs back to cloud storage."""
        return await self.engine.process_cloud(source, target, config, limit)

    @modal.exit()
    def stop(self) -> None:
        """Tear down the vLLM server and layout worker thread."""
        engine = getattr(self, "engine", None)
        if engine is not None:
            engine.stop()
