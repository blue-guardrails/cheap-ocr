"""Provider-neutral service protocols for the OCR workflow.

The core orchestrator depends on these protocols instead of concrete Modal,
vLLM, or TensorRT objects. A service can be in-process (bare metal), remote
(Modal), or hosted by any other provider as long as it implements the same
methods.
"""

from typing import Protocol

from cheap_ocr.config.workflow import WorkflowSettings
from cheap_ocr.core.models import Page, PreparedRegion, RecognizedRegion, Region


class RenderService(Protocol):
    """Async PDF renderer used by the orchestrator."""

    async def render(self, pdf_bytes: bytes, settings: WorkflowSettings) -> list[Page]:
        """Render PDF bytes into page images."""
        ...


class LayoutService(Protocol):
    """Async layout detector used by the orchestrator."""

    async def detect(self, pages: list[Page]) -> dict[int, list[Region]]:
        """Detect layout regions for rendered pages."""
        ...


class OcrService(Protocol):
    """Async OCR recognizer used by the orchestrator."""

    async def recognize(self, regions: list[PreparedRegion]) -> list[RecognizedRegion]:
        """Recognize prepared image regions."""
        ...
