# pyright: reportAttributeAccessIssue=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false
"""Local-side Modal service adapters for the provider-neutral orchestrator."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable

from cheap_ocr.config import OcrConfig
from cheap_ocr.core.models import Page, PreparedRegion, RecognizedRegion, Region
from cheap_ocr.core.services import LayoutService, OcrService
from cheap_ocr.documents.transport import pages_to_payloads
from cheap_ocr.integrations.modal.workers import GpuWorker

logger = logging.getLogger(__name__)


class ModalLayoutClient(LayoutService):
    """Layout service that calls the Modal GPU worker from local code."""

    def __init__(self, worker: GpuWorker | None = None) -> None:
        """Create a Modal-backed layout client."""
        self._worker = worker or GpuWorker()

    async def detect(self, pages: list[Page]) -> dict[int, list[Region]]:
        """Detect layout remotely on Modal, returning provider-neutral regions."""
        if not pages:
            return {}
        payloads = await asyncio.to_thread(pages_to_payloads, pages)
        return await _call_modal_with_retries("detect_layout", self._worker.detect_layout.remote, payloads)


class ModalOcrClient(OcrService):
    """OCR service that calls the Modal GPU worker from local code."""

    def __init__(self, config: OcrConfig, worker: GpuWorker | None = None) -> None:
        """Create a Modal-backed OCR client for one run configuration."""
        self._config = config
        self._worker = worker or GpuWorker()
        self._chunk_size = max(1, int(os.environ.get("CHEAP_OCR_MODAL_OCR_CHUNK_SIZE", "256")))

    async def recognize(self, regions: list[PreparedRegion]) -> list[RecognizedRegion]:
        """Recognize prepared regions remotely on Modal, preserving input order."""
        if not regions:
            return []
        chunks = [regions[index : index + self._chunk_size] for index in range(0, len(regions), self._chunk_size)]
        chunk_results = await asyncio.gather(
            *(
                _call_modal_with_retries(
                    "recognize_regions",
                    self._worker.recognize_regions.remote,
                    chunk,
                    self._config,
                )
                for chunk in chunks
            )
        )
        return [region for chunk in chunk_results for region in chunk]


async def _call_modal_with_retries[T](label: str, func: Callable[..., T], *args: object) -> T:
    retries = max(0, int(os.environ.get("CHEAP_OCR_MODAL_RETRIES", "3")))
    for attempt in range(retries + 1):
        try:
            return await asyncio.to_thread(func, *args)
        except Exception as exc:
            if attempt >= retries:
                raise
            delay = min(30.0, 2.0**attempt)
            logger.warning(
                "modal_call_failed_retrying label=%s attempt=%d retries=%d delay=%.1f error=%s: %s",
                label,
                attempt + 1,
                retries,
                delay,
                type(exc).__name__,
                exc,
            )
            await asyncio.sleep(delay)
    raise RuntimeError(f"unreachable retry state for {label}")
