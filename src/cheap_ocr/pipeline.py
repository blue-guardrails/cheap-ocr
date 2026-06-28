"""One-shot pipeline entrypoint shared by the bare-metal CLI and launchers."""

import asyncio
from typing import Any

from .config import OcrConfig
from .engine import OcrEngine


def run_documents(source: str, target: str, config: OcrConfig, *, limit: int | None = None) -> dict[str, Any]:
    """Start the engine, OCR every PDF under ``source`` into ``target``, then stop.

    ``source`` and ``target`` may be local paths or cloud URIs (``s3://``,
    ``gs://``, ``az://``). This loads the layout model and starts the vLLM server
    on each call, so it is meant for one-shot runs (a CLI invocation, a batch
    job). For a long-lived worker that handles many requests, reuse a single
    :class:`~cheap_ocr.engine.OcrEngine` instead.
    """
    engine = OcrEngine()
    engine.start()
    try:
        return asyncio.run(engine.process_cloud(source, target, config.to_dict(), limit))
    finally:
        engine.stop()
