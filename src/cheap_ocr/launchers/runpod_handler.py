# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""RunPod serverless worker for cheap-ocr.

Build the Docker image (see the repo ``Dockerfile``, which installs the
``runpod`` extra) and set this module as the worker start command on a RunPod
serverless endpoint::

    python -m cheap_ocr.launchers.runpod_handler

The :class:`~cheap_ocr.engine.OcrEngine` (layout model + vLLM server) is started
once at cold start and reused across every job the worker handles.

Each job's ``input`` payload::

    {
      "source": "s3://bucket/in",
      "target": "s3://bucket/out",
      "config": { ... optional OcrConfig fields ... },
      "limit": 100
    }

Provide cloud credentials to the endpoint as environment variables (the same
ones the storage backends read, e.g. ``AWS_*`` for s3fs).
"""

from typing import Any

import runpod

from ..config import OcrConfig
from ..engine import OcrEngine

# Cold start: load the layout model and bring up the vLLM server once.
_engine = OcrEngine()
_engine.start()


async def handler(job: dict[str, Any]) -> dict[str, Any]:
    """Run one OCR job against cloud storage and return the run summary."""
    payload = job.get("input") or {}
    source = payload["source"]
    target = payload["target"]
    config = OcrConfig.from_mapping(payload.get("config") or {})
    limit = payload.get("limit")
    return await _engine.process_cloud(source, target, config.to_dict(), limit)


runpod.serverless.start({"handler": handler})
