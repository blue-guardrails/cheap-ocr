# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false
"""Async OCR client for the in-container vLLM OpenAI-compatible server.

Each detected region crop is sent as its own chat-completion request. A single
shared semaphore bounds how many requests are in flight at once, which is what
keeps vLLM's continuous batcher full and the GPU saturated. There is no manual
client-side batching: dynamic batching happens inside the engine.
"""

import asyncio
import base64
from typing import Any

import aiohttp

from .config import PROMPTS
from .types import PreparedRegion, RecognizedRegion


def _max_tokens_for_task(task_type: str, generation: dict[str, Any]) -> int:
    if task_type == "table":
        return int(generation.get("max_tokens_table") or 4096)
    if task_type == "formula":
        return int(generation.get("max_tokens_formula") or 2048)
    return int(generation.get("max_tokens_text") or 2048)


def _data_url(image_bytes: bytes, image_format: str) -> str:
    mime = "image/png" if image_format.upper() == "PNG" else "image/jpeg"
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class VllmOcrClient:
    """Send detected region crops to the local vLLM server concurrently."""

    def __init__(
        self,
        *,
        session: aiohttp.ClientSession,
        base_url: str,
        model: str,
        generation: dict[str, Any],
        concurrency: int,
        request_timeout: float = 600.0,
    ) -> None:
        """Initialize the OCR client."""
        self._session = session
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._generation = generation
        self._semaphore = asyncio.Semaphore(max(1, int(concurrency)))
        self._timeout = aiohttp.ClientTimeout(total=request_timeout)

    async def recognize(self, regions: list[PreparedRegion]) -> list[RecognizedRegion]:
        """Recognize a list of prepared regions concurrently, preserving order."""
        if not regions:
            return []
        return list(await asyncio.gather(*(self._recognize_one(region) for region in regions)))

    async def _recognize_one(self, region: PreparedRegion) -> RecognizedRegion:
        task_type = region.task_type if region.task_type in PROMPTS else "text"
        payload = {
            "model": self._model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": _data_url(region.image_bytes, region.image_format)},
                        },
                        {"type": "text", "text": PROMPTS[task_type]},
                    ],
                }
            ],
            "max_tokens": _max_tokens_for_task(task_type, self._generation),
            "temperature": float(self._generation.get("temperature") or 0.0),
            "top_p": float(self._generation.get("top_p") or 0.00001),
        }
        async with self._semaphore:
            try:
                async with self._session.post(self._url, json=payload, timeout=self._timeout) as response:
                    if response.status != 200:
                        text = await response.text()
                        return self._failed(region, response.status, text[:500])
                    data = await response.json()
            except Exception as exc:
                return self._failed(region, 500, f"{type(exc).__name__}: {exc}")
        return self._recognized(region, data)

    def _recognized(self, region: PreparedRegion, data: dict[str, Any]) -> RecognizedRegion:
        choices = data.get("choices") or []
        content = ""
        if choices:
            message = choices[0].get("message") or {}
            content = str(message.get("content") or "").strip()
        usage_raw = data.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens") or 0),
            "completion_tokens": int(usage_raw.get("completion_tokens") or 0),
            "total_tokens": int(usage_raw.get("total_tokens") or 0),
        }
        return RecognizedRegion(
            page_index=region.page_index,
            region_index=region.region_index,
            label=region.label,
            task_type=region.task_type,
            bbox_2d=region.bbox_2d,
            content=content,
            ocr_status_code=200,
            ocr_usage=usage,
        )

    @staticmethod
    def _failed(region: PreparedRegion, status_code: int, message: str) -> RecognizedRegion:
        print(
            f"ocr_request_failed page={region.page_index} region={region.region_index} "
            f"status={status_code} error={message}",
            flush=True,
        )
        return RecognizedRegion(
            page_index=region.page_index,
            region_index=region.region_index,
            label=region.label,
            task_type=region.task_type,
            bbox_2d=region.bbox_2d,
            content=None,
            ocr_status_code=status_code,
        )
