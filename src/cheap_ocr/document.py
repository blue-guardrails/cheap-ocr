# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportMissingParameterType=false, reportMissingTypeArgument=false, reportOptionalMemberAccess=false
"""One-document OCR workflow used by Modal workers."""

import asyncio
import concurrent.futures
import io
from collections.abc import Mapping, Sequence
from typing import Any

from PIL import Image

from .image_ops import prepare_region
from .pdf import count_pdf_pages, first_n_page_indices, render_pdf_pages
from .settings import CROP_ENCODE_WORKERS, WorkflowSettings
from .stats import int_or_none
from .types import Page, PreparedRegion, RecognizedRegion, Region


def render_pages(pdf_bytes: bytes, settings: WorkflowSettings) -> list[Page]:
    """Render the configured pages from one PDF."""
    page_count = count_pdf_pages(pdf_bytes, settings.pdf_renderer)
    page_indices = first_n_page_indices(page_count, settings.pdf_max_pages)
    return render_pdf_pages(
        pdf_bytes,
        page_indices,
        settings.pdf_dpi,
        settings.pdf_max_side,
        settings.pdf_renderer,
    )


def pages_to_layout_payload(pages: list[Page], settings: WorkflowSettings | None = None) -> list[dict[str, Any]]:
    """Serialize rendered pages for the remote layout worker as compressed JPEG bytes."""
    settings = settings or WorkflowSettings()
    layout_format = settings.layout_image_format.upper()
    if layout_format not in {"JPEG", "JPG"}:
        raise ValueError(f"Layout page transport only supports JPEG, got {settings.layout_image_format!r}")

    payload: list[dict[str, Any]] = []
    for page in pages:
        image = page.image.convert("RGB") if page.image.mode != "RGB" else page.image
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=settings.layout_jpeg_quality, optimize=False)
        payload.append(
            {
                "page_index": page.page_index,
                "width": page.width,
                "height": page.height,
                "image_format": "JPEG",
                "image_bytes": buffer.getvalue(),
            }
        )
    return payload


def pages_from_layout_payload(payload: list[dict[str, Any]]) -> list[Page]:
    """Deserialize rendered pages inside the remote layout worker."""
    pages: list[Page] = []
    for item in payload:
        raw_image = item.get("image_bytes")
        if not isinstance(raw_image, bytes | bytearray | memoryview):
            raise ValueError("Layout page payload must contain image_bytes")
        image = Image.open(io.BytesIO(bytes(raw_image))).convert("RGB")
        image.load()
        width = int_or_none(item.get("width")) or image.width
        height = int_or_none(item.get("height")) or image.height
        pages.append(
            Page(
                page_index=int(item["page_index"]),
                width=width,
                height=height,
                image=image,
            )
        )
    return pages


def page_regions_to_payload(page_regions: dict[int, list[Region]]) -> dict[str, list[dict[str, Any]]]:
    """Serialize detected layout regions for Modal transport."""
    return {
        str(page_idx): [
            {
                "page_index": region.page_index,
                "region_index": region.region_index,
                "label": region.label,
                "task_type": region.task_type,
                "bbox_2d": region.bbox_2d,
                "score": region.score,
            }
            for region in regions
        ]
        for page_idx, regions in page_regions.items()
    }


def page_regions_from_payload(payload: Mapping[Any, Sequence[Mapping[str, Any]]]) -> dict[int, list[Region]]:
    """Deserialize detected layout regions returned by the layout worker."""
    page_regions: dict[int, list[Region]] = {}
    for page_idx, regions in payload.items():
        page_regions[int(page_idx)] = [
            Region(
                page_index=int(region["page_index"]),
                region_index=int(region["region_index"]),
                label=str(region.get("label") or "text"),
                task_type=str(region.get("task_type") or "text"),
                bbox_2d=list(region.get("bbox_2d") or [0, 0, 1000, 1000]),
                score=float(region.get("score") or 1.0),
            )
            for region in regions
        ]
    return page_regions


async def prepare_regions(
    pages: list[Page],
    page_regions: dict[int, list[Region]],
    settings: WorkflowSettings,
) -> tuple[list[PreparedRegion], list[RecognizedRegion]]:
    """Crop/resize/encode OCR regions; emit skip regions immediately."""
    loop = asyncio.get_running_loop()
    page_by_idx = {page.page_index: page for page in pages}
    ocr_work: list[tuple[Page, Region]] = []
    skipped: list[RecognizedRegion] = []

    for page_idx in sorted(page_regions):
        for region in page_regions[page_idx]:
            if region.task_type == "skip":
                skipped.append(
                    RecognizedRegion(
                        page_index=region.page_index,
                        region_index=region.region_index,
                        label=region.label,
                        task_type=region.task_type,
                        bbox_2d=region.bbox_2d,
                        content=None,
                        score=region.score,
                    )
                )
            else:
                ocr_work.append((page_by_idx[page_idx], region))

    if not ocr_work:
        return [], skipped

    with concurrent.futures.ThreadPoolExecutor(max_workers=CROP_ENCODE_WORKERS) as pool:
        tasks = [loop.run_in_executor(pool, prepare_region, page, region, settings) for page, region in ocr_work]
        prepared = await asyncio.gather(*tasks)
    return list(prepared), skipped


def prepared_region_to_payload(region: PreparedRegion) -> dict[str, Any]:
    """Return the Modal/vLLM payload for one prepared region."""
    return {
        "page_index": region.page_index,
        "region_index": region.region_index,
        "label": region.label,
        "task_type": region.task_type,
        "bbox_2d": region.bbox_2d,
        "image_bytes": region.image_bytes,
        "image_format": region.image_format,
    }


def recognized_region_from_payload(item: dict[str, Any]) -> RecognizedRegion:
    """Convert a vLLM worker result payload to a recognized region."""
    return RecognizedRegion(
        page_index=int(item["page_index"]),
        region_index=int(item["region_index"]),
        label=str(item.get("label") or "text"),
        task_type=str(item.get("task_type") or "text"),
        bbox_2d=list(item.get("bbox_2d") or [0, 0, 1000, 1000]),
        content=item.get("content"),
        ocr_status_code=int_or_none(item.get("_ocr_status_code")),
        ocr_latency_ms=int_or_none(item.get("_ocr_latency_ms")),
        ocr_usage=_usage_from_payload(item),
    )


def aggregate_region_usage(regions: list[RecognizedRegion]) -> dict[str, int]:
    """Aggregate token usage from recognized regions."""
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    for region in regions:
        usage = region.ocr_usage or {}
        prompt_tokens += usage.get("prompt_tokens", 0)
        completion_tokens += usage.get("completion_tokens", 0)
        total_tokens += usage.get("total_tokens", 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _usage_from_payload(item: dict[str, Any]) -> dict[str, int] | None:
    usage = item.get("_ocr_usage")
    if not isinstance(usage, dict):
        return None
    prompt_tokens = int_or_none(usage.get("prompt_tokens")) or 0
    completion_tokens = int_or_none(usage.get("completion_tokens")) or 0
    total_tokens = int_or_none(usage.get("total_tokens")) or prompt_tokens + completion_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
