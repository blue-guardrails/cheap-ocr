"""Per-document PDF rendering and OCR region preparation (crop, resize, encode)."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

from cheap_ocr.config.workflow import CROP_ENCODE_WORKERS, WorkflowSettings
from cheap_ocr.core.models import Page, PreparedRegion, RecognizedRegion, Region
from cheap_ocr.documents.images import prepare_region

_CROP_EXECUTOR = ThreadPoolExecutor(max_workers=CROP_ENCODE_WORKERS, thread_name_prefix="crop-encode")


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

    tasks = [loop.run_in_executor(_CROP_EXECUTOR, prepare_region, page, region, settings) for page, region in ocr_work]
    prepared = await asyncio.gather(*tasks)
    return list(prepared), skipped
