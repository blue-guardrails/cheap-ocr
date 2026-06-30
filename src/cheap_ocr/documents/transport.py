"""Serialization helpers for crossing provider RPC boundaries."""

import io

from PIL import Image

from cheap_ocr.core.models import Page, PagePayload

_DEFAULT_PAGE_IMAGE_FORMAT = "JPEG"
_DEFAULT_PAGE_JPEG_QUALITY = 95


def page_to_payload(
    page: Page,
    *,
    image_format: str = _DEFAULT_PAGE_IMAGE_FORMAT,
    jpeg_quality: int = _DEFAULT_PAGE_JPEG_QUALITY,
) -> PagePayload:
    """Encode a rendered page image as a serializable payload."""
    fmt = image_format.upper()
    image = page.image
    owned_image: Image.Image | None = None
    if fmt == "JPEG" and image.mode != "RGB":
        owned_image = image.convert("RGB")
        image = owned_image

    buffer = io.BytesIO()
    save_kwargs: dict[str, int | bool] = {}
    if fmt == "JPEG":
        save_kwargs = {"quality": int(jpeg_quality), "optimize": False}
    image.save(buffer, format=fmt, **save_kwargs)
    if owned_image is not None:
        owned_image.close()

    return PagePayload(
        page_index=page.page_index,
        width=page.width,
        height=page.height,
        image_format=fmt,
        data=buffer.getvalue(),
    )


def pages_to_payloads(
    pages: list[Page],
    *,
    image_format: str = _DEFAULT_PAGE_IMAGE_FORMAT,
    jpeg_quality: int = _DEFAULT_PAGE_JPEG_QUALITY,
) -> list[PagePayload]:
    """Encode rendered pages as serializable payloads."""
    return [page_to_payload(page, image_format=image_format, jpeg_quality=jpeg_quality) for page in pages]


def payload_to_page(payload: PagePayload) -> Page:
    """Decode a page payload into a PIL-backed :class:`Page`."""
    with Image.open(io.BytesIO(payload.data)) as image:
        page_image = image.convert("RGB") if image.mode != "RGB" else image.copy()
    return Page(
        page_index=payload.page_index,
        width=page_image.width,
        height=page_image.height,
        image=page_image,
    )


def payloads_to_pages(payloads: list[PagePayload]) -> list[Page]:
    """Decode page payloads into PIL-backed pages."""
    return [payload_to_page(payload) for payload in payloads]
