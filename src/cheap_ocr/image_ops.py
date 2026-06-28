# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportMissingParameterType=false, reportMissingTypeArgument=false, reportOptionalMemberAccess=false, reportUnknownLambdaType=false, reportArgumentType=false, reportPrivateUsage=false
"""Fast-ish CPU image operations for vLLM OCR requests.

The vLLM worker runs in a different Modal container than PDF workers, so local
file:// paths are not shared. We pass compressed image bytes through Modal and
use direct vLLM generation with multimodal image inputs. All crop/resize/JPEG
work is run in a worker thread pool by the pipeline.
"""

import io
import math

from PIL import Image

from .settings import WorkflowSettings
from .types import Page, PreparedRegion, Region


def smart_resize(
    t: int,
    h: int,
    w: int,
    t_factor: int = 1,
    h_factor: int = 28,
    w_factor: int = 28,
    min_pixels: int = 112 * 112,
    max_pixels: int = 14 * 14 * 4 * 1280,
) -> tuple[int, int]:
    """Copied from GLM-OCR/Qwen-style image preprocessing."""
    assert t >= t_factor, "Temporal dimension must be greater than the factor."

    h_bar = round(h / h_factor) * h_factor
    w_bar = round(w / w_factor) * w_factor
    t_bar = round(t / t_factor) * t_factor

    if t_bar * h_bar * w_bar > max_pixels:
        beta = math.sqrt((t * h * w) / max_pixels)
        h_bar = max(h_factor, math.floor(h / beta / h_factor) * h_factor)
        w_bar = max(w_factor, math.floor(w / beta / w_factor) * w_factor)
    elif t_bar * h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (t * h * w))
        h_bar = math.ceil(h * beta / h_factor) * h_factor
        w_bar = math.ceil(w * beta / w_factor) * w_factor

    return int(h_bar), int(w_bar)


def crop_region(page: Page, region: Region) -> Image.Image:
    """Crop a normalized region bbox from a rendered page image."""
    img = page.image
    w, h = img.size
    x1n, y1n, x2n, y2n = region.bbox_2d
    x1 = max(0, min(w - 1, int(x1n * w / 1000)))
    y1 = max(0, min(h - 1, int(y1n * h / 1000)))
    x2 = max(x1 + 1, min(w, int(x2n * w / 1000)))
    y2 = max(y1 + 1, min(h, int(y2n * h / 1000)))
    return img.crop((x1, y1, x2, y2))


def encode_image_bytes(image: Image.Image, settings: WorkflowSettings) -> tuple[bytes, str]:
    """Resize and encode an image as compressed bytes for direct vLLM generation."""
    if image.mode != "RGB":
        image = image.convert("RGB")

    w, h = image.size
    h_bar, w_bar = smart_resize(
        t=settings.t_patch_size,
        h=h,
        w=w,
        t_factor=settings.t_patch_size,
        h_factor=14 * 2 * settings.patch_expand_factor,
        w_factor=14 * 2 * settings.patch_expand_factor,
        min_pixels=settings.min_pixels,
        max_pixels=settings.max_pixels,
    )
    if (w_bar, h_bar) != (w, h):
        image = image.resize((w_bar, h_bar), Image.Resampling.BICUBIC)

    buf = io.BytesIO()
    fmt = settings.image_format.upper()
    if fmt in ("JPG", "JPEG"):
        image.save(buf, format="JPEG", quality=settings.jpeg_quality, optimize=False)
        image_format = "JPEG"
    elif fmt == "PNG":
        image.save(buf, format="PNG", optimize=False)
        image_format = "PNG"
    elif fmt == "WEBP":
        image.save(buf, format="WEBP", quality=settings.jpeg_quality, method=0)
        image_format = "WEBP"
    else:
        raise ValueError(f"Unsupported image format: {settings.image_format}")

    return buf.getvalue(), image_format


def prepare_region(page: Page, region: Region, settings: WorkflowSettings) -> PreparedRegion:
    """Create a vLLM-ready payload for one OCR-able region."""
    cropped = crop_region(page, region)
    image_bytes, image_format = encode_image_bytes(cropped, settings)
    return PreparedRegion(
        page_index=region.page_index,
        region_index=region.region_index,
        label=region.label,
        task_type=region.task_type,
        bbox_2d=region.bbox_2d,
        image_bytes=image_bytes,
        image_format=image_format,
    )
