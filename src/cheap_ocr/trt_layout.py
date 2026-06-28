# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportAttributeAccessIssue=false
"""ONNX Runtime PP-DocLayoutV3 detector (RT-DETR export, bndos/pp-doclayout-v3-trt).

A drop-in replacement for the transformers ``LayoutDetector``: same
``detect_pages(pages) -> dict[page_index, list[Region]]`` interface and the same
25-class label space, so the existing label/task mapping and bbox normalization
carry over unchanged.

The PaddleX RT-DETR ONNX takes three inputs (``image`` ``[N,3,800,800]``,
``im_shape`` ``[N,2]``, ``scale_factor`` ``[N,2]``) and returns detection boxes
already rescaled to original-page coordinates, so post-processing is just
score-thresholding and label mapping. Run it with the TensorRT execution provider
for speed; CUDA is the fallback.
"""

import os
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

from .layout_zai import ID2LABEL, LABEL_TASK_MAPPING
from .types import Page, Region

HF_REPO = "bndos/pp-doclayout-v3-trt"
ONNX_FILE = "onnx/inference.onnx"
INPUT_SIZE = 800
SCORE_THRESHOLD = 0.5


def layout_onnx_path() -> str:
    """Download (and cache) the PP-DocLayoutV3 ONNX file, returning its local path."""
    return hf_hub_download(HF_REPO, ONNX_FILE)


def stripped_onnx_path() -> str:
    """Return a layout ONNX with the unused masks output removed (cached).

    The model has a heavy instance-mask head ([N,300,200,200]) we never use.
    Removing it shrinks the graph TensorRT must build and run, which makes engine
    builds dramatically faster and inference lighter. Falls back to the full model
    if extraction fails.
    """
    base = layout_onnx_path()
    stripped = f"{base}.no_masks.onnx"
    if os.path.exists(stripped):
        return stripped
    try:
        import onnx

        model = onnx.load(base)
        input_names = [item.name for item in model.graph.input]
        keep = [item.name for item in model.graph.output if len(item.type.tensor_type.shape.dim) <= 2]
        if len(keep) >= 2:
            onnx.utils.extract_model(base, stripped, input_names, keep)
            print(f"stripped_layout_onnx outputs={keep}", flush=True)
            return stripped
    except Exception as exc:
        print(f"onnx_strip_masks_failed using_full_model error={type(exc).__name__}: {exc}", flush=True)
    return base


def tensorrt_providers(cache_path: str, *, opt_batch: int = 8, max_batch: int = 8, opt_level: int = 1) -> list[Any]:
    """Build an ONNX Runtime provider list that prefers TensorRT (FP16, cached), then CUDA, then CPU."""

    def shapes(batch: int) -> str:
        return f"image:{batch}x3x{INPUT_SIZE}x{INPUT_SIZE},im_shape:{batch}x2,scale_factor:{batch}x2"

    trt = (
        "TensorrtExecutionProvider",
        {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": cache_path,
            "trt_timing_cache_enable": True,
            "trt_builder_optimization_level": opt_level,
            "trt_profile_min_shapes": shapes(1),
            "trt_profile_opt_shapes": shapes(opt_batch),
            "trt_profile_max_shapes": shapes(max_batch),
        },
    )
    return [trt, "CUDAExecutionProvider", "CPUExecutionProvider"]


def _task_for_label(label: str) -> str | None:
    """Map a layout label to an OCR task, or None for abandoned regions."""
    for task_type, labels in LABEL_TASK_MAPPING.items():
        if label in labels:
            return None if task_type == "abandon" else task_type
    return "text"


def _normalize_bbox(box: Any, width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = (float(value) for value in box)
    return [
        max(0, min(1000, round(x1 / width * 1000))),
        max(0, min(1000, round(y1 / height * 1000))),
        max(0, min(1000, round(x2 / width * 1000))),
        max(0, min(1000, round(y2 / height * 1000))),
    ]


class OnnxLayoutDetector:
    """PP-DocLayoutV3 RT-DETR detector backed by ONNX Runtime."""

    def __init__(
        self,
        *,
        providers: list[Any] | None = None,
        batch_size: int = 8,
        score_threshold: float = SCORE_THRESHOLD,
        channel_order: str = "rgb",
        normalize_scale: float = 1.0 / 255.0,
        onnx_path: str | None = None,
    ) -> None:
        """Create the ONNX Runtime session for the layout model."""
        self.batch_size = max(1, int(batch_size))
        self.score_threshold = float(score_threshold)
        self.channel_order = channel_order
        self.normalize_scale = float(normalize_scale)
        path = onnx_path or stripped_onnx_path()
        resolved_providers = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception as exc:  # pragma: no cover - best effort lib discovery.
                print(f"ort_preload_dlls_failed error={type(exc).__name__}: {exc}", flush=True)
        self.session = ort.InferenceSession(path, providers=resolved_providers)
        self.active_providers = self.session.get_providers()
        self.input_names = [item.name for item in self.session.get_inputs()]
        # Request only the detection + count outputs; the masks output
        # ([N,300,200,200] int32) is unused and copying it would be wasteful.
        self.output_names = [item.name for item in self.session.get_outputs() if len(item.shape) <= 2]

    def _preprocess(self, page: Page) -> np.ndarray[Any, Any]:
        image = page.image if page.image.mode == "RGB" else page.image.convert("RGB")
        resized = image.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32)
        if self.channel_order == "bgr":
            array = array[:, :, ::-1]
        array = array * self.normalize_scale
        return np.ascontiguousarray(np.transpose(array, (2, 0, 1)))

    def detect_pages(self, pages: list[Page]) -> dict[int, list[Region]]:
        """Detect layout regions for rendered PDF pages."""
        page_regions: dict[int, list[Region]] = {}
        for start in range(0, len(pages), self.batch_size):
            chunk = pages[start : start + self.batch_size]
            # PaddleDetection rescales boxes to original coords via
            # origin_shape = im_shape / scale_factor. With im_shape=[800,800] and
            # scale_factor=[800/h, 800/w] this recovers the true [h, w].
            feeds = {
                "image": np.stack([self._preprocess(page) for page in chunk]).astype(np.float32),
                "im_shape": np.array([[INPUT_SIZE, INPUT_SIZE]] * len(chunk), dtype=np.float32),
                "scale_factor": np.array(
                    [[INPUT_SIZE / page.height, INPUT_SIZE / page.width] for page in chunk], dtype=np.float32
                ),
            }
            outputs = self.session.run(self.output_names, {k: v for k, v in feeds.items() if k in self.input_names})
            boxes, counts = self._select_boxes_counts(outputs)
            offset = 0
            for index, page in enumerate(chunk):
                count = int(counts[index]) if counts is not None else boxes.shape[0] // len(chunk)
                page_regions[page.page_index] = self._postprocess(boxes[offset : offset + count], page)
                offset += count
        return page_regions

    @staticmethod
    def _select_boxes_counts(
        outputs: list[np.ndarray[Any, Any]],
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any] | None]:
        boxes: np.ndarray[Any, Any] | None = None
        counts: np.ndarray[Any, Any] | None = None
        for output in outputs:
            if output.ndim == 2 and 6 <= output.shape[-1] <= 8:
                boxes = output
            elif output.ndim == 1:
                counts = output
        if boxes is None:
            raise RuntimeError(
                f"Could not find a [num_boxes, 6-8] box output among shapes {[o.shape for o in outputs]}"
            )
        return boxes, counts

    def _postprocess(self, boxes: np.ndarray[Any, Any], page: Page) -> list[Region]:
        regions: list[Region] = []
        for row in boxes:
            score = float(row[1])
            if score < self.score_threshold:
                continue
            class_id = int(row[0])
            label = ID2LABEL.get(class_id, f"class_{class_id}")
            task_type = _task_for_label(label)
            if task_type is None:
                continue
            bbox = _normalize_bbox(row[2:6], page.width, page.height)
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            regions.append(
                Region(
                    page_index=page.page_index,
                    region_index=len(regions),
                    label=label,
                    task_type=task_type,
                    bbox_2d=bbox,
                    score=score,
                )
            )
        if regions:
            return regions
        return [
            Region(
                page_index=page.page_index,
                region_index=0,
                label="text",
                task_type="text",
                bbox_2d=[0, 0, 1000, 1000],
                score=1.0,
            )
        ]
