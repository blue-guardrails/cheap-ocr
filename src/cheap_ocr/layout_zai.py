# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportMissingParameterType=false, reportMissingTypeArgument=false, reportOptionalMemberAccess=false, reportOptionalCall=false, reportUnknownLambdaType=false, reportArgumentType=false, reportPrivateUsage=false, reportCallIssue=false
"""Single-process PP-DocLayoutV3 layout detection vendored from GLM-OCR."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from transformers import PPDocLayoutV3ForObjectDetection, PPDocLayoutV3ImageProcessor

from .settings import WorkflowSettings
from .types import Page, Region

ID2LABEL: dict[int, str] = {
    0: "abstract",
    1: "algorithm",
    2: "aside_text",
    3: "chart",
    4: "content",
    5: "display_formula",
    6: "doc_title",
    7: "figure_title",
    8: "footer",
    9: "footer_image",
    10: "footnote",
    11: "formula_number",
    12: "header",
    13: "header_image",
    14: "image",
    15: "inline_formula",
    16: "number",
    17: "paragraph_title",
    18: "reference",
    19: "reference_content",
    20: "seal",
    21: "table",
    22: "text",
    23: "vertical_text",
    24: "vision_footnote",
}

LABEL_TASK_MAPPING: dict[str, set[str]] = {
    "text": {
        "abstract",
        "algorithm",
        "content",
        "doc_title",
        "figure_title",
        "formula_number",
        "paragraph_title",
        "reference_content",
        "seal",
        "text",
        "vertical_text",
        "vision_footnote",
    },
    "formula": {"display_formula", "inline_formula", "formula"},
    "table": {"table"},
    "skip": {"chart", "image"},
    "abandon": {
        "aside_text",
        "footer",
        "footer_image",
        "footnote",
        "header",
        "header_image",
        "number",
        "reference",
    },
}


@dataclass(frozen=True, slots=True)
class _LayoutKey:
    model: str
    device: str
    batch_size: int
    torch_num_threads: int
    threshold: float
    threshold_by_class: str
    unclip_ratio: str


def _iou(box1: Any, box2: Any) -> float:
    x1, y1, x2, y2 = box1
    x1_p, y1_p, x2_p, y2_p = box2
    x1_i = max(x1, x1_p)
    y1_i = max(y1, y1_p)
    x2_i = min(x2, x2_p)
    y2_i = min(y2, y2_p)
    inter_area = max(0, x2_i - x1_i + 1) * max(0, y2_i - y1_i + 1)
    box1_area = (x2 - x1 + 1) * (y2 - y1 + 1)
    box2_area = (x2_p - x1_p + 1) * (y2_p - y1_p + 1)
    return inter_area / float(box1_area + box2_area - inter_area)


def _nms(boxes: Any, iou_same: float = 0.6, iou_diff: float = 0.95) -> list[int]:
    scores = boxes[:, 1]
    indices = np.argsort(scores)[::-1]
    selected: list[int] = []
    while len(indices) > 0:
        current = int(indices[0])
        current_box = boxes[current]
        current_class = current_box[0]
        current_coords = current_box[2:]
        selected.append(current)
        indices = indices[1:]
        filtered = []
        for index in indices:
            box = boxes[index]
            threshold = iou_same if current_class == box[0] else iou_diff
            if _iou(current_coords, box[2:]) < threshold:
                filtered.append(index)
        indices = np.array(filtered)
    return selected


def _is_contained(box1: Any, box2: Any) -> bool:
    _, _, x1, y1, x2, y2 = box1
    _, _, x1_p, y1_p, x2_p, y2_p = box2
    box1_area = (x2 - x1) * (y2 - y1)
    xi1 = max(x1, x1_p)
    yi1 = max(y1, y1_p)
    xi2 = min(x2, x2_p)
    yi2 = min(y2, y2_p)
    intersect_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    return bool(box1_area > 0 and intersect_area / box1_area >= 0.8)


def _containment_masks(boxes: Any, preserve_indices: set[int]) -> tuple[Any, Any]:
    contains_other = np.zeros(len(boxes), dtype=int)
    contained_by_other = np.zeros(len(boxes), dtype=int)
    for i in range(len(boxes)):
        for j in range(len(boxes)):
            if i == j or boxes[i][0] in preserve_indices:
                continue
            if _is_contained(boxes[i], boxes[j]):
                contained_by_other[i] = 1
                contains_other[j] = 1
    return contains_other, contained_by_other


def _normalize_unclip_ratio(value: Any) -> tuple[float, float]:
    if isinstance(value, int | float):
        ratio = float(value)
        return ratio, ratio
    if isinstance(value, list | tuple) and len(value) == 2:
        return float(value[0]), float(value[1])
    raise ValueError(f"layout_unclip_ratio entries must be a float or pair, got {value!r}")


def _unclip_boxes(boxes: Any, unclip_ratio: Any) -> Any:
    if unclip_ratio is None:
        return boxes

    if isinstance(unclip_ratio, dict):
        expanded_boxes = []
        for box in boxes:
            class_id, score, x1, y1, x2, y2 = box[:6]
            raw_ratio = unclip_ratio.get(int(class_id), unclip_ratio.get(str(int(class_id))))
            if raw_ratio is None:
                expanded_boxes.append(box)
                continue
            width_ratio, height_ratio = _normalize_unclip_ratio(raw_ratio)
            width = x2 - x1
            height = y2 - y1
            center_x = x1 + width / 2
            center_y = y1 + height / 2
            expanded_box = [
                class_id,
                score,
                center_x - width * width_ratio / 2,
                center_y - height * height_ratio / 2,
                center_x + width * width_ratio / 2,
                center_y + height * height_ratio / 2,
            ]
            if len(box) > 6:
                expanded_box.extend(box[6:])
            expanded_boxes.append(expanded_box)
        return np.array(expanded_boxes)

    width_ratio, height_ratio = _normalize_unclip_ratio(unclip_ratio)
    widths = boxes[:, 4] - boxes[:, 2]
    heights = boxes[:, 5] - boxes[:, 3]
    center_x = boxes[:, 2] + widths / 2
    center_y = boxes[:, 3] + heights / 2
    expanded_boxes = np.column_stack(
        (
            boxes[:, 0],
            boxes[:, 1],
            center_x - widths * width_ratio / 2,
            center_y - heights * height_ratio / 2,
            center_x + widths * width_ratio / 2,
            center_y + heights * height_ratio / 2,
        )
    )
    if boxes.shape[1] > 6:
        expanded_boxes = np.column_stack((expanded_boxes, boxes[:, 6:]))
    return expanded_boxes


def _apply_per_class_threshold(
    raw_results: list[dict[str, Any]],
    id2label: dict[int, str],
    threshold: float,
    threshold_by_class: dict[int | str, float] | None,
) -> list[dict[str, Any]]:
    if not threshold_by_class:
        return raw_results

    label2id = {label: class_id for class_id, label in id2label.items()}
    class_thresholds: dict[int, float] = {}
    for key, value in threshold_by_class.items():
        if isinstance(key, str) and key in label2id:
            class_thresholds[label2id[key]] = float(value)
        else:
            class_thresholds[int(key)] = float(value)

    filtered: list[dict[str, Any]] = []
    for result in raw_results:
        scores = result["scores"]
        labels = result["labels"]
        thresholds = torch.full_like(scores, threshold)
        for class_id, class_threshold in class_thresholds.items():
            thresholds[labels == class_id] = class_threshold
        keep = scores >= thresholds
        new_result = {
            "scores": scores[keep],
            "labels": labels[keep],
            "boxes": result["boxes"][keep],
        }
        if "order_seq" in result:
            new_result["order_seq"] = result["order_seq"][keep]
        if "polygon_points" in result:
            keep_list = keep.tolist()
            new_result["polygon_points"] = [
                point for point, should_keep in zip(result["polygon_points"], keep_list, strict=False) if should_keep
            ]
        filtered.append(new_result)
    return filtered


def _apply_layout_postprocess(
    raw_results: list[dict[str, Any]],
    id2label: dict[int, str],
    image_sizes: list[tuple[int, int]],
    *,
    layout_nms: bool = True,
    layout_unclip_ratio: Any | None = None,
    layout_merge_bboxes_mode: str = "large",
) -> list[list[dict[str, Any]]]:
    all_labels = list(id2label.values())
    paddle_format_results: list[list[dict[str, Any]]] = []

    for image_index, result in enumerate(raw_results):
        scores = result["scores"].detach().cpu().numpy()
        labels = result["labels"].detach().cpu().numpy()
        boxes = result["boxes"].detach().cpu().numpy()
        order_seq = result.get("order_seq")
        orders = order_seq.detach().cpu().numpy() if order_seq is not None else np.arange(len(scores))
        image_width, image_height = image_sizes[image_index]

        boxes_with_order = [
            [int(labels[i]), float(scores[i]), *boxes[i].tolist(), int(orders[i])] for i in range(len(scores))
        ]
        if not boxes_with_order:
            paddle_format_results.append([])
            continue

        boxes_array = np.array(boxes_with_order)
        if layout_nms:
            boxes_array = boxes_array[_nms(boxes_array[:, :6], iou_same=0.6, iou_diff=0.98)]

        if len(boxes_array) > 1:
            image_label_id = all_labels.index("image") if "image" in all_labels else None
            max_image_area_ratio = 0.82 if image_width > image_height else 0.93
            image_area = image_width * image_height
            filtered_boxes = []
            for box in boxes_array:
                label_id, _, x1, y1, x2, y2 = box[:6]
                if label_id != image_label_id:
                    filtered_boxes.append(box)
                    continue
                box_area = (min(image_width, x2) - max(0, x1)) * (min(image_height, y2) - max(0, y1))
                if box_area <= max_image_area_ratio * image_area:
                    filtered_boxes.append(box)
            if filtered_boxes:
                boxes_array = np.array(filtered_boxes)

        if layout_merge_bboxes_mode == "large" and len(boxes_array) > 1:
            preserve_indices = {all_labels.index(label) for label in ("image", "seal", "chart") if label in all_labels}
            _, contained_by_other = _containment_masks(boxes_array[:, :6], preserve_indices)
            boxes_array = boxes_array[contained_by_other == 0]

        if len(boxes_array) == 0:
            paddle_format_results.append([])
            continue

        boxes_array = boxes_array[np.argsort(boxes_array[:, 6])]
        boxes_array = _unclip_boxes(boxes_array, layout_unclip_ratio)
        image_results: list[dict[str, Any]] = []
        for box_data in boxes_array:
            class_id = int(box_data[0])
            score = float(box_data[1])
            x1, y1, x2, y2 = box_data[2:6]
            order = int(box_data[6]) if box_data[6] > 0 else None
            label = id2label.get(class_id, f"class_{class_id}")
            x1 = max(0, min(float(x1), image_width))
            y1 = max(0, min(float(y1), image_height))
            x2 = max(0, min(float(x2), image_width))
            y2 = max(0, min(float(y2), image_height))
            if x1 >= x2 or y1 >= y2:
                continue

            image_results.append(
                {
                    "cls_id": class_id,
                    "label": label,
                    "score": score,
                    "coordinate": [int(x1), int(y1), int(x2), int(y2)],
                    "order": order,
                }
            )
        paddle_format_results.append(image_results)
    return paddle_format_results


class LayoutDetector:
    """Single PP-DocLayoutV3 detector instance for one Modal worker."""

    def __init__(self, settings: WorkflowSettings):
        """Load the model and processor."""
        torch.set_num_threads(max(1, int(settings.torch_num_threads)))
        self.settings = settings
        self.batch_size = max(1, int(settings.layout_batch_size))
        self.device = self._resolve_device(settings.layout_device)
        self.image_processor = PPDocLayoutV3ImageProcessor.from_pretrained(settings.layout_model)
        self.model = PPDocLayoutV3ForObjectDetection.from_pretrained(settings.layout_model)
        self.model.eval().to(self.device)
        self.id2label = self._id2label(getattr(self.model.config, "id2label", None))
        self._patch_empty_polygon_crash()

    @staticmethod
    def _id2label(value: Any) -> dict[int, str]:
        if isinstance(value, dict):
            return {int(key): str(label) for key, label in value.items()}
        return ID2LABEL

    @staticmethod
    def _task_for_label(label: str) -> str | None:
        for task_type, labels in LABEL_TASK_MAPPING.items():
            if label in labels:
                return None if task_type == "abandon" else task_type
        return "text"

    @staticmethod
    def _normalize_bbox(box: Any, width: int, height: int) -> list[int]:
        x1, y1, x2, y2 = [float(value) for value in box]
        return [
            max(0, min(1000, round(x1 / width * 1000))),
            max(0, min(1000, round(y1 / height * 1000))),
            max(0, min(1000, round(x2 / width * 1000))),
            max(0, min(1000, round(y2 / height * 1000))),
        ]

    @staticmethod
    def _resolve_device(requested_device: str) -> str:
        if requested_device.startswith("cuda") and torch.cuda.is_available():
            return requested_device
        return "cpu"

    def _patch_empty_polygon_crash(self) -> None:
        def safe_extract(boxes: Any, masks: Any, scale_ratio: Any) -> list[Any]:
            scale_w, scale_h = scale_ratio[0] / 4, scale_ratio[1] / 4
            mask_h, mask_w = masks.shape[1:]
            polygon_points = []
            for index in range(len(boxes)):
                x_min, y_min, x_max, y_max = boxes[index].astype(np.int32)
                box_w, box_h = x_max - x_min, y_max - y_min
                rect = np.array([[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]], dtype=np.float32)
                if box_w <= 0 or box_h <= 0:
                    polygon_points.append(rect)
                    continue
                x_start = int(round((x_min * scale_w).item()))
                x_end = int(round((x_max * scale_w).item()))
                y_start = int(round((y_min * scale_h).item()))
                y_end = int(round((y_max * scale_h).item()))
                x_start, x_end = np.clip([x_start, x_end], 0, mask_w)
                y_start, y_end = np.clip([y_start, y_end], 0, mask_h)
                cropped_mask = masks[index, y_start:y_end, x_start:x_end]
                if cropped_mask.size == 0:
                    polygon_points.append(rect)
                    continue
                resized = cv2.resize(cropped_mask.astype(np.uint8), (box_w, box_h), interpolation=cv2.INTER_NEAREST)
                polygon = self.image_processor._mask2polygon(resized)
                if polygon is None or len(polygon) < 4:
                    polygon_points.append(rect)
                else:
                    polygon_points.append(polygon + np.array([x_min, y_min]))
            return polygon_points

        self.image_processor._extract_polygon_points_by_masks = safe_extract

    def _empty_detection_result(self) -> dict[str, Any]:
        return {
            "scores": torch.tensor([], device=self.device),
            "labels": torch.tensor([], dtype=torch.long, device=self.device),
            "boxes": torch.tensor([], device=self.device).reshape(0, 4),
            "order_seq": torch.tensor([], dtype=torch.long, device=self.device),
        }

    def _run_detection_single_image(self, image: Any, threshold: float) -> dict[str, Any]:
        inputs = self.image_processor(images=[image], return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = self.model(**inputs)
        target_size = torch.tensor([image.size[::-1]], device=self.device)
        return self.image_processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=target_size
        )[0]

    def _post_process_threshold(self) -> float:
        if not self.settings.layout_threshold_by_class:
            return float(self.settings.layout_threshold)
        return min(float(self.settings.layout_threshold), min(self.settings.layout_threshold_by_class.values()))

    def _post_process_chunk(
        self, images: list[Any], outputs: Any, target_sizes: Any, threshold: float
    ) -> list[dict[str, Any]]:
        try:
            return self.image_processor.post_process_object_detection(
                outputs,
                threshold=threshold,
                target_sizes=target_sizes,
            )
        except Exception as exc:
            print(f"layout_postprocess_failed retrying_single_image error={type(exc).__name__}: {exc}", flush=True)
        raw_results: list[dict[str, Any]] = []
        for image in images:
            try:
                raw_results.append(self._run_detection_single_image(image, threshold))
            except Exception as exc:
                print(f"layout_single_image_postprocess_failed error={type(exc).__name__}: {exc}", flush=True)
                raw_results.append(self._empty_detection_result())
        return raw_results

    def detect_pages(self, pages: list[Page]) -> dict[int, list[Region]]:
        """Detect layout regions for rendered PDF pages."""
        page_regions: dict[int, list[Region]] = {}
        for start in range(0, len(pages), self.batch_size):
            chunk_pages = pages[start : start + self.batch_size]
            chunk_images = [
                page.image.convert("RGB") if page.image.mode != "RGB" else page.image for page in chunk_pages
            ]
            inputs = self.image_processor(images=chunk_images, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.inference_mode():
                outputs = self.model(**inputs)
            target_sizes = torch.tensor([image.size[::-1] for image in chunk_images], device=self.device)
            post_process_threshold = self._post_process_threshold()
            raw_results = self._post_process_chunk(chunk_images, outputs, target_sizes, post_process_threshold)
            raw_results = _apply_per_class_threshold(
                raw_results,
                self.id2label,
                float(self.settings.layout_threshold),
                self.settings.layout_threshold_by_class,
            )
            layout_results = _apply_layout_postprocess(
                raw_results,
                self.id2label,
                [image.size for image in chunk_images],
                layout_unclip_ratio=self.settings.layout_unclip_ratio,
            )
            for page, layout_items in zip(chunk_pages, layout_results, strict=True):
                page_regions[page.page_index] = self._regions_from_layout_items(page, layout_items)

            if self.device.startswith("cuda"):
                del inputs, outputs, target_sizes, raw_results
                torch.cuda.empty_cache()
        return page_regions

    def _regions_from_layout_items(self, page: Page, layout_items: list[dict[str, Any]]) -> list[Region]:
        regions: list[Region] = []
        for item in layout_items:
            label = str(item["label"])
            task_type = self._task_for_label(label)
            if task_type is None:
                continue
            bbox = self._normalize_bbox(item["coordinate"], page.width, page.height)
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            regions.append(
                Region(
                    page_index=page.page_index,
                    region_index=len(regions),
                    label=label,
                    task_type=task_type,
                    bbox_2d=bbox,
                    score=float(item["score"]),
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


_layout_detector: LayoutDetector | None = None
_layout_key: _LayoutKey | None = None


def get_layout_detector(settings: WorkflowSettings) -> LayoutDetector:
    """Return the cached layout detector for one Modal worker."""
    global _layout_detector, _layout_key
    key = _LayoutKey(
        model=settings.layout_model,
        device=settings.layout_device,
        batch_size=settings.layout_batch_size,
        torch_num_threads=settings.torch_num_threads,
        threshold=settings.layout_threshold,
        threshold_by_class=repr(settings.layout_threshold_by_class),
        unclip_ratio=repr(settings.layout_unclip_ratio),
    )
    if _layout_detector is None or _layout_key != key:
        _layout_detector = LayoutDetector(settings)
        _layout_key = key
    return _layout_detector
