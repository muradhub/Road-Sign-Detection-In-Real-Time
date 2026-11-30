"""Box geometry shared by inference, tracking and evaluation.

All boxes are ``(x1, y1, x2, y2)`` in pixels unless stated otherwise.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def letterbox(image: np.ndarray, size_hw: tuple[int, int], pad_value: int = 114):
    """Resize ``image`` to fit inside ``size_hw`` (keeping its aspect ratio) and pad it to exactly that size.

    This reproduces the preprocessing Ultralytics uses during training, so the exported models see the same kind
    of input in deployment.

    Returns:
        ``(padded_image, scale, (pad_x, pad_y))``. A point in model coordinates maps back to the original image
        with ``x = (x_model - pad_x) / scale`` and ``y = (y_model - pad_y) / scale``.
    """
    h, w = image.shape[:2]
    target_h, target_w = size_hw
    scale = min(target_h / h, target_w / w)
    new_h, new_w = round(h * scale), round(w * scale)
    if (new_h, new_w) != (h, w):
        # INTER_AREA gives clean downscaling of 2K/4K frames, INTER_LINEAR is better for upscaling.
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        image = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    top, left = (target_h - new_h) // 2, (target_w - new_w) // 2
    padded = np.full((target_h, target_w, 3), pad_value, np.uint8)
    padded[top:top + new_h, left:left + new_w] = image
    return padded, scale, (left, top)


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Area of one box ``(4,)`` or of every box in an ``(N, 4)`` array."""
    return (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])


def intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    """Overlap area of two single boxes."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU matrix ``(len(a), len(b))`` between two sets of boxes."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    return inter / (box_area(a)[:, None] + box_area(b)[None, :] - inter + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> np.ndarray:
    """Greedy non-maximum suppression. Returns the indices of the kept boxes, best score first."""
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        iou = box_iou(boxes[best], boxes[rest])[0]
        order = rest[iou < iou_threshold]
    return np.array(keep, dtype=int)


def merge_detections(boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray,
                     iou_threshold: float = 0.5, containment_threshold: float = 0.75):
    """Class-agnostic merge of overlapping detections, e.g. from the full frame plus image tiles.

    A box is dropped if it overlaps a more confident one with IoU >= ``iou_threshold``, or if most of the smaller
    box (>= ``containment_threshold`` of its area) lies inside the other one. That second rule removes the partial
    box a tile produces for a sign that the full-frame pass already found.
    """
    if len(boxes) == 0:
        return boxes, scores, class_ids
    areas = box_area(boxes)
    keep: list[int] = []
    for i in np.argsort(-scores):
        duplicate = False
        for k in keep:
            inter = intersection_area(boxes[i], boxes[k])
            iou = inter / (areas[i] + areas[k] - inter + 1e-9)
            contained = inter / (min(areas[i], areas[k]) + 1e-9)
            if iou >= iou_threshold or contained >= containment_threshold:
                duplicate = True
                break
        if not duplicate:
            keep.append(i)
    idx = np.array(keep, int)
    return boxes[idx], scores[idx], class_ids[idx]


def boxes_to_yolo(boxes: np.ndarray, class_ids: np.ndarray, width: int, height: int) -> list[str]:
    """Format pixel boxes as YOLO label lines: ``class x_center y_center width height`` (all normalised)."""
    lines = []
    for (x1, y1, x2, y2), c in zip(boxes, class_ids):
        lines.append(f"{int(c)} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                     f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines
