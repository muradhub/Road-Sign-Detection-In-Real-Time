"""Evaluation helpers that do not depend on Ultralytics: ROC AUC for the gate, per-sign matching for recall."""

from __future__ import annotations

import numpy as np

from ..geometry import box_iou


def roc_auc(labels, probs) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic (ties get average ranks). NaN if one class."""
    y = np.asarray(labels).astype(bool)
    p = np.asarray(probs, float)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = p.argsort(kind="mergesort")
    ranks = np.empty(len(p), float)
    sorted_p = p[order]
    i = 0
    while i < len(p):  # average ranks over ties
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def match_detections(gt_boxes, gt_classes, pred_boxes, pred_classes, pred_scores, iou_threshold: float = 0.5):
    """Greedy one-to-one matching (most confident prediction first).

    Returns a boolean array with one flag per ground-truth sign: True if it was found with the correct class at
    IoU >= ``iou_threshold``.
    """
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    gt_classes = np.asarray(gt_classes, int)
    hit = np.zeros(len(gt_boxes), bool)
    iou = box_iou(pred_boxes, gt_boxes)
    for i in np.argsort(-np.asarray(pred_scores)):
        candidates = np.where((iou[i] >= iou_threshold) & ~hit & (gt_classes == pred_classes[i]))[0]
        if len(candidates):
            hit[candidates[np.argmax(iou[i, candidates])]] = True
    return hit


def mean_average_precision(frames, iou_threshold: float = 0.5) -> tuple[float, dict[int, float]]:
    """mAP over the classes present in the ground truth (101-point interpolation, as in COCO / Ultralytics).

    Args:
        frames: iterable of ``(gt_boxes, gt_classes, pred_boxes, pred_classes, pred_scores)`` per image.

    Returns:
        ``(mAP, {class_id: AP})``.
    """
    records: dict[int, list[tuple[float, bool]]] = {}
    n_gt: dict[int, int] = {}
    for gt_boxes, gt_classes, pred_boxes, pred_classes, pred_scores in frames:
        gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
        gt_classes = np.asarray(gt_classes, int)
        pred_classes, pred_scores = np.asarray(pred_classes, int), np.asarray(pred_scores, float)
        for c in gt_classes:
            n_gt[int(c)] = n_gt.get(int(c), 0) + 1
        iou = box_iou(pred_boxes, gt_boxes)
        matched = np.zeros(len(gt_boxes), bool)
        for i in np.argsort(-pred_scores):  # greedy per image, most confident first
            c = int(pred_classes[i])
            candidates = np.where((gt_classes == c) & ~matched & (iou[i] >= iou_threshold))[0]
            hit = len(candidates) > 0
            if hit:
                matched[candidates[np.argmax(iou[i, candidates])]] = True
            records.setdefault(c, []).append((float(pred_scores[i]), hit))

    ap = {}
    for c, total in n_gt.items():
        recs = sorted(records.get(c, []), key=lambda r: -r[0])
        hits = np.array([h for _, h in recs], bool)
        tp, fp = np.cumsum(hits), np.cumsum(~hits)
        recall = tp / total if len(recs) else np.zeros(0)
        precision = tp / np.maximum(tp + fp, 1) if len(recs) else np.zeros(0)
        envelope = np.maximum.accumulate(precision[::-1])[::-1] if len(recs) else np.zeros(0)
        points = np.linspace(0, 1, 101)
        idx = np.searchsorted(recall, points, side="left")
        ap[c] = float(np.mean([envelope[i] if i < len(envelope) else 0.0 for i in idx]))
    return (float(np.mean(list(ap.values()))) if ap else float("nan")), ap
