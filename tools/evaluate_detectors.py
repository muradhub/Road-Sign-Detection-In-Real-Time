"""Accuracy vs. CPU cost of detector variants on the held-out evaluation set (see build_eval_set.py).

For every variant (an ONNX file, optionally with a top-of-frame crop) this reports:

* per-sign recall with the correct class at IoU >= 0.5 and conf >= 0.35, overall and by sign size
* precision on frames with signs, and the share of sign-free frames with a false detection
* mAP@50 over the classes present (relative comparisons only: the exported models embed NMS, which already drops
  very low-confidence boxes)
* single-thread latency: model only (random input) and end to end on real frames (letterbox + model + decoding).
  Variants are timed in interleaved rounds so that CPU frequency changes affect all of them equally.

Usage:
    python tools/evaluate_detectors.py --data eval_data --out results/speed_accuracy.json \
        baseline=models/detector/detector_384x640.onnx \
        int8_roi=models/detector/detector_288x640_int8.onnx@0.75
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from roadsigns.media import read_image
from roadsigns.models import Detector
from roadsigns.training.metrics import match_detections, mean_average_precision

SIZE_BUCKETS = {"tiny (<3%)": (0, 0.03), "small (3-6%)": (0.03, 0.06), "large (>=6%)": (0.06, 1.01)}


def load_still_set(data: Path):
    frames = []
    for image in sorted((data / "still" / "images").iterdir()):
        rows = [line.split() for line in (data / "still" / "labels" / f"{image.stem}.txt").read_text().splitlines()
                if line.strip()]
        frames.append((image, np.array(rows, float).reshape(-1, 5)))
    return frames


def to_pixels(labels: np.ndarray, w: int, h: int) -> np.ndarray:
    c = labels[:, 1:]
    return np.c_[(c[:, 0] - c[:, 2] / 2) * w, (c[:, 1] - c[:, 3] / 2) * h,
                 (c[:, 0] + c[:, 2] / 2) * w, (c[:, 1] + c[:, 3] / 2) * h]


def detect(detector: Detector, image: np.ndarray, roi_top: float | None, conf: float):
    if roi_top:
        image = image[: round(image.shape[0] * roi_top)]  # top crop: coordinates unchanged
    return detector(image, conf)


def accuracy(detector: Detector, roi_top: float | None, frames, conf: float = 0.35) -> dict:
    hits, heights, n_pred, n_tp, false_alarm_frames, n_neg, map_frames = [], [], 0, 0, 0, 0, []
    for path, labels in frames:
        image = read_image(path)
        h, w = image.shape[:2]
        boxes, scores, classes = detect(detector, image, roi_top, 0.01)
        keep = scores >= conf
        gt_boxes, gt_classes = to_pixels(labels, w, h), labels[:, 0].astype(int)
        map_frames.append((gt_boxes, gt_classes, boxes, classes, scores))
        if len(labels) == 0:
            n_neg += 1
            false_alarm_frames += int(keep.any())
            continue
        hit = match_detections(gt_boxes, gt_classes, boxes[keep], classes[keep], scores[keep])
        hits.append(hit)
        heights.append(labels[:, 4])
        n_pred += int(keep.sum())
        n_tp += int(hit.sum())  # one-to-one matching: matched GT == true-positive predictions
    hits, heights = np.concatenate(hits), np.concatenate(heights)
    result = {"recall": float(hits.mean())}
    for name, (lo, hi) in SIZE_BUCKETS.items():
        mask = (heights >= lo) & (heights < hi)
        result[f"recall {name}"] = float(hits[mask].mean())
    result["precision"] = n_tp / max(1, n_pred)
    result["false_alarm_frames"] = false_alarm_frames / max(1, n_neg)
    result["mAP50"] = mean_average_precision(map_frames)[0]
    return {k: round(v, 4) for k, v in result.items()}


def latency(variants: dict, frames, rounds: int = 7, runs: int = 15) -> dict:
    """Median single-thread latency per variant, interleaved over ``rounds`` to cancel CPU frequency drift."""
    detectors = {name: Detector(path, threads=1) for name, (path, _) in variants.items()}
    images = [read_image(p) for p, labels in frames if len(labels)][:runs]
    model_ms = {name: [] for name in variants}
    e2e_ms = {name: [] for name in variants}
    for name, det in detectors.items():  # warm-up
        for image in images[:3]:
            detect(det, image, variants[name][1], 0.35)
    for _ in range(rounds):
        for name, det in detectors.items():
            x = np.random.rand(1, 3, *det.input_hw).astype(np.float32)
            for _ in range(runs):
                t0 = time.perf_counter()
                det.session.run(None, {det.input_name: x})
                model_ms[name].append((time.perf_counter() - t0) * 1000)
            for image in images:
                t0 = time.perf_counter()
                detect(det, image, variants[name][1], 0.35)
                e2e_ms[name].append((time.perf_counter() - t0) * 1000)
    return {name: {"model_ms": round(float(np.median(model_ms[name])), 1),
                   "end_to_end_ms": round(float(np.median(e2e_ms[name])), 1)} for name in variants}


def parse_variant(spec: str) -> tuple[str, tuple[Path, float | None]]:
    """``name=model.onnx`` or ``name=model.onnx@0.75`` (detect in the top 75 % of the frame)."""
    name, _, rest = spec.partition("=")
    path, _, roi = rest.partition("@")
    return name, (Path(path), float(roi) if roi else None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variants", nargs="+", help="name=model.onnx[@roi_top]")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="evaluate on the first N frames only")
    args = parser.parse_args()

    variants = dict(parse_variant(v) for v in args.variants)
    frames = load_still_set(args.data)[: args.limit]
    print(f"{len(frames)} frames ({sum(len(lb) > 0 for _, lb in frames)} with signs), {len(variants)} variants")
    results = {}
    for name, (path, roi) in variants.items():
        results[name] = {"model": path.name, "roi_top": roi, **accuracy(Detector(path), roi, frames)}
        print(name, results[name], flush=True)
    for name, timing in latency(variants, frames).items():
        results[name].update(timing)

    keys = ["end_to_end_ms", "model_ms", "recall", "recall tiny (<3%)", "recall small (3-6%)", "recall large (>=6%)",
            "precision", "false_alarm_frames", "mAP50"]
    print("\n| variant | " + " | ".join(keys) + " |\n|---|" + "---:|" * len(keys))
    for name, r in results.items():
        print(f"| {name} | " + " | ".join(str(r[k]) for k in keys) + " |")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
