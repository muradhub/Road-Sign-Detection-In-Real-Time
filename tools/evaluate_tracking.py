"""Accuracy and CPU cost of frame skipping on consecutive held-out drives (see build_eval_set.py).

Each configuration runs the full pipeline over every frame of each drive in time order. On every labelled frame
the *displayed* signs (tracker output, including boxes extrapolated on frames where the detector did not run) are
scored against the ground truth: recall with the correct class at IoU >= 0.5, and precision.

RTSD drives are recorded at about 6 fps, so ``--every 2`` here means one detector run every 0.33 s. On a 30 fps
camera the same detection rate corresponds to running the detector on every 10th frame.

There is no labelled 30 fps footage, so ``--video`` measures frame skipping on an unlabelled video instead: the
reference is the detector's output on *every* frame, and each ``--every N`` configuration is scored by how much of
that it reproduces (same class, IoU >= 0.5) on frames where the reference found signs.

Usage:
    python tools/evaluate_tracking.py --data eval_data --fps 6 --every 1 2 3
        --detector models/detector/detector_288x640_int8.onnx --roi-top 0.75
    python tools/evaluate_tracking.py --video dashcam_30fps.mp4 --detector ... --roi-top 0.75 --every 1 2 3 5
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from roadsigns import RoadSignPipeline
from roadsigns.media import read_image
from roadsigns.pipeline import DEFAULT_MODEL_DIR
from roadsigns.training.metrics import match_detections


def load_sequences(data: Path) -> dict[str, list[tuple[Path, bool]]]:
    sequences: dict[str, list[tuple[float, Path, bool]]] = {}
    with open(data / "manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["part"] == "sequences":
                sequences.setdefault(row["sequence"], []).append(
                    (float(row["time_s"]), data / row["image"], row["labelled"] == "True"))
    return {k: [(p, lab) for _, p, lab in sorted(v)] for k, v in sorted(sequences.items())}


def ground_truth(image_path: Path, w: int, h: int):
    label_file = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
    rows = np.array([line.split() for line in label_file.read_text().splitlines() if line.strip()],
                    float).reshape(-1, 5)
    c = rows[:, 1:]
    boxes = np.c_[(c[:, 0] - c[:, 2] / 2) * w, (c[:, 1] - c[:, 3] / 2) * h,
                  (c[:, 0] + c[:, 2] / 2) * w, (c[:, 1] + c[:, 3] / 2) * h]
    return boxes, rows[:, 0].astype(int)


def evaluate(sequences, models: Path, detector: Path, roi_top: float | None, every: int, smooth: bool,
             fps: float) -> dict:
    pipe = RoadSignPipeline(models, detector, use_gate=False, smooth=smooth, roi_top=roi_top or 1.0,
                            detect_every=every, fps=fps, threads=1)
    hits, n_shown, n_correct, latencies, runs, frames = [], 0, 0, [], 0, 0
    for items in sequences.values():
        pipe.reset()
        for path, labelled in items:
            image = read_image(path)
            result = pipe(image)
            latencies.append(result.latency_ms)
            runs += int(result.ran_detector)
            frames += 1
            if not labelled:
                continue
            gt_boxes, gt_classes = ground_truth(path, image.shape[1], image.shape[0])
            hit = match_detections(gt_boxes, gt_classes, result.boxes, result.class_ids, result.scores)
            hits.append(hit)
            n_shown += len(result)
            n_correct += int(hit.sum())
    hits = np.concatenate(hits)
    return {"detector": detector.name, "roi_top": roi_top, "detect_every": every, "tracker": smooth,
            "recall": round(float(hits.mean()), 4), "precision": round(n_correct / max(1, n_shown), 4),
            "detector_runs_share": round(runs / frames, 3),
            "mean_cpu_ms_per_frame": round(float(np.mean(latencies)), 1), "frames": frames,
            "labelled_signs": int(len(hits))}


def video_agreement(video: Path, models: Path, detector: Path, roi_top: float | None, every_values,
                    width: int = 1296) -> list[dict]:
    """Frame skipping vs. the detector on every frame of an unlabelled video (see module docstring)."""
    import cv2

    from roadsigns.tracking import SignTracker

    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    pipe = RoadSignPipeline(models, detector, use_gate=False, roi_top=roi_top or 1.0, threads=1)
    detections = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA)
        detections.append(pipe.detect(frame))  # detector output is deterministic: run once, replay trackers
    results = []
    for every in every_values:
        tracker = SignTracker.for_update_rate(fps / every)
        hits, shown, agreed = [], 0, 0
        for i, (boxes, scores, classes) in enumerate(detections):
            b, s, c = tracker.update(boxes, scores, classes) if i % every == 0 else tracker.predict()
            if len(boxes):
                hit = match_detections(boxes, classes, b, c, s)
                hits.append(hit)
                shown += len(b)
                agreed += int(hit.sum())
        hits = np.concatenate(hits)
        results.append({"video": video.name, "fps": round(fps, 2), "detect_every": every,
                        "detector_hz": round(fps / every, 1), "agreement_recall": round(float(hits.mean()), 4),
                        "agreement_precision": round(agreed / max(1, shown), 4), "frames": len(detections)})
        print(json.dumps(results[-1]), flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, help="evaluation set with labelled sequences")
    parser.add_argument("--video", type=Path, help="unlabelled video: agreement with every-frame detection")
    parser.add_argument("--fps", type=float, default=6.0, help="frame rate of the labelled sequences (RTSD: ~6)")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--detector", required=True, type=Path)
    parser.add_argument("--roi-top", type=float, default=None)
    parser.add_argument("--every", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.video:
        results = video_agreement(args.video, args.models, args.detector, args.roi_top, args.every)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, indent=2))
        return
    sequences = load_sequences(args.data)
    print({k: len(v) for k, v in sequences.items()}, "frames per drive")
    configs = [(1, False)] + [(n, True) for n in args.every]
    results = []
    for every, smooth in configs:
        results.append(evaluate(sequences, args.models, args.detector, args.roi_top, every, smooth, args.fps))
        print(json.dumps(results[-1]), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
