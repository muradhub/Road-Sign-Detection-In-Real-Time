"""End-to-end CPU cost of the pipeline profiles, with and without the gate (single thread).

Runs :class:`~roadsigns.RoadSignPipeline` on the held-out still frames (see build_eval_set.py) and reports the
average time per frame with signs, per sign-free frame, and for the real-world mix of dashcam footage (33 % of
RTSD frames contain a labelled sign), together with per-sign recall. Configurations are timed in interleaved
rounds so CPU frequency drift affects all of them equally.

Usage:
    python tools/benchmark_pipeline.py --data eval_data --out results/speed/pipeline_profiles.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from roadsigns import RoadSignPipeline
from roadsigns.media import read_image
from roadsigns.pipeline import DEFAULT_MODEL_DIR
from roadsigns.training.metrics import match_detections

SIGN_FRAME_SHARE = 0.33  # share of RTSD dashcam frames with a labelled sign
CONFIGS = {"accurate": dict(profile="accurate", use_gate=False),
           "accurate + gate": dict(profile="accurate", use_gate=True),
           "fast": dict(profile="fast", use_gate=False),
           "fast + gate": dict(profile="fast", use_gate=True)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--frames", type=int, default=300, help="frames per class (with / without signs)")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    items = []
    for image in sorted((args.data / "still" / "images").iterdir()):
        rows = [line.split() for line in (args.data / "still" / "labels" / f"{image.stem}.txt").read_text()
                .splitlines() if line.strip()]
        items.append((image, np.array(rows, float).reshape(-1, 5)))
    positives = [i for i in items if len(i[1])][: args.frames]
    negatives = [i for i in items if not len(i[1])][: args.frames]
    frames = [(read_image(p), labels) for p, labels in positives + negatives]

    pipes = {name: RoadSignPipeline(args.models, threads=1, **cfg) for name, cfg in CONFIGS.items()}
    times = {name: {"pos": [], "neg": []} for name in pipes}
    hits = {name: [] for name in pipes}
    for pipe in pipes.values():  # warm-up
        for image, _ in frames[:3]:
            pipe(image)
    for round_index in range(args.rounds):
        for name, pipe in pipes.items():
            for image, labels in frames:
                pipe.reset()
                t0 = time.perf_counter()
                result = pipe(image)
                times[name]["pos" if len(labels) else "neg"].append((time.perf_counter() - t0) * 1000)
                if round_index == 0 and len(labels):
                    h, w = image.shape[:2]
                    c = labels[:, 1:]
                    gt = np.c_[(c[:, 0] - c[:, 2] / 2) * w, (c[:, 1] - c[:, 3] / 2) * h,
                               (c[:, 0] + c[:, 2] / 2) * w, (c[:, 1] + c[:, 3] / 2) * h]
                    hits[name].append(match_detections(gt, labels[:, 0].astype(int), result.boxes,
                                                       result.class_ids, result.scores))

    results = {}
    for name in pipes:
        pos, neg = float(np.mean(times[name]["pos"])), float(np.mean(times[name]["neg"]))
        results[name] = {"ms_sign_frame": round(pos, 1), "ms_sign_free_frame": round(neg, 1),
                         "ms_real_mix": round(SIGN_FRAME_SHARE * pos + (1 - SIGN_FRAME_SHARE) * neg, 1),
                         "recall": round(float(np.concatenate(hits[name]).mean()), 4)}
        print(name.ljust(16), results[name])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
