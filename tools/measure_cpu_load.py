"""Live CPU-load experiment: two-stage pipeline (gate -> detector) vs. the detector on every frame.

Frames are delivered at a fixed real-time rate, like a camera, and all inference runs on ONE CPU thread, like a single
phone core. For every frame the busy time of the inference call is recorded (on one compute-bound thread this equals
CPU time) and the total is cross-checked against the operating system's process CPU counter.

The frame folder must contain ``frames/`` (images in temporal order) and ``frames.csv`` with the columns
``name`` (file name), ``block`` (drive id) and ``labelled`` (1 if the frame has a ground-truth sign).

Usage:
    python tools/measure_cpu_load.py --frames held_out_drives/ --out results/cpu_load --fps 10

Results for six held-out RTSD drives are in ``results/cpu_load_experiment.json`` and ``results/cpu_load_per_drive.csv``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from roadsigns.media import read_image
from roadsigns.models import Detector, Gate
from roadsigns.pipeline import DEFAULT_MODEL_DIR


def run_mode(mode: str, frames: pd.DataFrame, frame_dir: Path, gate: Gate, detector: Detector, fps: float,
             conf: float) -> tuple[dict, pd.DataFrame]:
    """Replay the frames at ``fps``; ``mode`` is ``"always"`` (detector only) or ``"two_stage"`` (gate first)."""
    interval = 1.0 / fps
    rows = []
    cpu0, wall0 = time.process_time(), time.perf_counter()
    next_t = time.perf_counter() + 0.5
    for r in frames.itertuples():
        image = read_image(frame_dir / r.name)  # the "camera" delivers the frame (not counted)
        now = time.perf_counter()
        if now < next_t:
            time.sleep(next_t - now)
        t0 = time.perf_counter()
        prob = gate(image) if mode == "two_stage" else None
        gate_s = time.perf_counter() - t0
        run_detector = mode == "always" or prob >= gate.threshold
        if run_detector:
            boxes, scores, class_ids = detector(image, conf)
        else:
            boxes, scores, class_ids = np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
        busy = time.perf_counter() - t0
        rows.append(dict(name=r.name, block=r.block, labelled=bool(r.labelled), gate_p=prob, ran=bool(run_detector),
                         busy_ms=busy * 1000, gate_ms=gate_s * 1000, load_pct=min(100.0, 100 * busy / interval),
                         n_det=len(boxes), boxes=boxes.round(1).tolist(), scores=np.round(scores, 3).tolist(),
                         cls=[int(v) for v in class_ids]))
        next_t += interval
    wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
    df = pd.DataFrame(rows)
    summary = dict(frames=len(df), wall_s=round(wall, 1), os_process_cpu_s=round(cpu, 2),
                   sum_busy_s=round(df.busy_ms.sum() / 1000, 2), avg_load_pct=round(df.load_pct.mean(), 1),
                   os_avg_load_pct=round(100 * cpu / (len(df) * interval), 1), detector_runs=int(df.ran.sum()),
                   avg_busy_ms=round(df.busy_ms.mean(), 1),
                   busy_ms_when_detector_runs=round(df[df.ran].busy_ms.mean(), 1) if df.ran.any() else None,
                   busy_ms_when_skipped=round(df[~df.ran].busy_ms.mean(), 1) if (~df.ran).any() else None)
    return summary, df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", required=True, type=Path, help="folder with frames/ and frames.csv")
    parser.add_argument("--out", required=True, type=Path, help="output folder")
    parser.add_argument("--models", default=DEFAULT_MODEL_DIR, type=Path)
    parser.add_argument("--fps", type=float, default=10.0, help="camera frame rate to simulate")
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    frames = pd.read_csv(args.frames / "frames.csv")
    frame_dir = args.frames / "frames"
    gate = Gate(args.models / "gate" / "gate.onnx", threads=1)
    detector = Detector(args.models / "detector" / "detector_384x640.onnx", threads=1)

    warmup = read_image(frame_dir / frames.name.iloc[0])  # first runs allocate memory
    for _ in range(5):
        gate(warmup)
        detector(warmup, args.conf)

    results, per_frame = {}, {}
    for mode in ("always", "two_stage"):
        results[mode], per_frame[mode] = run_mode(mode, frames, frame_dir, gate, detector, args.fps, args.conf)
        per_frame[mode].to_json(args.out / f"frames_{mode}.json", orient="records")
        print(mode, json.dumps(results[mode]), flush=True)

    always, two_stage = per_frame["always"], per_frame["two_stage"]
    load_ratio = results["two_stage"]["avg_load_pct"] / results["always"]["avg_load_pct"]
    results["comparison"] = dict(
        fps=args.fps, threads=1, detector="detector_384x640.onnx", gate="gate.onnx",
        load_reduction_pct=round(100 * (1 - load_ratio), 1),
        frames_with_ground_truth_sign=int(always.labelled.sum()),
        skipped_frames=int((~two_stage.ran).sum()),
        skipped_frames_with_gt_sign=int(((~two_stage.ran) & two_stage.labelled).sum()),
        frames_where_baseline_found_a_sign_but_gate_skipped=int(((always.n_det > 0) & (~two_stage.ran)).sum()),
        frames_where_baseline_found_a_sign=int((always.n_det > 0).sum()))

    per_drive = []
    for block, group in two_stage.groupby("block", sort=False):
        base = always[always.block == block]
        per_drive.append(dict(drive=block, frames=len(group), sign_share=round(group.labelled.mean(), 3),
                              load_every_frame_pct=round(base.load_pct.mean(), 1),
                              load_two_stage_pct=round(group.load_pct.mean(), 1),
                              gate_skipped_share=round(1 - group.ran.mean(), 3)))
    pd.DataFrame(per_drive).to_csv(args.out / "per_drive.csv", index=False)
    (args.out / "cpu_results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results["comparison"], indent=1))


if __name__ == "__main__":
    main()
