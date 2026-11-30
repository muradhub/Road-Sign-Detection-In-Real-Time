"""Command-line interface.

Examples:
    roadsigns --source dashcam.mp4                          # -> dashcam_annotated.mp4 (fast profile)
    roadsigns --source dashcam.mp4 --detect-every 2         # detector on every 2nd frame (30 fps cameras)
    roadsigns --source dashcam.mp4 --panel --tiles auto     # side panel with zoomed signs; tiles for 2K/4K video
    roadsigns --source photos/ --out results/               # folder of images (accurate profile)
    roadsigns --source drive.mp4 --export-frames prelabels/ --every 10
        # also saves every 10th frame with YOLO pre-labels, to be corrected in CVAT / Label Studio and used for training
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, process_images, process_video
from .pipeline import DEFAULT_MODEL_DIR, RoadSignPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="roadsigns", description="Real-time road-sign detection (ONNX Runtime).",
                                     epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    io = parser.add_argument_group("input / output")
    io.add_argument("--source", required=True, help="image, folder of images, or video file")
    io.add_argument("--out", default=None,
                    help="output video path, or output folder for images "
                         "(default: <video>_annotated.mp4 / detections/)")
    io.add_argument("--out-width", type=int, default=None, help="downscale the output to this width, e.g. 1920")

    model = parser.add_argument_group("models")
    model.add_argument("--models", default=str(DEFAULT_MODEL_DIR), help="folder with classes.json, detector/, gate/")
    model.add_argument("--detector", default=None, help="explicit detector .onnx file")
    model.add_argument("--profile", choices=["auto", "fast", "accurate"], default="auto",
                       help="fast: INT8 models + top-of-frame crop (~2.2x less CPU, ~2 points lower recall); "
                            "accurate: FP32 on the full frame. auto = fast for video, accurate for images")
    model.add_argument("--roi-top", type=float, default=None,
                       help="detect only in the top fraction of landscape frames (default: 0.75 in the fast "
                            "profile; 1 = off)")
    model.add_argument("--detect-every", type=int, default=1,
                       help="video: run the detector on every N-th frame and track in between")
    model.add_argument("--gate", action="store_true",
                       help="run the sign/no-sign gate first and skip the detector on sign-free frames "
                            "(trained on RTSD's dashcams; retrain it for other cameras)")
    model.add_argument("--conf", type=float, default=0.35, help="detection confidence threshold")
    model.add_argument("--tiles", default="off",
                       help="'off', 'auto' (by resolution) or ROWSxCOLS such as 2x2: extra passes on overlapping tiles "
                            "that find small, distant signs in 2K/4K input")
    model.add_argument("--threads", type=int, default=0, help="ONNX Runtime threads (0 = automatic)")

    view = parser.add_argument_group("display")
    view.add_argument("--panel", action="store_true", help="side panel with zoomed crops instead of in-frame labels")
    view.add_argument("--no-hud", action="store_true", help="hide the gate status line")
    view.add_argument("--no-smooth", action="store_true", help="video: disable temporal tracking/smoothing")

    video = parser.add_argument_group("video")
    video.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    video.add_argument("--duration", type=float, default=None, help="seconds to process")
    video.add_argument("--max-frames", type=int, default=None)
    video.add_argument("--export-frames", default=None, help="folder for frames + YOLO pre-labels")
    video.add_argument("--every", type=int, default=10, help="export every N-th frame")
    return parser


def main(argv: list[str] | None = None) -> None:
    try:  # sign names may contain non-ASCII characters; never crash a redirected Windows console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    args = build_parser().parse_args(argv)
    source = Path(args.source)
    if not source.exists():
        sys.exit(f"source not found: {source}")
    is_video = source.suffix.lower() in VIDEO_EXTENSIONS

    profile = args.profile if args.profile != "auto" else ("fast" if is_video else "accurate")
    pipeline = RoadSignPipeline(args.models, args.detector, profile=profile, use_gate=args.gate,
                                conf=args.conf, smooth=is_video and not args.no_smooth, tiles=args.tiles,
                                panel=args.panel, hud=not args.no_hud, threads=args.threads, roi_top=args.roi_top,
                                detect_every=args.detect_every if is_video else 1)
    if is_video:
        output = args.out or str(source.with_name(f"{source.stem}_annotated.mp4"))
        summary = process_video(source, output, pipeline, args.max_frames, args.export_frames, args.every,
                                start_s=args.start, duration_s=args.duration, out_width=args.out_width)
        print(json.dumps(summary, indent=2))
        return

    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    else:
        paths = [source]
    for summary in process_images(paths, args.out or "detections", pipeline, args.out_width):
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
