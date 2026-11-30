"""The end-to-end inference pipeline: gate -> detector (full frame + optional tiles) -> tracker -> drawing."""

from __future__ import annotations

import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .classes import load_classes
from .geometry import merge_detections
from .models import Detector, Gate
from .rendering import draw_detections, render_panel
from .tracking import SignMemory, SignTracker

DEFAULT_MODEL_DIR = Path(os.environ.get("ROADSIGNS_MODEL_DIR", Path(__file__).resolve().parents[1] / "models"))

# Speed/accuracy profiles (measured on 1,200 held-out RTSD frames, one laptop CPU thread; see results/speed/):
#   accurate: FP32 models on the full frame             ~57 ms/frame, 78.8 % sign recall
#   fast:     INT8 models + top-75 % crop for landscape  ~26 ms/frame, 77.0 % sign recall
PROFILES = {"accurate": {"int8": False, "roi_top": None}, "fast": {"int8": True, "roi_top": 0.75}}
_MODEL_NAME = re.compile(r"detector_(\d+)x(\d+)(_int8)?\.onnx$")


@dataclass
class FrameResult:
    """Detections for one frame, in original image pixels."""

    boxes: np.ndarray                 # (N, 4) x1, y1, x2, y2
    scores: np.ndarray                # (N,)
    class_ids: np.ndarray             # (N,)
    track_ids: np.ndarray             # (N,) tracker ids for video, 1..N (left to right) for single images
    gate_prob: float | None = None    # gate output, or None when the gate is disabled
    ran_detector: bool = True         # False when the gate skipped this frame
    latency_ms: float = 0.0           # gate + detector + tracker time
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.boxes)


def _empty():
    return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)


class RoadSignPipeline:
    """Runs the full inference stack on RGB frames.

    Args:
        model_dir: folder laid out like ``models/``: ``classes.json``, ``detector/detector_HxW[_int8].onnx`` and
            optionally ``gate/gate.onnx`` + ``gate/gate_meta.json``.
        profile: ``"accurate"`` (FP32 models, full frame) or ``"fast"`` (INT8 models, top-of-frame crop for
            landscape frames; less than half the CPU time for about 2 points of recall). For every frame the
            detector whose input aspect ratio is closest to the (cropped) frame is used, to minimise padding.
        detector_path: use this detector ``.onnx`` instead of picking one from ``model_dir``.
        use_gate: run the sign/no-sign gate first and skip the detector on sign-free frames. Off by default: in
            front of the fast INT8 detector it saves only ~10 % on average, makes frames with signs ~40 % slower
            and must be retrained for each camera (results/speed/pipeline_profiles.json).
        conf: detection confidence threshold.
        smooth: temporal tracking/smoothing (for video).
        tiles: ``None``/``"off"``, ``"auto"`` (by resolution) or ``"ROWSxCOLS"``. Extra detector passes on
            overlapping tiles find small, distant signs in 2K/4K input at several times the compute.
        panel: draw a side panel with zoomed crops instead of in-frame name cards.
        hud: show the gate decision in the corner of the frame.
        roi_top: detect only in the top fraction of landscape frames (``None`` = the profile's default, ``1.0`` =
            off). For a forward-facing dashcam the bottom of the frame is road and bonnet: 98.7 % of RTSD test
            signs lie entirely in the top 75 %. With ``0.75`` a 16:9 frame becomes ~2.4:1 and fits a 288x640 model
            at the same scale as the 384x640 model, i.e. 25 % fewer pixels for the same sign resolution.
        detect_every: run the gate and detector on every N-th frame only; the tracker moves boxes along on the
            frames in between. Enables tracking. Compute per second of video drops by N.
        fps: frame rate of the video (``process_video`` sets it from the file). The tracker's smoothing and
            coasting are defined in time, based on the detector rate ``fps / detect_every``.
        tracker_options: overrides for :meth:`SignTracker.for_update_rate`.
    """

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, detector_path: str | Path | None = None,
                 profile: str = "accurate",
                 gate_path: str | Path | None = None, use_gate: bool = False, conf: float = 0.35,
                 smooth: bool = False, tiles: str | None = None, panel: bool = False, hud: bool = True,
                 threads: int = 0, providers: list[str] | None = None, roi_top: float | None = None,
                 detect_every: int = 1, fps: float = 30.0, tracker_options: dict | None = None):
        model_dir = Path(model_dir)
        self.classes = load_classes(model_dir / "classes.json")
        self.threads, self.providers = threads, providers
        self._detectors: dict[Path, Detector] = {}

        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {sorted(PROFILES)}, got {profile!r}")
        self.profile = profile
        if detector_path is not None:
            self.models = [Path(detector_path)]
        else:
            self.models = self._find_detectors(model_dir / "detector", PROFILES[profile]["int8"])
        self.model_aspects = [self._detector(m).input_hw[1] / self._detector(m).input_hw[0] for m in self.models]

        gate_path = Path(gate_path) if gate_path else model_dir / "gate" / "gate.onnx"
        self.gate = Gate(gate_path, threads=threads, providers=providers) if use_gate and gate_path.exists() else None
        self.conf, self.smooth, self.tiles, self.panel, self.hud = conf, smooth, tiles, panel, hud
        roi_top = PROFILES[profile]["roi_top"] if roi_top is None else roi_top
        if roi_top is not None and not 0 < roi_top <= 1:
            raise ValueError(f"roi_top must be in (0, 1], got {roi_top}")
        self.roi_top = roi_top if roi_top and roi_top < 1 else None
        if detect_every < 1:
            raise ValueError(f"detect_every must be >= 1, got {detect_every}")
        self.detect_every = detect_every
        self.tracker_options = tracker_options or {}
        self.fps = fps
        self.smooth = smooth or detect_every > 1  # skipped frames are filled in by the tracker
        self.reset()

    @staticmethod
    def _find_detectors(folder: Path, int8: bool) -> list[Path]:
        """All ``detector_HxW.onnx`` (or ``detector_HxW_int8.onnx``) files; FP32 if no INT8 models exist."""
        found: dict[bool, list[Path]] = {False: [], True: []}
        for path in sorted(folder.glob("detector_*.onnx")):
            match = _MODEL_NAME.search(path.name)
            if match:
                found[bool(match.group(3))].append(path)
        models = found[int8] or found[not int8]
        if not models:
            raise FileNotFoundError(f"no detector_HxW.onnx in {folder}")
        return models

    def _detector(self, path: Path) -> Detector:
        if path not in self._detectors:
            self._detectors[path] = Detector(path, self.threads, self.providers)
        return self._detectors[path]

    def _detector_for(self, width: int, height: int) -> Detector:
        """The model whose input aspect ratio is closest to the image's (least letterbox padding).

        E.g. a 16:9 frame uses the 384x640 model instead of 640x640: ~40 % less compute at the same scale.
        """
        aspect = width / height
        best = min(range(len(self.models)), key=lambda i: abs(math.log(self.model_aspects[i] / aspect)))
        return self._detector(self.models[best])

    def reset(self) -> None:
        """Start a new video or image: forget tracks, remembered signs and statistics."""
        self.tracker = (SignTracker.for_update_rate(self.fps / self.detect_every, **self.tracker_options)
                        if self.smooth else None)
        self.memory = SignMemory() if self.panel else None
        self.stats: Counter = Counter()
        self.frame_index = 0

    def _tile_grid(self, width: int, height: int) -> tuple[int, int] | None:
        if not self.tiles or str(self.tiles).lower() in ("off", "0", "1x1"):
            return None
        if self.tiles == "auto":
            def count(px: int) -> int:
                return 1 if px <= 1400 else 2 if px <= 3000 else 3
            grid = (count(height), count(width))
        else:
            grid = tuple(int(v) for v in str(self.tiles).lower().split("x"))
        return None if grid == (1, 1) else grid

    def detect(self, image_rgb: np.ndarray, overlap: float = 0.25):
        """Full-frame detection, plus overlapping tiles if enabled. Boxes are in original image pixels."""
        if self.roi_top and image_rgb.shape[1] / image_rgb.shape[0] >= 1.3:  # landscape (dashcam) frames only
            # Cropping from the top keeps pixel coordinates unchanged, so no box shift is needed.
            image_rgb = image_rgb[: max(1, round(image_rgb.shape[0] * self.roi_top))]
        h, w = image_rgb.shape[:2]
        parts = [self._detector_for(w, h)(image_rgb, self.conf)]
        grid = self._tile_grid(w, h)
        if grid:
            rows, cols = grid
            tile_h, tile_w = h / (rows - (rows - 1) * overlap), w / (cols - (cols - 1) * overlap)
            for r in range(rows):
                for c in range(cols):
                    y0, x0 = round(r * tile_h * (1 - overlap)), round(c * tile_w * (1 - overlap))
                    y1, x1 = min(h, round(y0 + tile_h)), min(w, round(x0 + tile_w))
                    tile = image_rgb[y0:y1, x0:x1]
                    th, tw = tile.shape[:2]
                    b, s, cl = self._detector_for(tw, th)(tile, self.conf)
                    # Drop signs cut by an *inner* tile border; the full-frame pass or a neighbouring tile sees them.
                    eps = 0.01 * max(th, tw)
                    cut = (((b[:, 0] <= eps) & (x0 > 0)) | ((b[:, 2] >= tw - eps) & (x1 < w)) |
                           ((b[:, 1] <= eps) & (y0 > 0)) | ((b[:, 3] >= th - eps) & (y1 < h)))
                    parts.append((b[~cut] + np.array([x0, y0, x0, y0], np.float32), s[~cut], cl[~cut]))
        boxes = np.concatenate([p[0] for p in parts]).astype(np.float32)
        scores = np.concatenate([p[1] for p in parts]).astype(np.float32)
        class_ids = np.concatenate([p[2] for p in parts]).astype(int)
        return merge_detections(boxes, scores, class_ids) if grid else (boxes, scores, class_ids)

    def __call__(self, image_rgb: np.ndarray) -> FrameResult:
        """Process one RGB frame."""
        t0 = time.perf_counter()
        scheduled = self.frame_index % self.detect_every == 0
        self.frame_index += 1
        if not scheduled:  # frame skipping: no gate, no detector, the tracker extrapolates
            boxes, scores, class_ids = self.tracker.predict()
            if self.memory is not None:
                self.memory.update(image_rgb, boxes, scores, class_ids, self.tracker.last_ids)
            self.stats["frames"] += 1
            return FrameResult(boxes, scores, class_ids, self.tracker.last_ids, None, False,
                               (time.perf_counter() - t0) * 1000, {"skipped_by_schedule": True})

        gate_prob = self.gate(image_rgb) if self.gate else None
        run_detector = gate_prob is None or gate_prob >= self.gate.threshold
        boxes, scores, class_ids = self.detect(image_rgb) if run_detector else _empty()

        if self.tracker is not None:
            boxes, scores, class_ids = self.tracker.update(boxes, scores, class_ids)
            track_ids = self.tracker.last_ids
        else:
            order = np.argsort(boxes[:, 0]) if len(boxes) else np.zeros(0, int)  # number signs left to right
            boxes, scores, class_ids = boxes[order], scores[order], class_ids[order]
            track_ids = np.arange(1, len(boxes) + 1)
        if self.memory is not None:
            self.memory.update(image_rgb, boxes, scores, class_ids, track_ids)

        self.stats["frames"] += 1
        self.stats["detector_runs"] += int(run_detector)
        return FrameResult(boxes, scores, class_ids, track_ids, gate_prob, run_detector,
                           (time.perf_counter() - t0) * 1000)

    def draw(self, image_rgb: np.ndarray, result: FrameResult) -> np.ndarray:
        """Render ``result`` onto ``image_rgb`` (adds the side panel in panel mode)."""
        status = None
        if self.hud and result.gate_prob is not None:
            decision = "→ detector" if result.ran_detector else "→ skipped (no sign)"
            status = f"gate {result.gate_prob:.2f} {decision}"
        if self.panel:
            badges = [self.memory.number(i) for i in result.track_ids]
            frame = draw_detections(image_rgb, result.boxes, self.classes, result.class_ids, result.scores, status,
                                    badges=badges, show_names=False)
            return render_panel(frame, self.memory.entries(), self.classes)
        return draw_detections(image_rgb, result.boxes, self.classes, result.class_ids, result.scores, status)
