"""Reading and writing images and videos, and batch processing with :class:`~roadsigns.pipeline.RoadSignPipeline`."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .classes import label_text, unknown_class
from .geometry import boxes_to_yolo

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".ogv", ".3gp"}


def read_image(path: str | Path) -> np.ndarray | None:
    """Read an image as RGB. Unlike ``cv2.imread`` this also works with non-ASCII file names on Windows."""
    data = np.fromfile(str(path), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_jpeg(path: str | Path, image_rgb: np.ndarray, quality: int = 92) -> None:
    """Write an RGB image as JPEG (non-ASCII-safe counterpart of :func:`read_image`)."""
    bgr = cv2.cvtColor(np.ascontiguousarray(image_rgb), cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        buffer.tofile(str(path))


def resize_to_width(image: np.ndarray, width: int | None) -> np.ndarray:
    """Downscale ``image`` to ``width`` pixels (aspect ratio kept); never upscales."""
    if not width or image.shape[1] <= width:
        return image
    height = round(image.shape[0] * width / image.shape[1])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _ffmpeg_executable() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return shutil.which("ffmpeg")


class VideoWriter:
    """Writes RGB frames to an H.264 ``.mp4`` through ffmpeg, which plays in browsers, slides and phones.

    Falls back to OpenCV's ``mp4v`` codec when ffmpeg is not available (``pip install imageio-ffmpeg``).
    """

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int], crf: int = 20):
        self.width, self.height = size[0] // 2 * 2, size[1] // 2 * 2  # H.264 with yuv420p needs even sizes
        executable = _ffmpeg_executable()
        self._process = self._writer = None
        if executable:
            self._process = subprocess.Popen(
                [executable, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{self.width}x{self.height}", "-r", f"{fps:.3f}", "-i", "-", "-an",
                 "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE)
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(str(path), fourcc, fps, (self.width, self.height))

    def write(self, frame_rgb: np.ndarray) -> None:
        frame_rgb = np.ascontiguousarray(frame_rgb[:self.height, :self.width])
        if self._process:
            self._process.stdin.write(frame_rgb.tobytes())
        else:
            self._writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self._process:
            self._process.stdin.close()
            self._process.wait()
        else:
            self._writer.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def process_video(source: str | Path, output: str | Path, pipeline, max_frames: int | None = None,
                  export_dir: str | Path | None = None, export_every: int = 10, fps_out: float | None = None,
                  start_s: float = 0.0, duration_s: float | None = None, out_width: int | None = None,
                  progress: bool = True) -> dict:
    """Annotate a video file.

    With ``export_dir``, every ``export_every``-th frame is also saved together with YOLO-format pre-labels
    (``images/`` + ``labels/``), ready to be corrected in an annotation tool and used as new training data.

    Returns a summary: frame count, mean latency, detector runs and the share of frames the gate skipped.
    """
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise OSError(f"cannot open video {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if start_s:
        capture.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    if duration_s:
        max_frames = min(max_frames or 10**9, int(round(duration_s * fps)))
    if export_dir:
        export_dir = Path(export_dir)
        (export_dir / "images").mkdir(parents=True, exist_ok=True)
        (export_dir / "labels").mkdir(parents=True, exist_ok=True)

    pipeline.fps = fps  # the tracker's smoothing and coasting are defined in time
    pipeline.reset()
    writer, n, latencies, t0 = None, 0, [], time.time()
    try:
        while not (max_frames and n >= max_frames):
            ok, frame_bgr = capture.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = pipeline(frame)
            latencies.append(result.latency_ms)
            annotated = resize_to_width(pipeline.draw(frame, result), out_width)
            if writer is None:
                writer = VideoWriter(output, fps_out or fps, (annotated.shape[1], annotated.shape[0]))
            writer.write(annotated)
            if export_dir and n % export_every == 0:
                stem = f"{Path(source).stem}_{n:06d}"
                write_jpeg(export_dir / "images" / f"{stem}.jpg", frame, 95)
                labels = boxes_to_yolo(result.boxes, result.class_ids, width, height)
                (export_dir / "labels" / f"{stem}.txt").write_text("\n".join(labels))
            n += 1
            if progress and n % 100 == 0:
                expected = min(max_frames or total, total) if total else "?"
                print(f"  {n}/{expected} frames, {n / (time.time() - t0):.1f} fps", flush=True)
    finally:
        capture.release()
        if writer:
            writer.close()

    stats = pipeline.stats
    return dict(frames=n, mean_latency_ms=round(float(np.mean(latencies)), 2) if latencies else 0.0,
                output=str(output), input_size=f"{width}x{height}", detector_runs=int(stats["detector_runs"]),
                gate_skip_rate=round(1 - stats["detector_runs"] / max(1, stats["frames"]), 4))


def process_images(paths, output_dir: str | Path, pipeline, out_width: int | None = None) -> list[dict]:
    """Annotate images; writes ``<name>_det.jpg`` files to ``output_dir`` and returns one summary per image."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for path in paths:
        image = read_image(path)
        if image is None:
            print(f"cannot read {path}")
            continue
        pipeline.reset()
        result = pipeline(image)
        write_jpeg(output_dir / f"{Path(path).stem}_det.jpg", resize_to_width(pipeline.draw(image, result), out_width))
        signs = [f"{label_text(pipeline.classes.get(int(c), unknown_class(int(c))))} ({s:.2f})"
                 for c, s in zip(result.class_ids, result.scores)]
        summaries.append({
            "image": str(path), "size": f"{image.shape[1]}x{image.shape[0]}", "n_signs": len(result),
            "latency_ms": round(result.latency_ms, 1),
            "gate_prob": None if result.gate_prob is None else round(result.gate_prob, 3), "signs": signs,
        })
    return summaries
