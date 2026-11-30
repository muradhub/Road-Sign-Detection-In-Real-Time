"""ONNX Runtime wrappers for the two models: the YOLO sign detector and the binary sign/no-sign gate.

Pre- and post-processing are written out by hand (no Ultralytics dependency), exactly as a phone app would do it.
The notebook checks that this code gives the same detections as Ultralytics' own predictor on the same file.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from .geometry import letterbox, nms


def create_session(path: str | Path, threads: int = 0, providers: list[str] | None = None):
    """ONNX Runtime session. ``threads=0`` lets ONNX Runtime choose; ``threads=1`` mimics a single phone core."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=providers or ["CPUExecutionProvider"])


class Detector:
    """YOLO detector exported to ONNX.

    Two output layouts are supported:

    * ``(1, N, 6)``: end-to-end export (NMS embedded, or YOLO26's NMS-free head). Rows are
      ``x1, y1, x2, y2, score, class_id`` in letterboxed input pixels.
    * ``(1, 4 + num_classes, anchors)``: raw head output (older YOLO versions). Decoded here, followed by NMS.

    Any input resolution works: the image is letterboxed to the model's input size and the boxes are mapped back
    to original image pixels.
    """

    def __init__(self, path: str | Path, threads: int = 0, providers: list[str] | None = None):
        self.path = Path(path)
        self.session = create_session(path, threads, providers)
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.input_hw = (int(model_input.shape[2]), int(model_input.shape[3]))
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.names = ast.literal_eval(metadata["names"]) if "names" in metadata else {}

    def __call__(self, image_rgb: np.ndarray, conf: float = 0.35, iou: float = 0.5):
        """Detect signs in an RGB uint8 image. Returns ``(boxes (N, 4), scores (N,), class_ids (N,))``."""
        padded, scale, (pad_x, pad_y) = letterbox(image_rgb, self.input_hw)
        x = padded.transpose(2, 0, 1)[None].astype(np.float32) / 255.0  # HWC uint8 -> NCHW float in [0, 1]
        out = self.session.run(None, {self.input_name: x})[0]

        if out.ndim == 3 and out.shape[2] == 6:
            det = out[0][out[0][:, 4] >= conf]
            boxes, scores, class_ids = det[:, :4].astype(np.float32).copy(), det[:, 4], det[:, 5].astype(int)
        else:  # raw head: (1, 4 + nc, anchors) with cx, cy, w, h, per-class scores
            pred = out[0].T
            class_ids, scores = pred[:, 4:].argmax(1), pred[:, 4:].max(1)
            mask = scores >= conf
            pred, class_ids, scores = pred[mask], class_ids[mask], scores[mask]
            boxes = np.concatenate([pred[:, :2] - pred[:, 2:4] / 2, pred[:, :2] + pred[:, 2:4] / 2], 1)
            # Per-class NMS in one call: shifting every class to its own region means boxes of different
            # classes can never overlap.
            keep = nms(boxes + class_ids[:, None] * 4096.0, scores, iou)
            boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]

        h, w = image_rgb.shape[:2]
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_x) / scale).clip(0, w)  # back to original image pixels
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_y) / scale).clip(0, h)
        return boxes, scores, class_ids


class Gate:
    """Binary "is there a road sign in this frame?" classifier (MobileNet, ONNX).

    The whole frame is resized to the model input (no crop, so signs at the edges are kept) and the model returns
    the probability that the frame contains a sign. The decision threshold is read from ``gate_meta.json``.
    """

    def __init__(self, path: str | Path, meta_path: str | Path | None = None, threads: int = 0,
                 providers: list[str] | None = None):
        import cv2  # local import keeps module import cheap for tools that only need the detector

        self._cv2 = cv2
        self.session = create_session(path, threads, providers)
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.input_hw = (int(model_input.shape[2]), int(model_input.shape[3]))
        meta_path = Path(meta_path) if meta_path else Path(path).with_name("gate_meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.threshold = float(meta.get("threshold", 0.5))

    def __call__(self, image_rgb: np.ndarray) -> float:
        """Probability that ``image_rgb`` contains a road sign."""
        h, w = self.input_hw
        x = self._cv2.resize(image_rgb, (w, h), interpolation=self._cv2.INTER_AREA)
        x = x.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return float(self.session.run(None, {self.input_name: x})[0].reshape(-1)[0])
