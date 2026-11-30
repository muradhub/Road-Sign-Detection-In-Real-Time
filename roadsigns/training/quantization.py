"""Static INT8 quantization of an ONNX detector or gate for ONNX Runtime on CPU.

Weights are quantized per channel to INT8 and activations to UINT8 (QDQ format). By default the whole backbone and
neck are quantized, including the SiLU activations, concatenations and pooling between the convolutions. Quantizing
only the convolutions halves their cost, but then every activation is converted INT8 -> float -> INT8 around every
layer, and those conversions eat almost all of the gain. The detection head's final convolutions and everything
after them (box decoding, embedded NMS) stay in float32, so box coordinates keep full precision.

On CPUs with VNNI (Intel Ice Lake and newer, AMD Zen 4) and on ARM with dot-product instructions, ONNX Runtime
runs the quantized operators with integer kernels.

Calibration uses real frames preprocessed exactly as at inference (letterbox for the detector, plain resize for the
gate), optionally after the same top-of-frame crop (``--roi-top``) as the pipeline.

Measured on 1,200 held-out RTSD frames (one laptop CPU thread), the 384x640 detector drops from 57 to 36 ms per
frame for 1.8 points of sign recall. The MobileNetV3 gate does not survive this post-training quantization (its
hard-swish and squeeze-excitation layers lose too much precision; ROC AUC falls from 0.97 to 0.56), so it stays FP32.

Usage (CLI wrapper in tools/):
    python tools/quantize_int8.py --model models/detector/detector_384x640.onnx
        --calib eval_data/calib --out models/detector/detector_384x640_int8.onnx
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import cv2
import numpy as np

from roadsigns.geometry import letterbox
from roadsigns.media import IMAGE_EXTENSIONS, read_image


class FrameReader:
    """ONNX Runtime calibration data reader over a folder of frames."""

    def __init__(self, model_path: Path, frames: list[Path], gate: bool, roi_top: float | None):
        import onnxruntime as ort

        model_input = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"]).get_inputs()[0]
        self.name, self.hw = model_input.name, (int(model_input.shape[2]), int(model_input.shape[3]))
        self.frames, self.gate, self.roi_top = iter(frames), gate, roi_top

    def get_next(self):
        path = next(self.frames, None)
        if path is None:
            return None
        image = read_image(path)
        if self.roi_top:
            image = image[: round(image.shape[0] * self.roi_top)]
        h, w = self.hw
        if self.gate:
            x = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        else:
            x = letterbox(image, (h, w))[0]
        return {self.name: x.transpose(2, 0, 1)[None].astype(np.float32) / 255.0}


def head_and_postprocess_nodes(model_path: Path) -> list[str]:
    """Names of the detector head's output convolutions and of every node downstream of them.

    The output convolutions are recognised by their channel count: 4 (box distances) or the number of classes
    (read from the model's metadata).
    """
    import ast

    import onnx

    model = onnx.load(str(model_path))
    meta = {p.key: p.value for p in model.metadata_props}
    num_classes = len(ast.literal_eval(meta["names"])) if "names" in meta else None
    weights = {i.name: i for i in model.graph.initializer}
    consumers: dict[str, list] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    frontier = [n for n in model.graph.node if n.op_type == "Conv" and n.input[1] in weights
                and weights[n.input[1]].dims[0] in {4, num_classes}]
    excluded: set[str] = set()
    while frontier:
        node = frontier.pop()
        if node.name in excluded:
            continue
        excluded.add(node.name)
        for out in node.output:
            frontier.extend(consumers.get(out, []))
    return sorted(excluded)


def quantize(model: Path, calib_dir: Path, out: Path, gate: bool = False, roi_top: float | None = None,
             max_frames: int = 200, method: str = "minmax", convs_only: bool = False) -> Path:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    frames = sorted(p for p in calib_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)[:max_frames]
    calibration = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
                   "entropy": CalibrationMethod.Entropy}[method]
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        quant_pre_process(str(model), str(prepared), skip_symbolic_shape=True)  # fold shapes, fuse ops first
        excluded = [] if gate else head_and_postprocess_nodes(prepared)
        quantize_static(str(prepared), str(out), FrameReader(model, frames, gate, roi_top),
                        quant_format=QuantFormat.QDQ, nodes_to_exclude=excluded,
                        op_types_to_quantize=["Conv", "MatMul"] if convs_only else None,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                        calibrate_method=calibration,
                        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--calib", required=True, type=Path, help="folder of calibration frames (not test frames)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gate", action="store_true", help="the model is the gate (resize instead of letterbox)")
    parser.add_argument("--roi-top", type=float, default=None, help="calibrate on the top fraction of each frame")
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--method", choices=["minmax", "percentile", "entropy"], default="minmax")
    parser.add_argument("--convs-only", action="store_true", help="quantize only Conv/MatMul (for comparison)")
    args = parser.parse_args()
    out = quantize(args.model, args.calib, args.out, args.gate, args.roi_top, args.frames, args.method,
                   args.convs_only)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
