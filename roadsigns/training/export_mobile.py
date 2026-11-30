"""Mobile exports of the detector and the gate: LiteRT/TFLite (FP32 + INT8), NCNN and optionally CoreML.

Runs in a separate process because the exporters install extra packages, which must not break the notebook
kernel. Each format is attempted independently; a failure is recorded and the others continue.

Usage:
    python -m roadsigns.training.export_mobile job.json

The job file holds: ``pkg`` (output folder with ``detector/`` and ``gate/``), ``weights`` (detector ``best.pt``),
``imgsz``, ``nms``, ``data`` (dataset yaml, for INT8 calibration), ``calib_fraction``, ``litert``, ``ncnn``,
``coreml``, ``gate_ckpt``, ``gate_calib_images``, ``sample_image``, ``conf`` and ``report`` (path of the JSON report).
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import traceback
from pathlib import Path


def run(job_path: str | Path) -> dict:
    cfg = json.loads(Path(job_path).read_text())
    pkg = Path(cfg["pkg"])
    det_dir, gate_dir = pkg / "detector", pkg / "gate"
    report: dict[str, dict] = {}

    def attempt(key: str, fn) -> None:
        t0 = time.time()
        try:
            out = fn()
            report[key] = {"ok": True, "output": str(out), "seconds": round(time.time() - t0, 1)}
        except Exception as e:  # keep going: one failed format must not block the others
            traceback.print_exc()
            report[key] = {"ok": False, "error": f"{type(e).__name__}: {e}"[-1500:]}
        print(f"[export] {key}: {'OK' if report[key]['ok'] else 'FAILED'}", flush=True)
        Path(cfg["report"]).write_text(json.dumps(report, indent=2))

    from ultralytics import YOLO

    def yolo_export(fmt: str, dst_name: str, **kwargs) -> Path:
        error = None
        for nms in dict.fromkeys([cfg["nms"], False]):  # preferred head first, NMS-free head as fallback
            try:
                out = Path(YOLO(cfg["weights"]).export(format=fmt, imgsz=cfg["imgsz"], nms=nms, **kwargs))
                dst = det_dir / dst_name
                if dst.exists():
                    shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
                if out.is_dir():
                    shutil.copytree(out, dst, ignore=shutil.ignore_patterns("__pycache__"))
                else:
                    shutil.copy2(out, dst)
                return dst
            except Exception as e:
                error = e
                print(f"  {fmt} (nms={nms}) failed: {e}", flush=True)
        raise error

    def gate_litert(quantize: int | None) -> Path:
        import numpy as np
        import torch
        from PIL import Image
        from ultralytics.utils.export.litert import torch2litert

        from roadsigns.training.gate_model import GateExport, load_gate

        gate, checkpoint = load_gate(cfg["gate_ckpt"])
        w, h = checkpoint["input_wh"]
        calibration = None
        if quantize == 8:  # INT8 calibration on real validation frames
            images = [torch.from_numpy(np.asarray(Image.open(p).convert("RGB").resize((w, h)), np.uint8)
                                       .transpose(2, 0, 1).copy()) for p in cfg["gate_calib_images"]]
            calibration = [{"img": torch.stack(images[i:i + 8])} for i in range(0, len(images), 8)]
        meta = {"task": "gate", "input_wh": [w, h], "threshold": checkpoint.get("threshold"),
                "arch": checkpoint.get("arch")}
        return torch2litert(GateExport(gate).eval(), torch.zeros(1, 3, h, w), gate_dir / "gate.pt",
                            quantize=quantize, calibration_dataset=calibration, metadata=meta)

    def verify_litert() -> dict:
        """Run every exported .tflite once and record its I/O layout (written to litert_check.json)."""
        import cv2
        import numpy as np
        from ai_edge_litert.interpreter import Interpreter

        from roadsigns.geometry import letterbox

        image = cv2.cvtColor(cv2.imread(cfg["sample_image"]), cv2.COLOR_BGR2RGB)
        results = {}
        for path in sorted(pkg.rglob("*.tflite")):
            interpreter = Interpreter(model_path=str(path))
            interpreter.allocate_tensors()
            inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
            shape = [int(v) for v in inp["shape"]]
            nchw = shape[1] == 3
            h, w = (shape[2], shape[3]) if nchw else (shape[1], shape[2])
            if "gate" in path.name:
                x = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            else:
                x = letterbox(image, (h, w))[0]
            x = x.astype(np.float32) / 255.0
            x = x.transpose(2, 0, 1)[None] if nchw else x[None]
            interpreter.set_tensor(inp["index"], x.astype(inp["dtype"]))
            interpreter.invoke()
            y = interpreter.get_tensor(out["index"])
            entry = {"input_shape": shape, "layout": "NCHW" if nchw else "NHWC",
                     "input_dtype": str(np.dtype(inp["dtype"])), "output_shape": [int(v) for v in y.shape],
                     "size_mb": round(path.stat().st_size / 1e6, 2)}
            if y.ndim == 3 and y.shape[-1] == 6:
                entry["detections_over_conf"] = int((y[0, :, 4] >= cfg["conf"]).sum())
            else:
                entry["output_value"] = float(y.reshape(-1)[0])
            results[str(path.relative_to(pkg))] = entry
        (pkg / "litert_check.json").write_text(json.dumps(results, indent=2))
        return results

    imgsz = cfg["imgsz"]
    if cfg["litert"]:
        attempt("detector_litert_fp32", lambda: yolo_export("litert", f"detector_{imgsz}_fp32.tflite"))
        attempt("detector_litert_int8", lambda: yolo_export("litert", f"detector_{imgsz}_int8.tflite", quantize=8,
                                                            data=cfg["data"], fraction=cfg["calib_fraction"]))
        if cfg.get("gate_ckpt"):
            attempt("gate_litert_fp32", lambda: gate_litert(None))
            attempt("gate_litert_int8", lambda: gate_litert(8))
        attempt("verify_litert", verify_litert)
    if cfg["ncnn"]:
        attempt("detector_ncnn", lambda: yolo_export("ncnn", "detector_ncnn_model"))
    if cfg["coreml"]:
        attempt("detector_coreml", lambda: yolo_export("coreml", "detector.mlpackage"))
    return report


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m roadsigns.training.export_mobile job.json")
    print(json.dumps(run(sys.argv[1]), indent=2))
