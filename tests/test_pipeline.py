"""Integration tests with the trained models shipped in ``models/``."""

import json

import numpy as np
import pytest

from roadsigns import RoadSignPipeline
from roadsigns.cli import main
from roadsigns.media import read_image
from roadsigns.rendering import draw_detections, render_panel

from .conftest import DATA

EXPECTED_CODES = {"1.20", "1.30", "5.8.3", "3.27"}  # signs visible in tests/data/dashcam_frame.jpg


def test_class_list_matches_the_model(models_dir, classes):
    from roadsigns import Detector

    detector = Detector(models_dir / "detector" / "detector_640x640.onnx")
    assert len(classes) == len(detector.names) == 119
    assert all(detector.names[i] == f"{c['code']} {c['name']}" for i, c in classes.items())
    assert all(c["name"].isascii() for c in classes.values())


def test_detects_the_signs_in_a_dashcam_frame(models_dir, dashcam_frame):
    pipe = RoadSignPipeline(models_dir, use_gate=False)
    result = pipe(dashcam_frame)
    codes = {pipe.classes[int(c)]["code"] for c in result.class_ids}
    assert EXPECTED_CODES <= codes
    h, w = dashcam_frame.shape[:2]
    assert (result.boxes[:, [0, 2]] <= w).all() and (result.boxes[:, [1, 3]] <= h).all()
    assert (result.boxes[:, 2] > result.boxes[:, 0]).all() and (result.scores >= pipe.conf).all()
    assert result.track_ids.tolist() == list(range(1, len(result) + 1))
    assert (np.diff(result.boxes[:, 0]) >= 0).all()  # numbered left to right


def test_wide_and_square_models_agree(models_dir, dashcam_frame):
    pipe = RoadSignPipeline(models_dir, use_gate=False)
    wide = pipe._detector(pipe.wide_model)(dashcam_frame, 0.35)
    square = pipe._detector(pipe.square_model)(dashcam_frame, 0.35)
    assert pipe.wide_model.name == "detector_384x640.onnx"
    assert set(wide[2].tolist()) == set(square[2].tolist())


def test_gate_passes_a_frame_with_signs(models_dir, dashcam_frame):
    pipe = RoadSignPipeline(models_dir, use_gate=True)
    assert pipe.gate is not None and 0 < pipe.gate.threshold < 1
    result = pipe(dashcam_frame)
    assert result.ran_detector and result.gate_prob >= pipe.gate.threshold and len(result) > 0


def test_frames_below_the_gate_threshold_skip_the_detector(models_dir, dashcam_frame):
    pipe = RoadSignPipeline(models_dir, use_gate=True)
    pipe.gate.threshold = 1.01  # nothing can pass
    skipped = pipe(dashcam_frame)
    assert not skipped.ran_detector and len(skipped) == 0 and skipped.gate_prob is not None
    assert pipe.stats["frames"] == 1 and pipe.stats["detector_runs"] == 0
    assert pipe.draw(dashcam_frame, skipped).shape == dashcam_frame.shape


def test_tiling_still_finds_the_signs(models_dir, dashcam_frame):
    pipe = RoadSignPipeline(models_dir, use_gate=False, tiles="2x2")
    codes = {pipe.classes[int(c)]["code"] for c in pipe(dashcam_frame).class_ids}
    assert EXPECTED_CODES <= codes


def test_drawing_keeps_the_frame_size(models_dir, dashcam_frame, classes):
    pipe = RoadSignPipeline(models_dir, use_gate=True)
    result = pipe(dashcam_frame)
    out = pipe.draw(dashcam_frame, result)
    assert out.shape == dashcam_frame.shape and out.dtype == np.uint8 and not np.array_equal(out, dashcam_frame)
    # unknown class ids and empty inputs must not crash
    assert draw_detections(dashcam_frame, [[1, 1, 30, 30]], classes, [999]).shape == dashcam_frame.shape
    assert draw_detections(dashcam_frame, [], classes, []).shape == dashcam_frame.shape


def test_panel_mode_appends_a_side_panel(models_dir, dashcam_frame, classes):
    pipe = RoadSignPipeline(models_dir, use_gate=False, smooth=True, panel=True)
    for _ in range(3):  # the tracker confirms signs after two frames
        result = pipe(dashcam_frame)
    out = pipe.draw(dashcam_frame, result)
    assert out.shape[0] == dashcam_frame.shape[0] and out.shape[1] > dashcam_frame.shape[1]
    assert len(pipe.memory.entries()) == len(result) > 0
    assert render_panel(dashcam_frame, [], classes).shape[0] == dashcam_frame.shape[0]


def test_cli_on_an_image_folder(models_dir, tmp_path, capsys):
    out_dir = tmp_path / "out"
    main(["--source", str(DATA), "--out", str(out_dir), "--models", str(models_dir)])
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[0])
    assert summary["n_signs"] >= len(EXPECTED_CODES)
    assert read_image(out_dir / "dashcam_frame_det.jpg") is not None


def test_cli_on_a_video_with_prelabel_export(models_dir, dashcam_frame, tmp_path, capsys):
    import cv2

    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, dashcam_frame.shape[1::-1])
    for _ in range(6):
        writer.write(cv2.cvtColor(dashcam_frame, cv2.COLOR_RGB2BGR))
    writer.release()
    main(["--source", str(video), "--models", str(models_dir), "--export-frames", str(tmp_path / "pre"),
          "--every", "3"])
    summary = json.loads(capsys.readouterr().out)
    assert summary["frames"] == 6 and (tmp_path / "clip_annotated.mp4").exists()
    labels = sorted((tmp_path / "pre" / "labels").glob("*.txt"))
    assert [p.stem for p in labels] == ["clip_000000", "clip_000003"]
    # pre-labels come from the tracked output, which confirms a sign on its second frame
    assert len(labels[1].read_text().splitlines()) >= len(EXPECTED_CODES)


def test_gate_checkpoint_matches_the_onnx_export(models_dir):
    torch = pytest.importorskip("torch")
    import onnxruntime as ort

    from roadsigns.training.gate_model import GateExport, load_gate

    gate, checkpoint = load_gate(models_dir / "gate" / "gate.pt")
    w, h = checkpoint["input_wh"]
    x = torch.rand(1, 3, h, w)
    with torch.no_grad():
        expected = float(GateExport(gate)(x))
    session = ort.InferenceSession(str(models_dir / "gate" / "gate.onnx"), providers=["CPUExecutionProvider"])
    assert float(session.run(None, {"images": x.numpy()})[0].ravel()[0]) == pytest.approx(expected, abs=1e-4)
