# Real-Time Road Sign Detection for Azerbaijan

[![CI](https://github.com/muradhub/Road-Sign-Detection-In-Real-Time/actions/workflows/ci.yml/badge.svg)](https://github.com/muradhub/Road-Sign-Detection-In-Real-Time/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muradhub/Road-Sign-Detection-In-Real-Time/blob/main/notebooks/train_colab.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-AGPL--3.0-green)

Detects and names **119 classes of Azerbaijani road signs** in dashcam video and photos, designed to run on phones.
A YOLO26n detector (2.4 M parameters) is fine-tuned on 12,000 relabelled dashcam frames. In its `fast` profile it runs at
**~26 ms per frame on a single laptop CPU core** (INT8, region of interest), less than half the cost of the FP32 model,
for about 2 points of recall. An optional MobileNetV3 **"is there a sign?" gate** can skip the detector on empty frames.
The models are exported to ONNX (FP32 + INT8), LiteRT/TFLite and NCNN, and a dependency-light Python package runs the
whole pipeline with ONNX Runtime.

![Detections on a street in Baku](assets/baku_central_park.jpg)

<p align="center"><img src="assets/demo_tbilisi.gif" alt="Dashcam demo with a side panel of detected signs" width="100%"></p>

*Neither the photo nor the dashcam clip was seen during training. The clip is from Tbilisi, which uses the same
Vienna-convention signs; no openly licensed Azerbaijani dashcam footage exists. Sources: [assets/CREDITS.md](assets/CREDITS.md).*

## Highlights

- **A dataset that didn't exist.** There is no public Azerbaijani sign-detection dataset. Azerbaijani signs share the
  Soviet GOST 10807-78 / Vienna-convention design with Russian ones, so I mapped all 155 classes of the
  [Russian Traffic Sign Dataset](https://www.kaggle.com/datasets/watchman/rtsd-dataset) (179k frames) to Azerbaijani sign codes.
  I checked each one visually against the official sign images and **found and fixed mislabelled classes in RTSD itself**
  (e.g. its "right curve" and "left curve" are swapped relative to GOST).
- **An honest evaluation.** Kaggle's train/val split is random per frame, and **4,988 of its 5,000 validation frames are
  within 5 s of a training frame**. I re-split by 2-minute driving blocks with a guard band, so all test numbers come from
  drives never seen in training.
- **Streaming data access.** Instead of downloading the 18 GB dataset zip, a small HTTP-range-request reader pulls only the
  zip directory and the ~26k needed frames straight from Kaggle's storage.
- **Measured, not assumed, efficiency.** The gate idea is evaluated as a cascade: recall lost vs. compute saved, by sign size,
  plus a real-time single-core CPU experiment. Both a success case and its limits are reported below.
- **Profiled and optimised for CPU.** Convolutions take 69 % of the detector's time. Full-graph INT8 quantization (keeping
  the box head in float) plus cropping away the road and bonnet cut the cost per frame by **55 % (57 → 26 ms) for −1.8
  points of recall**. Simply lowering the input resolution was measured too and is a worse trade (see [Speed](#speed)).
- **Built for deployment.** Pre- and post-processing are written by hand (as a phone app would do them) and verified against
  Ultralytics' predictor on the same model. Each frame uses the model whose aspect ratio fits it best (16:9 video:
  384×640 instead of 640×640, −40 % compute). Optional tiling finds distant signs in 2K/4K input.

## Results

All numbers are on the **held-out test split**: 1,500 frames with signs plus 1,500 sign-free frames from drives not used for training.

**Detector (YOLO26n, 640 px, 119 classes)**

| Metric | Value |
|---|---:|
| mAP@50 / mAP@50-95 | **0.649** / 0.464 |
| Precision / recall (Ultralytics, all classes) | 0.618 / 0.624 |
| Signs found with the correct name (IoU ≥ 0.5, conf ≥ 0.35) | **80.3 %** |
| … large signs (≥ 6 % of frame height) | **95.1 %** |
| … small signs (3–6 %) | 84.2 % |
| … tiny, distant signs (< 3 %) | 55.1 % |
| Sign-free frames with any false detection | 8.7 % |

The most frequent classes reach AP@50 ≈ 0.9: pedestrian crossing 0.917, priority road 0.922, bus stop 0.927,
give way 0.907, speed limit 0.893 ([per-class AP](results/per_class_test_ap.csv)). Rare classes with only a few dozen
training boxes are much weaker, which pulls the mean down.

**Gate → detector cascade**

| | Detector only | Gate → detector |
|---|---:|---:|
| Sign recall (all sizes) | 80.3 % | 79.7 % |
| False alarms on sign-free frames | 8.7 % | **5.5 %** |
| Detector runs per 100 frames (real-world mix, 33 % sign frames) | 100 | **52** |
| Average CPU time per frame | 81.5 ms | **49.5 ms (−39 %)** |
| Worst-case CPU time per frame | 81.5 ms | 88.7 ms |

The gate (MobileNetV3-Small, 512×288 input, 7 ms) reaches ROC AUC 0.978. At the chosen threshold it keeps 98.2 % of
sign frames and skips 70.9 % of sign-free ones.

**Real-time single-core experiment.** Six held-out drives (1,494 frames) were replayed at 10 fps on one laptop CPU core
([tools/measure_cpu_load.py](tools/measure_cpu_load.py)). The average load dropped from 53.4 % to 47.8 %. Per drive, the
change ranged from **−37 %** (open road, 60 % of frames skipped) to **+13 %** (busy streets, where the gate rarely skips and
its own cost is added). The gate pays off on highways, not in dense city traffic. It is also camera-specific: on footage
from other cameras it passed every frame, so it must be retrained on the target camera. The detector has no such problem.

## Speed

Measured on **one thread of a laptop CPU** (Intel i7-1065G7, ONNX Runtime) with 1,200 held-out test frames, timing all
variants in interleaved rounds ([tools/evaluate_detectors.py](tools/evaluate_detectors.py),
[raw numbers](results/speed/detector_variants.json)). Recall is per sign with the correct class.

| Detector variant | ms / frame | Recall | Tiny signs | Large signs | mAP@50 |
|---|---:|---:|---:|---:|---:|
| 384×640 FP32 (`accurate` profile) | 57.2 | 78.8 % | 56.1 % | 93.5 % | 0.531 |
| 384×640 INT8 | 35.9 | 77.0 % | 50.5 % | 92.5 % | 0.521 |
| **Top 75 % of frame, 288×640 INT8 (`fast` profile)** | **25.7** | **77.0 %** | 52.0 % | 91.9 % | 0.518 |
| 320×576 INT8 (lower resolution instead of crop) | 26.9 | 71.6 % | 38.0 % | 93.2 % | 0.490 |
| 288×512 INT8 | 22.5 | 68.4 % | 31.5 % | 93.2 % | 0.457 |
| 256×448 INT8 | 19.1 | 59.7 % | 19.0 % | 90.6 % | 0.380 |

What worked and what didn't:

- **INT8 needs the whole graph.** Quantizing only the convolutions halved their cost but saved just 11 % overall: every
  SiLU activation then converts INT8 → float → INT8. Quantizing activations, concatenations and pooling too (with the box
  head and NMS kept in float) gives −37 %. The MobileNetV3 gate does not survive post-training quantization (ROC AUC
  0.97 → 0.56) and stays FP32.
- **Crop, don't shrink.** 98.7 % of test signs lie entirely in the top 75 % of a dashcam frame. Cropping keeps every sign
  pixel and drops 25 % of the work. Lowering the resolution saves similar compute but destroys distant signs (tiny-sign
  recall 52 % → 19–38 %).
- **The gate is no longer worth it by default.** In front of the fast detector it saves only 10 % on average (34 → 30 ms on
  the real-world frame mix), makes frames with signs 40 % slower and costs 1.5 points of recall
  ([pipeline benchmark](results/speed/pipeline_profiles.json)). It is now opt-in (`--gate`).
- **Frame skipping helps only on high-fps cameras.** With `--detect-every N` the tracker moves boxes along between detector
  runs. On a 30 fps video, a detector at 15 Hz (`N=2`) still reproduces 88 % of what per-frame detection shows (92 % with
  the tracker at 30 Hz), 10 Hz gives 83 %, and 3 Hz collapses to 42 %
  ([results](results/speed/frame_skipping_30fps_video.json)). `--detect-every 2` halves the CPU again (~13 ms per frame
  on average) when the battery matters more than the last few signs.
- **A tracker bug found on the way.** On 6 fps drives, nearby signs move about one sign-width per frame, and the
  tracker's per-frame constants (tuned on slow footage) dropped recall from 83 % to 41 %. Smoothing and coasting are now
  defined in *time* rather than frames, which restores 79 % recall at 85 % precision
  ([results](results/speed/frame_skipping_rtsd_6fps.json)).

For reference, on a 2-vCPU Colab Xeon (FP32): detector 81.5 ms at 640×640 and 48 ms at 384×640, gate 7.2 ms.

## How it works

```mermaid
flowchart LR
    A[Camera frame<br/>any resolution] --> B{Optional gate<br/>MobileNetV3-Small<br/>512x288}
    B -- "p(sign) < threshold" --> S[Skip frame]
    B -- "p(sign) >= threshold" --> R[Crop to top 75 %<br/>fast profile]
    R --> C[Letterbox to the model<br/>with the closest aspect]
    C --> D[YOLO26n detector<br/>INT8 or FP32]
    D --> E[Map boxes back to<br/>original pixels]
    E --> F[Tracker: confirm, smooth,<br/>majority-vote class]
    F --> G[Labels / side panel]
```

1. **Gate (optional, `--gate`).** It sees the whole frame, downscaled with no crop so signs at the edges are kept, and
   outputs P(sign). Its threshold is set on validation data to keep 97 % of sign frames.
2. **Detector.** In the `fast` profile, landscape frames are cropped to their top 75 %. The frame is letterboxed to the
   model whose aspect ratio fits best (a cropped 16:9 frame → 288×640, plain 16:9 → 384×640, portrait → 640×640). The
   model returns up to 300 `x1, y1, x2, y2, score, class` rows with no NMS needed, and the boxes are mapped back onto
   the full-resolution frame.
3. **Tiling (optional, offline).** For 2K/4K input, overlapping tiles are detected too. A distant sign then gets 2–3× more
   pixels, and duplicate boxes are merged.
4. **Tracker (video).** Confident detections are shown at once, weaker ones after a second sighting. Tracks coast through
   misses for up to 0.15 s, and box smoothing is defined in time, so it behaves the same at 6 and 30 fps. A sign's name
   is the confidence-weighted majority over recent detections, which removes flicker between similar classes. With
   `--detect-every N` the tracker also fills in the frames between detector runs.

## Quickstart

```bash
git clone https://github.com/muradhub/Road-Sign-Detection-In-Real-Time.git
cd Road-Sign-Detection-In-Real-Time
pip install -e ".[video]"          # ONNX Runtime + OpenCV; imageio-ffmpeg for H.264 output

roadsigns --source dashcam.mp4                         # -> dashcam_annotated.mp4 (fast profile)
roadsigns --source dashcam.mp4 --detect-every 2        # detector on every 2nd frame (30 fps input)
roadsigns --source dashcam.mp4 --profile accurate      # FP32 on the full frame
roadsigns --source dashcam.mp4 --panel --tiles auto    # side panel with zoomed signs, tiles for 2K/4K
roadsigns --source photos/ --out results/              # a folder of images (accurate profile)
roadsigns --source drive.mp4 --export-frames prelabels/ --every 10   # + YOLO pre-labels for annotation
```

The trained models are included in [`models/`](models/), so no download or GPU is needed. `--profile auto` (the
default) uses `fast` for video and `accurate` for photos, where signs can be anywhere in the frame.

### Python API

```python
from roadsigns import RoadSignPipeline
from roadsigns.media import read_image

pipe = RoadSignPipeline(profile="accurate")      # or "fast"; loads the models in models/
image = read_image("street.jpg")
result = pipe(image)                             # boxes, scores, class_ids, gate_prob, latency_ms
for box, cls, score in zip(result.boxes, result.class_ids, result.scores):
    info = pipe.classes[int(cls)]
    print(f"{info['code']} {info['name']}: {score:.2f} at {box.round()}")
annotated = pipe.draw(image, result)
```

## Models

| File | Format | Size | Notes |
|---|---|---:|---|
| `models/detector/detector_640x640.onnx` | ONNX FP32 | 9.5 MB | Input `1×3×640×640` RGB [0, 1], letterboxed. Output `1×300×6` |
| `models/detector/detector_384x640.onnx` | ONNX FP32 | 9.5 MB | Same weights, for 16:9 frames (−40 % compute) |
| `models/detector/detector_288x640_int8.onnx` | ONNX INT8 | 3.2 MB | `fast` profile: top 75 % of a 16:9 frame |
| `models/detector/detector_384x640_int8.onnx`, `detector_640x640_int8.onnx` | ONNX INT8 | 3.3 MB each | `fast` profile: uncropped / portrait frames |
| `models/detector/detector_640_int8.tflite` | LiteRT INT8 | 3.0 MB | For Android/iOS (CPU/NNAPI) |
| `models/detector/best.pt` | PyTorch | 5.3 MB | For further fine-tuning with Ultralytics |
| `models/gate/gate.onnx` | ONNX FP32 | 5.8 MB | Input `1×3×288×512` RGB [0, 1]. Output P(sign). Threshold in `gate_meta.json` |
| `models/gate/gate_int8.tflite`, `gate.pt` | LiteRT INT8, PyTorch | 1.8 / 5.9 MB | |
| `models/classes.json` | JSON | | Class id → Azerbaijani sign code, English name, group, source RTSD classes |

The training notebook also produces FP32 LiteRT, NCNN and (optionally) CoreML exports.

## Training

[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) reproduces everything on a free Colab T4 GPU in about
3.7 hours. It builds the dataset, trains and evaluates the detector and the gate, runs the cascade analysis and the mobile
exports, and downloads a zip in the same layout as `models/`. A `quick` mode runs every step on a small subset in
minutes. Training resumes from Google Drive checkpoints after a disconnect.

| Setting | Value |
|---|---|
| Data | 12,000 training frames (rare classes first) + 8 % sign-free background frames; 1,500 val / 1,500 test |
| Detector | YOLO26n from COCO weights, 640 px, batch 32, 1.6 h budget (29 epochs), cosine LR, mosaic; **no horizontal flips** (they would swap left/right signs) |
| Gate | MobileNetV3-Small (ImageNet), 9,000 sign-free + sign frames, 10 epochs, AdamW + one-cycle, class-balanced BCE |
| Classes | 112 specific signs + 7 group "other" classes for signs that are rare or don't exist in Azerbaijan |
| Export | FP32 ONNX at 640×640 and 384×640; INT8 ONNX of both plus a 288×640 crop model (calibrated on validation frames); LiteRT FP32/INT8, NCNN |

## Repository layout

```
roadsigns/              inference package (NumPy, OpenCV, Pillow, ONNX Runtime)
  pipeline.py           gate -> detector -> tracker -> drawing
  models.py             ONNX Runtime wrappers with hand-written pre/post-processing
  tracking.py           flicker-free tracking and the side-panel memory
  rendering.py          label cards with collision-free placement, side panel
  geometry.py, media.py, cli.py
  training/             catalogue + RTSD mapping, streaming RTSD reader, leak-free split,
                        metrics, gate model, INT8 quantization, mobile export job
notebooks/              Colab training notebook
models/                 trained models (ONNX, LiteRT, PyTorch) and the class list
results/                test metrics, per-class AP, cascade and CPU experiments, speed study, plots
data/                   class counts, RTSD -> Azerbaijani mapping, label list
tools/                  held-out evaluation set builder, speed/accuracy benchmarks, INT8 quantization,
                        frame-skipping evaluation, real-time CPU-load experiment
tests/                  unit and integration tests (run on CPU, use the shipped models)
```

## Limitations and next steps

- **Domain gap.** Training data is Russian dashcam footage. Sign shapes and colours match Azerbaijani signs, but Latin-script
  text plates (e.g. bus stop "AVTOBUS") and Baku street scenes differ. The fastest improvement is a few hundred labelled
  Azerbaijani frames: `--export-frames` produces pre-labels to correct, and the notebook merges them via `EXTRA_YOLO_DATASETS`.
- **Speed-limit values.** RTSD has a single speed-limit class, so the value (40, 60, …) is not read. A small crop classifier
  on `3.24` boxes would add it.
- **On-device validation.** The LiteRT exports were produced, but the post-export check in Colab's interpreter failed in the
  XNNPACK delegate. They still need to be benchmarked on a phone. The 288×640 crop model exists as INT8 ONNX; its LiteRT
  version requires a re-run of the notebook's export step on Linux.
- **Smaller input via retraining.** The resolution study used the 640-px-trained weights as is. Fine-tuning at the crop
  model's input size could recover some of the INT8/crop recall loss.
- **Gate generalisation.** The gate needs footage from the target camera (see the CPU experiment above).

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest -q        # 42 tests; the integration tests run the shipped models on CPU
```

## License

[AGPL-3.0](LICENSE), because the detector is trained with [Ultralytics](https://github.com/ultralytics/ultralytics)
(AGPL-3.0). RTSD is a research dataset; check both licences before any commercial use. Demo media credits are in
[assets/CREDITS.md](assets/CREDITS.md).
