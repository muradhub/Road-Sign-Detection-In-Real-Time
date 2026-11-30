"""Training-side code used by ``notebooks/train_colab.ipynb``.

* :mod:`.catalogue` - Azerbaijani sign catalogue and RTSD -> Azerbaijani class mapping
* :mod:`.rtsd`      - streaming access to the RTSD zip on Kaggle, annotation loading
* :mod:`.splits`    - leak-free split by driving blocks, sign-free frame selection
* :mod:`.metrics`   - ROC AUC and per-sign matching
* :mod:`.gate_model` - the MobileNet gate (requires PyTorch)
* :mod:`.export_mobile` - LiteRT / NCNN / CoreML export job (requires Ultralytics)
* :mod:`.quantization` - static INT8 quantization for ONNX Runtime (head and NMS stay in float)
"""
