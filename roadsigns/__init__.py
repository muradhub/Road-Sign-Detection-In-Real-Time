"""Real-time road-sign detection for Azerbaijan.

Inference runs on ONNX Runtime only (no PyTorch needed):

    >>> from roadsigns import RoadSignPipeline
    >>> from roadsigns.media import read_image
    >>> pipe = RoadSignPipeline()                       # uses the models shipped in ./models
    >>> image = read_image("street.jpg")
    >>> result = pipe(image)                            # FrameResult: boxes, scores, class_ids, ...
    >>> annotated = pipe.draw(image, result)

Training code (dataset building, the gate model, mobile export) lives in :mod:`roadsigns.training`.
"""

from .classes import load_classes
from .models import Detector, Gate
from .pipeline import DEFAULT_MODEL_DIR, FrameResult, RoadSignPipeline
from .rendering import draw_detections

__version__ = "1.0.0"
__all__ = ["DEFAULT_MODEL_DIR", "Detector", "FrameResult", "Gate", "RoadSignPipeline", "draw_detections",
           "load_classes"]
