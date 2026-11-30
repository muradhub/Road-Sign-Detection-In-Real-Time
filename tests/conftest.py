from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="session")
def models_dir() -> Path:
    if not (MODELS / "detector" / "detector_640x640.onnx").exists():
        pytest.skip("trained models not available")
    return MODELS


@pytest.fixture(scope="session")
def dashcam_frame():
    from roadsigns.media import read_image

    return read_image(DATA / "dashcam_frame.jpg")


@pytest.fixture(scope="session")
def classes(models_dir):
    from roadsigns import load_classes

    return load_classes(models_dir / "classes.json")
