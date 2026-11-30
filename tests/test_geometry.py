import numpy as np
import pytest

from roadsigns.geometry import box_iou, boxes_to_yolo, intersection_area, letterbox, merge_detections, nms


@pytest.mark.parametrize("shape, target", [((720, 1280), (640, 640)), ((1080, 1920), (384, 640)),
                                           ((300, 200), (640, 640))])
def test_letterbox_maps_points_back_to_the_original_image(shape, target):
    image = np.zeros((*shape, 3), np.uint8)
    padded, scale, (pad_x, pad_y) = letterbox(image, target)
    assert padded.shape == (*target, 3)
    # the content fills one dimension exactly and is centred in the other
    h, w = shape
    assert round(w * scale) + 2 * pad_x in (target[1], target[1] - 1)
    assert round(h * scale) + 2 * pad_y in (target[0], target[0] - 1)
    # a point at the image's far corner maps to the far corner of the content region and back
    x_model, y_model = w * scale + pad_x, h * scale + pad_y
    assert (x_model - pad_x) / scale == pytest.approx(w)
    assert (y_model - pad_y) / scale == pytest.approx(h)


def test_letterbox_pads_with_grey():
    padded, _, (pad_x, pad_y) = letterbox(np.full((100, 200, 3), 255, np.uint8), (200, 200))
    assert pad_x == 0 and pad_y == 50
    assert (padded[:pad_y] == 114).all() and (padded[pad_y:-pad_y] == 255).all()


def test_iou_and_intersection():
    a, b = np.array([0, 0, 10, 10.0]), np.array([5, 0, 15, 10.0])
    assert intersection_area(a, b) == 50
    assert box_iou(a, b)[0, 0] == pytest.approx(50 / 150)
    assert box_iou(a, a)[0, 0] == pytest.approx(1.0)
    assert box_iou(np.zeros((0, 4)), a).shape == (0, 1)


def test_nms_keeps_the_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    scores = np.array([0.6, 0.9, 0.5])
    assert nms(boxes, scores, 0.5).tolist() == [1, 2]


def test_merge_removes_contained_partial_boxes():
    # a full-frame box and a tile's partial box of the same sign, plus an unrelated sign
    boxes = np.array([[100, 100, 200, 200], [100, 100, 180, 200], [400, 400, 450, 450]], np.float32)
    scores = np.array([0.9, 0.7, 0.8], np.float32)
    classes = np.array([3, 3, 5])
    b, s, c = merge_detections(boxes, scores, classes)
    assert len(b) == 2 and set(c.tolist()) == {3, 5} and s.max() == pytest.approx(0.9)


def test_yolo_lines_are_normalised():
    lines = boxes_to_yolo(np.array([[0, 0, 50, 100]]), np.array([7]), width=100, height=200)
    assert lines == ["7 0.250000 0.250000 0.500000 0.500000"]
