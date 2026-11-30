import numpy as np
import pytest

from roadsigns.tracking import SignMemory, SignTracker


def _frame(*dets):
    """dets: (x1, y1, x2, y2, score, class_id)"""
    arr = np.array(dets, float).reshape(-1, 6)
    return arr[:, :4], arr[:, 4], arr[:, 5].astype(int)


def test_a_sign_is_confirmed_after_min_hits():
    tracker = SignTracker(min_hits=2)
    assert len(tracker.update(*_frame((10, 10, 50, 50, 0.9, 1)))[0]) == 0  # first sighting: not shown yet
    boxes, _, classes = tracker.update(*_frame((12, 10, 52, 50, 0.9, 1)))
    assert len(boxes) == 1 and classes[0] == 1


def test_a_missed_frame_is_bridged_then_the_track_expires():
    tracker = SignTracker(min_hits=1, hold=2)
    tracker.update(*_frame((10, 10, 50, 50, 0.9, 1)))
    empty = _frame()
    assert len(tracker.update(*empty)[0]) == 1   # held through a missed frame
    assert len(tracker.update(*empty)[0]) == 1
    assert len(tracker.update(*empty)[0]) == 0   # gone after `hold` misses


def test_label_is_the_confidence_weighted_majority():
    tracker = SignTracker(min_hits=1)
    for cls, score in [(4, 0.9), (4, 0.8), (7, 0.6), (4, 0.85)]:
        _, _, classes = tracker.update(*_frame((10, 10, 50, 50, score, cls)))
    assert classes.tolist() == [4]


def test_neighbouring_signs_keep_their_identities():
    tracker = SignTracker(min_hits=1)
    tracker.update(*_frame((10, 10, 50, 50, 0.9, 1), (60, 10, 100, 50, 0.9, 2)))
    first_ids = tracker.last_ids.copy()
    tracker.update(*_frame((14, 10, 54, 50, 0.9, 1), (64, 10, 104, 50, 0.9, 2)))
    assert sorted(tracker.last_ids.tolist()) == sorted(first_ids.tolist())


def test_sign_memory_numbers_and_forgets():
    memory = SignMemory(keep_frames=2, max_items=6, crop_px=32)
    image = np.zeros((100, 100, 3), np.uint8)
    memory.update(image, [[10, 10, 30, 30]], [0.9], [3], [101])
    memory.update(image, [[40, 40, 60, 60]], [0.8], [5], [102])
    assert memory.number(101) == 1 and memory.number(102) == 2
    entries = memory.entries()
    assert entries[0]["active"] and entries[0]["cls"] == 5 and not entries[1]["active"]
    for _ in range(3):
        memory.update(image, [], [], [], [])
    assert memory.entries() == []


def test_predict_moves_tracks_with_their_per_frame_velocity():
    tracker = SignTracker(min_hits=1, smoothing=1.0)
    tracker.update(*_frame((0, 0, 10, 10, 0.9, 1)))
    tracker.update(*_frame((4, 0, 14, 10, 0.9, 1)))   # velocity ~2 px/frame (half of the 4 px step, smoothed)
    v = tracker.tracks[0].velocity[0]
    boxes, _, _ = tracker.predict()
    assert boxes[0, 0] == pytest.approx(4 + v)
    # after two predicted frames, the next detection measures velocity over all three frames
    tracker.predict()
    tracker.update(*_frame((4 + 3 * 4, 0, 14 + 3 * 4, 10, 0.9, 1)))   # true motion: 4 px/frame
    assert tracker.tracks[0].velocity[0] == pytest.approx(0.5 * v + 0.5 * 4, rel=1e-5)
    assert tracker.tracks[0].misses == 0


def test_predict_does_not_count_as_a_miss():
    tracker = SignTracker(min_hits=1, hold=1)
    tracker.update(*_frame((10, 10, 50, 50, 0.9, 1)))
    for _ in range(5):
        assert len(tracker.predict()[0]) == 1
