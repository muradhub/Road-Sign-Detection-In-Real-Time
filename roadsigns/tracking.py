"""Temporal smoothing for video: a light-weight multi-object tracker and the side-panel "sign memory"."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .geometry import intersection_area


@dataclass
class _Track:
    track_id: int
    box: np.ndarray                 # smoothed (x1, y1, x2, y2)
    velocity: np.ndarray            # per-frame box displacement, used to extrapolate through missed frames
    score: float
    class_id: int
    hits: int = 1                   # frames in which the track was matched
    misses: int = 0                 # consecutive frames without a match
    history: list[tuple[int, float]] = field(default_factory=list)  # recent (class_id, score) votes
    anchor: np.ndarray | None = None  # box at the last update(); velocity is measured from here
    frames_since_update: int = 0      # frames advanced by predict() since the last update()

    def __post_init__(self):
        if self.anchor is None:
            self.anchor = self.box.copy()


class SignTracker:
    """Removes flicker from per-frame detections.

    * A sign is shown only after it has been matched in ``min_hits`` frames (suppresses one-frame false alarms).
    * It is kept for ``hold`` frames after it disappears, moving with its last velocity (bridges missed frames).
    * Its name is the confidence-weighted majority class of its last ``history`` detections (stops the label from
      jumping between similar classes).

    Matching uses IoU, or, for small fast-moving signs whose boxes no longer overlap between frames, the centre
    distance relative to the sign size. The distance rule only matches the *same* class, so two neighbouring
    signs on one pole are never swapped.

    For frame skipping, call :meth:`predict` on frames without detections: tracks move on with their per-frame
    velocity, and the next :meth:`update` measures velocity over all frames since the previous detection.
    ``hold`` counts missed *detector runs*, not frames.
    """

    def __init__(self, min_hits: int = 2, hold: int = 4, iou_threshold: float = 0.15,
                 distance_threshold: float = 1.3, history: int = 9, smoothing: float = 0.7,
                 confirm_score: float | None = None):
        self.min_hits, self.hold, self.history, self.confirm_score = min_hits, hold, history, confirm_score
        self.iou_threshold, self.distance_threshold, self.smoothing = iou_threshold, distance_threshold, smoothing
        self.tracks: list[_Track] = []
        self.next_id = 1
        self.last_ids = np.zeros(0, int)  # ids of the tracks returned by the last update(), in output order

    @classmethod
    def for_update_rate(cls, updates_per_second: float, **overrides) -> SignTracker:
        """Tracker whose smoothing and coasting are defined in *time*, for a given detector update rate.

        Signs move much further between updates at low rates (on 6 fps RTSD drives a nearby sign moves about one
        sign-width per frame), so per-frame constants tuned for 30 fps misplace boxes there. Here:

        * the weight of the old (predicted) position decays as 0.3 per 1/30 s: 0.7 detection weight at 30 updates/s,
          practically pure detections at 6 updates/s;
        * tracks coast through missed detections for at most 0.15 s (4 updates at 30/s, none at 6/s);
        * confident detections (>= 0.5) are shown at once, weaker ones after a second sighting;
        * same-class matches may be up to 2 sign sizes apart.

        On three held-out 6 fps RTSD drives this keeps recall/precision at the level of raw detections
        (81 % / 81 %), while the old fixed settings dropped recall to 45 %.
        """
        rate = max(1e-3, float(updates_per_second))
        params = dict(smoothing=1 - 0.3 ** (30 / rate), hold=int(0.15 * rate + 1e-9), distance_threshold=2.0,
                      confirm_score=0.5, min_hits=2)
        params.update(overrides)
        return cls(**params)

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        inter = intersection_area(a, b)
        return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)

    @staticmethod
    def _relative_distance(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        """Centre distance in units of the mean sign size, and the size ratio of the two boxes."""
        size_a = math.sqrt(max(1.0, (a[2] - a[0]) * (a[3] - a[1])))
        size_b = math.sqrt(max(1.0, (b[2] - b[0]) * (b[3] - b[1])))
        centre_dist = math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
        return centre_dist / ((size_a + size_b) / 2), max(size_a, size_b) / min(size_a, size_b)

    @staticmethod
    def _majority_class(track: _Track) -> int:
        votes: dict[int, float] = defaultdict(float)
        for class_id, score in track.history:
            votes[class_id] += score
        return max(votes, key=votes.get)

    def update(self, boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray):
        """Feed one frame of detections; returns the smoothed ``(boxes, scores, class_ids)`` to display."""
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)

        # 1. Score every plausible (track, detection) pair against the track's predicted position.
        pairs = []
        for ti, track in enumerate(self.tracks):
            predicted = track.box + track.velocity
            for j, box in enumerate(boxes):
                iou = self._iou(predicted, box)
                dist, size_ratio = self._relative_distance(predicted, box)
                same_class = track.class_id == int(class_ids[j])
                close = iou >= self.iou_threshold or (dist <= self.distance_threshold and same_class)
                if close and size_ratio <= 2.2:
                    quality = iou + 0.5 * max(0.0, 1 - dist / self.distance_threshold) + (0.2 if same_class else 0.0)
                    pairs.append((quality, ti, j))

        # 2. Greedy one-to-one assignment, best pairs first.
        matched_tracks, matched_dets = set(), set()
        for _, ti, j in sorted(pairs, reverse=True):
            if ti in matched_tracks or j in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(j)
            track = self.tracks[ti]
            new_box = self.smoothing * boxes[j] + (1 - self.smoothing) * (track.box + track.velocity)
            # per-frame velocity, measured over the frames since the last detector update
            measured = (new_box - track.anchor) / (track.frames_since_update + 1)
            # the first measurement is taken as is; later ones are averaged with the running estimate
            track.velocity = measured if track.hits == 1 else 0.5 * track.velocity + 0.5 * measured
            track.box, track.score = new_box, float(scores[j])
            track.anchor, track.frames_since_update = new_box.copy(), 0
            track.hits, track.misses = track.hits + 1, 0
            track.history = (track.history + [(int(class_ids[j]), float(scores[j]))])[-self.history:]
            track.class_id = self._majority_class(track)

        # 3. Unmatched tracks coast on their velocity (which decays); unmatched detections start new tracks.
        for ti, track in enumerate(self.tracks):
            if ti not in matched_tracks:
                track.misses += 1
                track.box = track.box + track.velocity
                track.velocity = track.velocity * 0.7
                track.anchor, track.frames_since_update = track.box.copy(), 0
        for j in range(len(boxes)):
            if j not in matched_dets:
                self.tracks.append(_Track(self.next_id, boxes[j].copy(), np.zeros(4, np.float32), float(scores[j]),
                                          int(class_ids[j]), history=[(int(class_ids[j]), float(scores[j]))]))
                self.next_id += 1

        # 4. Keep boxes valid, drop stale tracks, report the confirmed ones.
        for track in self.tracks:
            b = track.box
            b[2], b[3] = max(b[2], b[0] + 2), max(b[3], b[1] + 2)
        self.tracks = [t for t in self.tracks if t.misses <= self.hold]
        return self._shown()

    def predict(self):
        """Advance all tracks by one frame without detections (frame skipping); returns what to display."""
        for track in self.tracks:
            track.box = track.box + track.velocity
            track.box[2], track.box[3] = max(track.box[2], track.box[0] + 2), max(track.box[3], track.box[1] + 2)
            track.frames_since_update += 1
        return self._shown()

    def _shown(self):
        shown = [t for t in self.tracks if t.hits >= self.min_hits
                 or (self.confirm_score is not None and t.score >= self.confirm_score)]
        self.last_ids = np.array([t.track_id for t in shown], int)
        if not shown:
            return np.zeros((0, 4), np.float32), np.zeros(0), np.zeros(0, int)
        return (np.array([t.box for t in shown], np.float32), np.array([t.score for t in shown]),
                np.array([t.class_id for t in shown], int))


class SignMemory:
    """Remembers recently seen signs for the side panel, so viewers have time to read them.

    Each tracked sign keeps its best crop (the largest box, i.e. when it was closest and sharpest) and stays listed
    for ``keep_frames`` frames after it leaves the view. Signs get small, reusable numbers (1..``max_items``) that
    link the panel entries to badges on the video.
    """

    def __init__(self, keep_frames: int = 75, max_items: int = 6, crop_px: int = 300):
        self.items: dict[int, dict] = {}
        self.frame = 0
        self.keep_frames, self.max_items, self.crop_px = keep_frames, max_items, crop_px

    def update(self, image_rgb: np.ndarray, boxes, scores, class_ids, track_ids) -> None:
        from .rendering import sign_crop  # imported here to avoid a module cycle

        self.frame += 1
        for box, score, class_id, track_id in zip(boxes, scores, class_ids, track_ids):
            item = self.items.get(int(track_id))
            if item is None:
                used = {v["num"] for v in self.items.values()}
                num = next(k for k in range(1, 1000) if k not in used)  # smallest free badge number
                item = self.items[int(track_id)] = dict(num=num, first=self.frame, area=-1.0, score=0.0, crop=None)
            area = float((box[2] - box[0]) * (box[3] - box[1]))
            if item["crop"] is None or (area > item["area"] and score >= 0.45):
                item["crop"], item["area"] = sign_crop(image_rgb, box, self.crop_px), area
            item.update(cls=int(class_id), score=max(item["score"], float(score)), last=self.frame)
        self.items = {k: v for k, v in self.items.items() if self.frame - v["last"] <= self.keep_frames}

    def number(self, track_id: int) -> int:
        """Badge number of a track (0 if it is not remembered)."""
        return self.items[int(track_id)]["num"] if int(track_id) in self.items else 0

    def entries(self) -> list[dict]:
        """Panel rows: signs visible in the current frame first, then the most recently seen ones."""
        ordered = sorted(self.items.values(), key=lambda v: (v["last"] != self.frame, -v["last"], v["first"]))
        return [dict(v, active=v["last"] == self.frame) for v in ordered[:self.max_items]]
