"""Leak-free train/val/test split of dashcam frames, and selection of sign-free frames.

RTSD frames are sampled at about 5 fps, so neighbouring frames are near-duplicates. Kaggle's split is random per
frame: 4,988 of its 5,000 validation frames lie within 5 s of a training frame, which inflates validation scores.
Here frames are split by **2-minute driving blocks** instead (85 / 7.5 / 7.5 %), and val/test frames within 10 s
of a block border are discarded as a guard band. Frames from one block always land in the same split.
"""

from __future__ import annotations

import bisect
import hashlib
import re
from collections import defaultdict

BLOCK_SECONDS = 120     # length of a driving block assigned to one split
GUARD_SECONDS = 10      # val/test frames this close to a block border are dropped ("guard")
NEGATIVE_GAP_SECONDS = 3.0  # an unlabelled frame is "sign-free" only if no labelled frame is this close in time
VAL_SHARE, TEST_SHARE = 0.075, 0.075

# RTSD file names encode the capture time: autosave<DD>_<MM>_<YYYY>_<hh>_<mm>_<ss>[_<k>].jpg
_TIMESTAMP = re.compile(r"autosave(\d\d)_(\d\d)_(\d{4})_(\d\d)_(\d\d)_(\d\d)(?:_(\d+))?\.jpg$")


def parse_frame_time(name: str) -> tuple[str | None, float | None]:
    """``("YYYY-MM-DD", seconds since midnight)`` from an RTSD frame name, or ``(None, None)`` if unparsable.

    The optional suffix ``_k`` numbers frames within one second (about 6 per second).
    """
    match = _TIMESTAMP.search(name)
    if not match:
        return None, None
    day, month, year, hh, mm, ss, k = match.groups()
    return f"{year}-{month}-{day}", int(hh) * 3600 + int(mm) * 60 + int(ss) + int(k or 0) / 6.0


def _uniform(key: str) -> float:
    """Deterministic pseudo-random number in [0, 1] from a string."""
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _split_from_uniform(u: float) -> str:
    return "val" if u < VAL_SHARE else "test" if u < VAL_SHARE + TEST_SHARE else "train"


def assign_split(name: str, date: str | None, seconds: float | None, seed: int = 0) -> str:
    """Split of one frame: ``"train"``, ``"val"``, ``"test"`` or ``"guard"`` (unused)."""
    if date is None:  # unparsable name: hash the name itself
        return _split_from_uniform(_uniform(f"{name}|{seed}"))
    block = int(seconds // BLOCK_SECONDS)
    split = _split_from_uniform(_uniform(f"{date}|{block}|{seed}"))
    offset = seconds - block * BLOCK_SECONDS
    if split != "train" and (offset < GUARD_SECONDS or offset > BLOCK_SECONDS - GUARD_SECONDS):
        split = "guard"  # too close to a neighbouring (possibly training) block
    return split


def index_frames(names, seed: int = 0) -> dict[str, tuple[str | None, float | None, str]]:
    """``name -> (date, seconds, split)`` for every frame."""
    info = {}
    for name in names:
        date, seconds = parse_frame_time(name)
        info[name] = (date, seconds, assign_split(name, date, seconds, seed))
    return info


def sign_free_frames(all_frames, labelled, frame_info, gap_seconds: float = NEGATIVE_GAP_SECONDS) -> list[str]:
    """Unlabelled frames with no labelled frame within ``gap_seconds`` on the same day.

    Roughly two thirds of RTSD frames carry no labels. Those far enough from any labelled frame are reliable
    "no sign" examples, from the same cameras as the positives, so a classifier cannot cheat by recognising the
    camera or dataset.
    """
    times = defaultdict(list)
    for name in labelled:
        date = frame_info.get(name, (None,))[0]
        if date:
            times[date].append(frame_info[name][1])
    for values in times.values():
        values.sort()

    def far_from_signs(name: str) -> bool:
        date, t, _ = frame_info[name]
        if date is None:
            return False
        stamps = times.get(date, [])
        i = bisect.bisect_left(stamps, t)
        return all(abs(stamps[j] - t) > gap_seconds for j in (i - 1, i) if 0 <= j < len(stamps))

    return [n for n in all_frames if n not in labelled and far_from_signs(n)]
