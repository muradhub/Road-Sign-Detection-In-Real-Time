import numpy as np
import pytest

from roadsigns.training import catalogue, splits
from roadsigns.training.metrics import match_detections, roc_auc


# ---------------------------------------------------------------------------------------------- catalogue
def test_every_mapped_code_has_a_name():
    assert all(code in catalogue.SIGN_NAMES for code in catalogue.RTSD_TO_AZ.values())
    assert all(f"{g}.x" in catalogue.SIGN_NAMES for g in catalogue.GROUP_NAMES)


def test_visually_verified_corrections():
    # RTSD's labels for these classes contradict their GOST codes; the catalogue follows the images.
    assert catalogue.SIGN_NAMES[catalogue.map_rtsd_class("1_11")] == "Dangerous curve to the right"
    assert catalogue.SIGN_NAMES[catalogue.map_rtsd_class("1_11_1")] == "Dangerous curve to the left"


def test_unknown_and_unmapped_classes_fall_back_to_their_group():
    assert catalogue.map_rtsd_class("5_20") == "5.x"     # exists in Russia only
    assert catalogue.map_rtsd_class("6_99") == "5.x"     # unknown RTSD group-6 class -> Azerbaijani group 5
    assert catalogue.group_fallback("3.24") == "3.x"


def test_codes_sort_naturally():
    codes = ["1.10", "1.2", "1.x", "1.11.2", "1.11.1"]
    assert sorted(codes, key=catalogue.code_sort_key) == ["1.2", "1.10", "1.11.1", "1.11.2", "1.x"]


def test_catalogue_text_is_ascii():
    texts = list(catalogue.SIGN_NAMES.values()) + list(catalogue.MAPPING_NOTES.values())
    assert all(t.isascii() for t in texts)


# ---------------------------------------------------------------------------------------------- splits
def test_frame_time_parsing():
    assert splits.parse_frame_time("autosave09_10_2012_13_00_52_3.jpg") == ("2012-10-09", 13 * 3600 + 52 + 0.5)
    assert splits.parse_frame_time("autosave09_10_2012_13_00_52.jpg") == ("2012-10-09", 13 * 3600 + 52)
    assert splits.parse_frame_time("other.jpg") == (None, None)


def test_frames_of_one_driving_block_share_a_split():
    date = "2013-04-16"
    block_start = 100 * splits.BLOCK_SECONDS
    seen = {splits.assign_split("x", date, block_start + t) for t in range(splits.GUARD_SECONDS + 1,
                                                                          splits.BLOCK_SECONDS - splits.GUARD_SECONDS)}
    assert len(seen) == 1


def test_split_shares_and_guard_band():
    names = [f"autosave01_01_2013_{h:02d}_{m:02d}_{s:02d}.jpg"
             for h in range(24) for m in range(60) for s in (5, 30, 55)]
    info = splits.index_frames(names)
    counts = {k: sum(v[2] == k for v in info.values()) for k in ("train", "val", "test", "guard")}
    assert 0.75 < counts["train"] / len(names) < 0.95
    assert counts["guard"] > 0
    for _, seconds, split in info.values():  # val/test frames are never close to a block border
        offset = seconds % splits.BLOCK_SECONDS
        if split in ("val", "test"):
            assert splits.GUARD_SECONDS <= offset <= splits.BLOCK_SECONDS - splits.GUARD_SECONDS


def test_sign_free_frames_keep_a_time_gap_to_labelled_frames():
    names = [f"autosave01_01_2013_10_00_{s:02d}.jpg" for s in range(60)]
    info = splits.index_frames(names)
    labelled = {names[30]: {}}
    free = splits.sign_free_frames(names, labelled, info, gap_seconds=3)
    seconds = sorted(info[n][1] % 60 for n in free)
    assert all(abs(s - 30) > 3 for s in seconds) and len(free) == 60 - 7


# ---------------------------------------------------------------------------------------------- metrics
def test_roc_auc():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5  # ties
    assert np.isnan(roc_auc([1, 1], [0.2, 0.3]))


def test_roc_auc_matches_rank_formula_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.round(rng.random(200), 1)  # many ties
    pos, neg = p[y == 1], p[y == 0]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    expected = wins / (len(pos) * len(neg))
    assert roc_auc(y, p) == pytest.approx(expected)


def test_match_detections_requires_class_and_overlap():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    gt_cls = np.array([1, 2])
    pred = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [0, 0, 10, 10]], float)
    hits = match_detections(gt, gt_cls, pred, np.array([1, 3, 1]), np.array([0.9, 0.9, 0.8]))
    assert hits.tolist() == [True, False]  # second sign: wrong class; duplicate prediction cannot match twice


def test_mean_average_precision():
    from roadsigns.training.metrics import mean_average_precision

    gt = (np.array([[0, 0, 10, 10]]), np.array([1]))
    perfect = [(*gt, np.array([[0, 0, 10, 10]]), np.array([1]), np.array([0.9]))]
    assert mean_average_precision(perfect)[0] == pytest.approx(1.0)
    wrong_class = [(*gt, np.array([[0, 0, 10, 10]]), np.array([2]), np.array([0.9]))]
    assert mean_average_precision(wrong_class)[0] == 0.0
    # a confident false positive ranked above the true positive halves precision at full recall
    fp_first = [(*gt, np.array([[50, 50, 60, 60], [0, 0, 10, 10]]), np.array([1, 1]), np.array([0.9, 0.8]))]
    assert mean_average_precision(fp_first)[0] == pytest.approx(0.5, abs=0.01)
