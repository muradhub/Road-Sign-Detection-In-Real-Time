"""Download a local evaluation set from the held-out RTSD test split (no full dataset download needed).

The split is the same leak-free split by driving blocks that the training notebook uses, so these frames come from
drives the models never saw. Three parts are written:

* ``still/``      labelled test frames + sign-free test frames (accuracy of a single-frame detector)
* ``sequences/``  consecutive frames of a few test drives (accuracy of frame skipping + tracking)
* ``calib/``      validation frames (calibration data for INT8 quantization; never used for scoring)

Labels are YOLO text files with the detector's class ids (RTSD classes mapped exactly as in training).

Usage:
    python tools/build_eval_set.py --out eval_data --positives 800 --negatives 400 --sequences 3
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from roadsigns.pipeline import DEFAULT_MODEL_DIR
from roadsigns.training import rtsd, splits
from roadsigns.training.catalogue import map_rtsd_class

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def class_lookup(model_dir: Path):
    """RTSD class -> detector class id, using the class actually used in training (rare classes -> group 'other')."""
    code_to_id = {c["code"]: c["id"] for c in json.loads((model_dir / "classes.json").read_text(encoding="utf-8"))}
    used = {}
    with open(DATA_DIR / "rtsd_mapping.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            used[row["rtsd_class"]] = row["az_class_used"]

    def lookup(rtsd_class: str) -> int:
        code = used.get(rtsd_class) or map_rtsd_class(rtsd_class)
        return code_to_id.get(code, code_to_id[code.split(".")[0] + ".x"])

    return lookup


def yolo_lines(entry: dict, lookup) -> list[str]:
    w, h = entry["W"], entry["H"]
    lines = []
    for rtsd_class, x, y, bw, bh in entry["boxes"]:
        x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            lines.append(f"{lookup(rtsd_class)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--positives", type=int, default=800, help="labelled test frames")
    parser.add_argument("--negatives", type=int, default=400, help="sign-free test frames")
    parser.add_argument("--sequences", type=int, default=3, help="consecutive test drives (2-minute blocks)")
    parser.add_argument("--calib", type=int, default=200, help="validation frames for INT8 calibration")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    archive = rtsd.open_rtsd("remote")
    annotations = rtsd.load_annotations(archive)
    frames = rtsd.list_frames(archive)
    info = splits.index_frames(set(frames) | set(annotations))
    negatives = set(splits.sign_free_frames(frames, annotations, info))
    lookup = class_lookup(args.models)
    rng = random.Random(args.seed)

    test_pos = sorted(n for n in annotations if info[n][2] == "test")
    test_neg = sorted(n for n in negatives if info[n][2] == "test")
    val_frames = (sorted(n for n in annotations if info[n][2] == "val")
                  + sorted(n for n in negatives if info[n][2] == "val"))
    rng.shuffle(test_pos)
    rng.shuffle(test_neg)
    rng.shuffle(val_frames)

    # Consecutive drives: the test blocks with the most labelled frames.
    blocks = Counter((info[n][0], int(info[n][1] // splits.BLOCK_SECONDS)) for n in test_pos)
    block_frames = defaultdict(list)
    chosen = {b for b, _ in blocks.most_common(args.sequences)}
    for n in frames:
        date, t, split = info[n]
        if date and (date, int(t // splits.BLOCK_SECONDS)) in chosen:
            block_frames[(date, int(t // splits.BLOCK_SECONDS))].append(n)

    jobs = []  # (part, name, relative image path, labelled, sequence id, time)
    jobs += [("still", n, f"still/images/{n}", True, "", "") for n in test_pos[:args.positives]]
    jobs += [("still", n, f"still/images/{n}", False, "", "") for n in test_neg[:args.negatives]]
    jobs += [("calib", n, f"calib/{n}", n in annotations, "", "") for n in val_frames[:args.calib]]
    for seq_id, (_, names) in enumerate(sorted(block_frames.items())):
        for n in sorted(names, key=lambda n: info[n][1]):
            jobs.append(("sequences", n, f"sequences/{seq_id}/images/{n}", n in annotations, seq_id, info[n][1]))

    def fetch(job):
        part, name, rel, labelled, seq_id, t = job
        dest = args.out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(archive.read(rtsd.FRAME_PREFIX + name))
        if part != "calib":
            label_dir = dest.parent.parent / "labels"
            label_dir.mkdir(parents=True, exist_ok=True)
            lines = yolo_lines(annotations[name], lookup) if name in annotations else []
            (label_dir / f"{Path(name).stem}.txt").write_text("\n".join(lines))
        return part, rel, labelled, seq_id, t

    with ThreadPoolExecutor(16) as pool:
        rows = list(pool.map(fetch, jobs))
    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["part", "image", "labelled", "sequence", "time_s"])
        writer.writerows(rows)
    print(dict(Counter((r[0], r[2]) for r in rows)), "->", args.out)


if __name__ == "__main__":
    main()
