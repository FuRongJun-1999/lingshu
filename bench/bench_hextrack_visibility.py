"""Paired synthetic CPU check for HexTrack. Run with --seed 6301 for development.

Single targets use raw BGR frames. The two-target case reuses one temporary
MJPEG clip for both session runs. Only the first boxes and pixels are given to
the trackers. Results are counts per target-frame, excluding initialization.
A return is scored over ten visible frames, with five consecutive hits for a
stable return. These synthetic counts are separate from the 129-video suite.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lingshu.world_video import session
from lingshu.world_video.geometry import iou
from lingshu.world_video.hextrack import LiteTracker

CASES = ("clear", "partial", "dim", "absent", "substitute", "pair")
MODES = ("hex63-lite", "hex64-lite")
SIZE = (320, 224)


def scene(seed, case):
    rng = np.random.default_rng(seed)
    background = cv2.resize(rng.integers(15, 115, (28, 40, 3), dtype=np.uint8), SIZE)
    patch = rng.integers(50, 256, (8, 8, 3), dtype=np.uint8)
    other = patch.copy()
    other[1:-1, 1:-1] = rng.integers(50, 256, (6, 6, 3), dtype=np.uint8)
    a, b = [cv2.resize(p, (48, 48), interpolation=cv2.INTER_NEAREST) for p in (patch, other)]
    x0, y = map(int, rng.integers((48, 32), (88, 144)))
    # B moves through A's path while A is absent. Both are disjoint whenever visible.
    end = 8 + {"absent": 30, "pair": 16}.get(case, 12)
    for n in range(end + 10):
        frame = background.copy()
        x = x0 + 3 * n
        active = 8 <= n < end
        hidden = active and case in ("absent", "substitute", "pair")
        truth = [None if hidden else [x, y, 48, 48]]
        if not hidden:
            frame[y:y + 48, x:x + 48] = a
        if case == "pair":
            u = x0 + 96 - 3 * n
            frame[y:y + 48, u:u + 48] = b
            truth.append([u, y, 48, 48])
        elif active and case == "substitute":
            frame[y:y + 48, x:x + 48] = b
        elif active and case == "partial":
            frame[y:y + 48, x:x + 14] = background[y:y + 48, x:x + 14]
        elif active and case == "dim":
            frame = cv2.convertScaleAbs(frame, alpha=0.65)
        yield frame, truth


def single(frames, roi, mode):
    tracker = LiteTracker(roi, mode)
    for frame in frames:
        observations = tracker.observe(frame)
        yield [observations[0]["box"] if observations else None]


def write_pair(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, SIZE)
    try:
        if not writer.isOpened():
            raise RuntimeError("OpenCV MJPEG writer unavailable")
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def pair(path, rois, mode, count):
    db = path.with_suffix(f".{mode}.sqlite")
    session.analyze(path, db, mode, rois)
    records = session.get_frames(db, 0, count)
    for n in range(count):
        boxes = {o["id"]: o["box"] for o in records[n]["objects"]}
        yield [boxes.get("T00001"), boxes.get("T00002")]


def score(truth, predictions):
    counts = Counter(visible=0, hits=0, missing=0, false_boxes=0, wrong_id=0,
                     returns=0, recovered=0, stable=0)
    # Only the first target ever disappears. The other remains a labeled distractor.
    after = []
    for n, (expected, actual) in enumerate(zip(truth, predictions, strict=True)):
        if not n:
            continue
        for i, (target, box) in enumerate(zip(expected, actual, strict=True)):
            if target is None:
                counts["missing"] += 1
                counts["false_boxes"] += box is not None
            else:
                hit = box is not None and iou(target, box) >= 0.5
                counts["visible"] += 1
                counts["hits"] += hit
                if i == 0 and (truth[n - 1][0] is None or after):
                    after.append(hit)
            # Wrong-ID counts overlap false_boxes if the true owner is missing.
            if len(expected) == 2 and box is not None:
                other = expected[1 - i]
                counts["wrong_id"] += other is not None and iou(other, box) >= 0.5
    if after:
        counts["returns"] = 1
        counts["recovered"] = int(any(after))
        counts["stable"] = int(any(all(after[k:k + 5]) for k in range(len(after) - 4)))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=6301)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    totals = {mode: Counter() for mode in args.modes}
    for case in args.cases:
        frames, truth = zip(*scene(args.seed, case))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pair.avi"
            if case == "pair":
                write_pair(path, frames)
            for mode in totals:
                if case == "pair":
                    predictions = pair(path, truth[0], mode, len(frames))
                else:
                    predictions = single(frames, truth[0][0], mode)
                counts = score(truth, predictions)
                totals[mode].update(counts)
                print(json.dumps(dict(seed=args.seed, case=case, mode=mode, **counts)), flush=True)
    for mode, counts in totals.items():
        print(json.dumps(dict(seed=args.seed, case="total", mode=mode, **counts)))


if __name__ == "__main__":
    main()
