"""Synthetic long-gap stress cases, separate from VOT. Emit JSON lines.

python bench/bench_hextrack_long_gap.py --seeds 4101 4102 4103

The first ROI and uncompressed BGR frames are the only tracker inputs.
Use the VOT scorer for labeled frames. Twin returns have no observable
identity, so report issuance separately, without awarding a hit or a miss.
Cases with the same seed deliberately share prefixes. Totals count replayed
frames, including those prefixes, and do not measure independent samples.
CPU times cover observe() after initialization, excluding generation/scoring.
"""

import argparse
import json
import runpy
import sys
from collections import Counter
from pathlib import Path
from time import process_time_ns

import cv2
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lingshu.world_video.geometry import iou
from lingshu.world_video.hextrack import LiteTracker

# Tests also load the scene generator after lingshu has restricted cwd imports.
Score = runpy.run_path(str(Path(__file__).with_name("bench_hextrack_vot.py")))["Score"]
MODES = ("hex64-lite", "hex65-lite")
CASES = ("clear", "jump", "rescale", "substitute", "never", "twins")
SIZE = (432, 272)


def scene(seed, case):
    rng = np.random.default_rng(seed)
    background = cv2.resize(rng.integers(15, 150, (34, 54, 3), np.uint8), SIZE)
    texture = rng.integers(45, 256, (10, 9, 3), np.uint8)
    w, h = map(int, rng.integers(36, 57, 2))
    patch = cv2.resize(texture, (w, h), interpolation=cv2.INTER_NEAREST)
    # Same colors and border; change spatial layout in the interior.
    texture[1:-1, 1:-1] = texture[1:-1, -2:0:-1].copy()
    decoy = cv2.resize(texture, (w, h), interpolation=cv2.INTER_NEAREST)
    x, y = map(int, rng.integers((30, 55), (76, 145)))
    end = 16 + int(rng.choice([30, 48, 72]))
    u, v = map(int, rng.integers((305, 25), (355, 91)))
    # Re-enter from the opposite side with a different velocity.
    speed = int(rng.integers(1, 4))
    returned = patch
    if case == "rescale":
        scale = float(rng.choice([0.82, 1.24]))
        returned = cv2.convertScaleAbs(cv2.resize(patch, None, fx=scale, fy=scale), alpha=0.72)
    rh, rw = returned.shape[:2]
    for n in range(end + 32):
        frame = np.roll(background, n // 4, axis=1)
        target = other = None
        ambiguous = False
        if n < 16 or case == "clear":
            left = x + 2 * n
            target = [left, y, w, h]
            frame[y:y + h, left:left + w] = patch
        else:
            if case in ("substitute", "never"):
                left = x + 32 + (n - 16) // 3
                other = [left, y, w, h]
                frame[y:y + h, left:left + w] = decoy
            if n >= end and case != "never":
                left = u - speed * (n - end)
                frame[v:v + rh, left:left + rw] = returned
                if case == "twins":
                    ambiguous = True
                    frame[v + 120:v + 120 + rh, left:left + rw] = returned
                else:
                    target = [left, v, rw, rh]
        yield frame, target, other, ambiguous


def run(clip, mode):
    tracker = LiteTracker(clip[0][1], mode)
    tracker.observe(clip[0][0])
    score = Score()
    counts = Counter(frames=0, cpu_ns=0, wrong_id=0, ambiguous=0, issued_twins=0)
    for frame, target, other, ambiguous in clip[1:]:
        start = process_time_ns()
        obs = tracker.observe(frame)
        counts["cpu_ns"] += process_time_ns() - start
        counts["frames"] += 1
        if ambiguous:
            counts["ambiguous"] += 1
            counts["issued_twins"] += bool(obs)
            continue
        score.update(target, obs[0] if obs else None)
        # A decoy hit can also be a missing-frame false box or a visible gross error.
        if obs and other is not None:
            counts["wrong_id"] += iou(other, obs[0]["box"]) >= 0.5
    counts.update(score.counts)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[4101, 4102, 4103])
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    totals = {mode: Counter() for mode in args.modes}
    for seed in args.seeds:
        for index, case in enumerate(args.cases):
            clip = list(scene(seed, case))
            for mode in (reversed(totals) if index % 2 else totals):
                counts = run(clip, mode)
                totals[mode].update(counts)
                print(json.dumps(dict(seed=seed, case=case, mode=mode, **counts)), flush=True)
    for mode, counts in totals.items():
        print(json.dumps(dict(case="total", mode=mode, **counts)))


if __name__ == "__main__":
    main()
