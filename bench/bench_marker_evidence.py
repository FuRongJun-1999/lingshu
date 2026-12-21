"""Check the calibrated marker sensor without simulator poses or tracker history."""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingshu.world_video.approach import COLORS, HEIGHT, WIDTH, _marker_detections


BG = np.array([28, 38, 45])
RING = np.ones((10, 10), bool)
RING[2:8, 2:8] = False


def scene(left, top, x, y, pattern=RING):
    frame = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    frame[:] = BG
    frame[y:y + 4, x:x + 4] = COLORS["body"]
    frame[top:top + 10, left:left + 10][pattern] = COLORS["target"]
    return frame


def jpeg(frame, quality, subsampling=2):
    data = BytesIO()
    Image.fromarray(frame).save(data, "JPEG", quality=quality, subsampling=subsampling)
    data.seek(0)
    with Image.open(data) as image:
        return np.asarray(image)


def mistakes(detect, quality=None):
    # Exchange each of the 64 rim pixels with each of the 36 inner pixels.
    wrong = 0
    for i, rim in enumerate(np.argwhere(RING)):
        for j, hole in enumerate(np.argwhere(~RING)):
            swap = RING.copy()
            swap[tuple(rim)] = False
            swap[tuple(hole)] = True
            frame = scene(49 + i % 16, 61 + j % 16, 100, 100, swap)
            if quality is not None:
                frame = jpeg(frame, quality)
            wrong += any(o["label"] == "target" for o in detect(frame, {}))
    return {"cases": 64 * 36, "false_targets": wrong}


def overlap(detect, quality=None, left=80, top=60):
    counts = Counter()
    for v in range(-6, 13):
        for u in range(-6, 13):
            x, y = left + u, top + v
            frame = scene(left, top, x, y)
            visible = np.all(frame[y:y + 4, x:x + 4] == COLORS["body"], axis=2).sum()
            counts["cases"] += 1
            evidence = {}
            observed = detect(jpeg(frame, quality) if quality is not None else frame, evidence)
            targets = [o["box"] for o in observed if o["label"] == "target"]
            counts["missed_targets"] += [left, top, 10, 10] not in targets
            counts["spurious_targets"] += sum(t != [left, top, 10, 10] for t in targets)
            found = [o["box"] for o in observed if o["label"] == "body"]
            if visible == 16:
                counts["whole"] += 1
                counts["missed_whole"] += found != [[x, y, 4, 4]]
            else:
                counts["incomplete"] += 1
                counts["false_body"] += bool(found)
                boxes = evidence.get("possible_body_boxes", [])
                counts["unique"] += len(boxes) == 1
                counts["wrong_unique"] += len(boxes) == 1 and boxes[0] != [x, y, 4, 4]
    return counts


def distortions(frame, rng):
    yield "clean", frame
    yield "plus_one", frame + 1
    gain = rng.uniform(0.7, 1.3)
    offset = rng.integers(-16, 17, (1, 1, 3))
    noise = rng.integers(-8, 9, frame.shape)
    yield "shift_gain_noise", np.clip(np.rint((frame - BG) * gain + BG + offset + noise), 0, 255).astype(np.uint8)
    for quality, subsampling in ((95, 0), (85, 2)):
        yield f"jpeg_{quality}", jpeg(frame, quality, subsampling)


def images(detect, count, seed):
    rng = np.random.default_rng(seed)
    stats = {}
    for _ in range(count):
        x, y, left, top = map(int, rng.integers([4, 4, 100, 4], [84, 136, 178, 130]))
        expected = {("body", x, y, 4, 4), ("target", left, top, 10, 10)}
        for name, img in distortions(scene(left, top, x, y), rng):
            predictions = {(o["label"], *o["box"]) for o in detect(img, {})}
            row = stats.setdefault(name, Counter())
            row["frames"] += 1
            row["both_correct"] += predictions == expected
            row["missed"] += len(expected - predictions)
            row["spurious"] += len(predictions - expected)
    return stats


def missing(detect, quality):
    counts = Counter()
    for u in range(16):
        for v in range(16):
            for hole in range(16):
                x, y = 120 + u, 64 + v
                frame = scene(47, 34, x, y)
                frame[y + hole // 4, x + hole % 4] = BG
                found = detect(jpeg(frame, quality), {})
                counts["cases"] += 1
                counts["false_body"] += any(o["label"] == "body" for o in found)
                counts["missed_target"] += not any(o["label"] == "target" for o in found)
    return counts


def actions(quality):
    """Only replace the camera pixels. Do not supply the controller with poses."""
    from itertools import product
    from unittest.mock import patch

    from lingshu.world_video.approach import MarkerCamera, VisualApproach

    render = MarkerCamera.render

    def compressed(camera, markers):
        return jpeg(render(camera, markers), quality)

    def trial(side, motion, hidden, mode):
        demo = VisualApproach(side, target_motion=motion, photometry=mode)
        steps = []
        for tick in range(1, 25):
            row = demo.step(occlude=tick == hidden)
            steps.append(tuple(row[k] for k in (
                "body_position", "target_position", "action", "at_goal", "distance_after", "feedback"
            )))
            if row["at_goal"]:
                break
        return steps

    counts = Counter()
    for side, motion, hidden in product(("left", "right"), ("stationary", "patrol"), (0, 2, 5, 7, 9)):
        reference = trial(side, motion, hidden, "exact")
        counts["trials"] += 1
        counts["clean_arrivals"] += bool(reference[-1][3])
        with patch.object(MarkerCamera, "render", compressed):
            try:
                actual = trial(side, motion, hidden, "bounded")
            except ValueError as exc:
                if "both target markers must be visible" not in str(exc):
                    raise
                counts["no_initial_selection"] += 1
                continue
        counts["arrivals"] += bool(actual[-1][3])
        counts["same_trace"] += actual == reference
    return counts


def run(mode, count, seed, stress=None):
    def detect(frame, evidence):
        if mode == "baseline":
            return _marker_detections(frame)
        from lingshu.world_video.marker_sensor import read_markers

        detections, report = read_markers(frame, photometry=mode)
        evidence.update(report)
        return detections

    result = {"mode": mode, "mistakes": mistakes(detect), "overlap": overlap(detect),
              "images": images(detect, count, seed)}
    if stress is not None:
        stats = Counter()
        for x, y in ((53, 77), (56, 68), (61, 69)):
            stats.update(overlap(detect, stress, x, y))
        result["stress"] = {"quality": stress, "overlap": stats, "mistakes": mistakes(detect, stress),
                            "missing": missing(detect, stress)}
        if mode == "bounded":
            result["stress"]["actions"] = actions(stress)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("exact", "bounded", "baseline"), default="exact")
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--seed", type=int, default=417)
    ap.add_argument("--stress", type=int, help="run additional occlusions and malformed markers at this JPEG quality")
    args = ap.parse_args()
    if args.count < 1 or (args.stress is not None and not 1 <= args.stress <= 100):
        ap.error("use a positive count and a JPEG quality between 1 and 100")
    print(json.dumps(run(args.mode, args.count, args.seed, args.stress), indent=2, allow_nan=False))
