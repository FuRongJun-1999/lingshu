"""Controlled tests of camera motion from images with a known background transform.

Default synthetic textures need no external data. An optional directory provides
one */im0.png per scene. Only the previous foreground box is sent to the estimator.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingshu.world_video.perception import CameraMotionEstimator

W, H = 320, 224
MODES = ("clean", "masked", "edge", "surround", "full", "local", "cut")
POINTS = np.array([(x, y, 1.0) for x in (W * 0.2, W * 0.5, W * 0.8) for y in (H * 0.2, H * 0.5, H * 0.8)])


def inputs(root, count):
    if root:
        paths = sorted(root.glob("*/im0.png"))
        if len(paths) < 2:
            raise ValueError("need at least two different scenes")

        def read(path):
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(path)
            return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

        for i, path in enumerate(paths):
            yield path.parent.name, read(path), read(paths[(i + 1) % len(paths)])
    else:

        def texture(rng):
            return cv2.GaussianBlur(rng.integers(0, 256, (H, W), dtype=np.uint8), (5, 5), 0.75)

        for i in range(count):
            rng = np.random.default_rng(i)
            yield str(i), texture(rng), texture(rng)


def frames(scene, foreground, mode, index):
    # Every case starts from a new image pair, a new estimator and a known background warp.
    sign = 1 if index % 2 == 0 else -1
    angle, zoom = ((0, 1.0), (-2.5, 1.02), (3.0, 0.98), (0, 1.0))[index % 4]
    motion = cv2.getRotationMatrix2D((W / 2, H / 2), angle, zoom)
    motion[:, 2] += [6 * sign, (index % 3 - 1) * 3]
    p = scene.copy()
    q = cv2.warpAffine(p, motion, (W, H), borderMode=cv2.BORDER_REFLECT_101)
    if mode == "cut":
        return p, foreground.copy(), [], None
    if mode == "clean":
        return p, q, [], motion
    if mode == "full":
        return foreground.copy(), np.roll(foreground, -8 * sign, axis=1), [(0, 0, W, H)], None
    x, y, w, h = {
        "masked": (63, 48, 178, 138),
        "edge": (0 if sign == 1 else 64, 0, 256, 224),
        "surround": (12, 12, 296, 200),
        "local": (W // 2 - 44, H // 2 - 40, 88, 80),
    }[mode]
    if mode == "local":
        p.fill(128)
        q.fill(128)
    dx = -8 * sign
    a, b = max(0, x + dx), min(W, x + w + dx)
    p[y : y + h, x : x + w] = foreground[y : y + h, x : x + w]
    q[y : y + h, a:b] = foreground[y : y + h, a - dx : b - dx]
    boxes = [] if mode == "local" else [(x, y, w, h)]
    return p, q, boxes, None if mode == "local" else motion


def run(root, count):
    raw = defaultdict(list)
    for index, (key, a, b) in enumerate(inputs(root, count)):
        for mode in MODES:
            p, q, boxes, expected = frames(a, b, mode, index)
            estimator = CameraMotionEstimator()
            estimator.update(p)
            motion = estimator.update(q, exclude_boxes=boxes)
            valid = motion["valid"]
            error = None
            if expected is not None and valid:
                model = np.asarray(motion["matrix"]).reshape(2, 3)
                error = float(np.linalg.norm(POINTS @ (model - expected).T, axis=1).mean())
            raw[mode].append(
                {
                    "scene": key,
                    "valid": valid,
                    "error": error,
                    "inliers": motion["inliers"],
                    "confidence": motion["confidence"],
                    "reason": motion.get("evidence", {}).get("reason", "unspecified"),
                }
            )
    output = {}
    for mode, rows in raw.items():
        errors = [v["error"] for v in rows if v["error"] is not None]
        valid = sum(r["valid"] for r in rows)
        output[mode] = {
            "pairs": len(rows),
            "valid": valid,
            "accurate": sum(e <= 2 for e in errors),
            "wrong": valid - sum(e <= 2 for e in errors),
            "abstained": len(rows) - valid,
            "reasons": Counter(v["reason"] for v in rows),
        }
    return {"summary": output, "rows": raw}


def sequence(background, plate, kind, sign):
    """A detected rectangle entering, already present, moving or attached to the scene."""
    for i in range(27):
        y, h = (12, 191) if kind == "static" else (0, H)
        dx = 2 * sign
        x = {
            "enter": -236 + 10 * i,
            "start": 6 + round(26 * np.sin(i * 0.33)),
            "early": -62 + 4 * i,
            "centre": 36 + 3 * i,
            "static": 15 + dx * i,
        }[kind]
        width = 185 if kind == "centre" else 268
        left, right = max(0, x), min(W, x + width)
        frame = np.roll(background, dx * i, axis=1)
        frame[y : y + h, left:right] = plate[y : y + h, left - x : right - x]
        yield frame, [left, y, right - left, h], dx


def sequences(root, count, policy):
    from lingshu.world_video import session
    from lingshu.world_video.engine import VideoWorld

    rows = defaultdict(list)
    for index, (_, a, b) in enumerate(inputs(root, count)):
        for kind in ("enter", "start", "early", "centre", "static"):
            camera, world = CameraMotionEstimator(), VideoWorld(W, H)
            for i, (frame, box, dx) in enumerate(sequence(a, b, kind, (-1) ** index)):
                if policy == "session":
                    motion = session._camera_motion(camera, frame, world.tracks, i, "objects")
                else:
                    boxes = [t["box"] for t in world.tracks.values()] if policy == "all" else []
                    motion = camera.update(frame, exclude_boxes=boxes)
                world.step(i, i / 30.0, [{"label": "card", "box": box, "score": 1.0}], camera_motion=motion)
                if i:
                    error = float(np.hypot(motion["dx"] - dx, motion["dy"]))
                    rows[kind].append((error, motion["valid"]))
    rows["total"] = [sample for samples in rows.values() for sample in samples]
    return {
        kind: {
            "pairs": len(samples),
            "mean_center_px": round(sum(e for e, _ in samples) / len(samples), 5),
            "over_1_5px": sum(e > 1.5 for e, _ in samples),
            "abstained": sum(not valid for _, valid in samples),
        }
        for kind, samples in rows.items()
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--sequence-policy", choices=("session", "all", "none"))
    args = ap.parse_args()
    if args.count <= 0:
        ap.error("count must be positive")
    cv2.setNumThreads(1)
    if args.sequence_policy:
        result = sequences(args.images, args.count, args.sequence_policy)
    else:
        result = run(args.images, args.count)
    print(json.dumps(result, indent=2, allow_nan=False))
