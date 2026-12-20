"""Offline perspective registration check on pinned Poly Haven HDRIs (CC0).

python -m bench.bench_cross_view DIR --split dev
DIR contains <asset>.hdr with the SHA-256 recorded in cross_view_scenes.csv.
No download. OpenCV is needed only for the benchmark and the LK comparator.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from lingshu.world.recon import cross_view, features
from lingshu.world_video.perception import CameraMotionEstimator


def scenes(root, split):
    with Path(__file__).with_name("cross_view_scenes.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != split:
                continue
            path = root / (row["asset"] + ".hdr")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"unexpected HDRI digest: {path}")
            hdr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if hdr is None or hdr.shape != (512, 1024, 3) or not np.isfinite(hdr).all():
                raise ValueError(f"invalid HDRI: {path}")
            linear = np.maximum(hdr[..., ::-1], 0.)
            exposure = max(float(np.median(linear)), 1e-6)
            rgb = (linear / (linear + exposure)) ** (1 / 2.2)
            yield row, np.rint(rgb * 255).astype(np.uint8)


W, H = 320, 240
K = np.array([[230., 0., (W - 1) / 2], [0., 230., (H - 1) / 2], [0., 0., 1.]])
GRID = np.indices((H, W))[::-1].transpose(1, 2, 0)
RAYS = np.dstack((GRID, np.ones((H, W)))) @ np.linalg.inv(K).T


def rotation(yaw, pitch, roll):
    def axis(i, angle):
        return cv2.Rodrigues(np.eye(3)[i] * np.deg2rad(angle))[0]
    return axis(1, yaw) @ axis(0, pitch) @ axis(2, roll)


def view(rgb, rot):
    # OpenCV camera axes (right, down, forward). Pull from a complete sphere.
    x, y, z = (RAYS @ rot).transpose(2, 0, 1)
    u = .5 + np.arctan2(x, z) / (2 * np.pi)
    v = .5 + np.arctan2(y, np.hypot(x, z)) / np.pi
    uv = np.stack([u * rgb.shape[1] - .5, np.clip(v * len(rgb) - .5, 0, len(rgb)-1)], -1)
    return cv2.remap(rgb, uv.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def project(xy, matrix):
    uv = np.column_stack((xy, np.ones(len(xy)))) @ np.asarray(matrix).T
    return uv[:, :2] / uv[:, 2:]


def evaluate(ref, cur, rot):
    start = perf_counter()
    raw = features.match_images(ref, cur, descriptor="hog", max_features=500)
    t1 = perf_counter()
    result = cross_view.match_views(ref, cur)
    t2 = perf_counter()
    lk = CameraMotionEstimator()
    lk.update(ref[..., ::-1].copy())
    motion = lk.update(cur[..., ::-1].copy())
    t3 = perf_counter()

    truth = K @ rot @ np.linalg.inv(K)
    pixels = GRID.reshape(-1, 2)
    target = project(pixels, truth)
    visible = ((target >= 0) & (target <= [W-1, H-1])).all(axis=1)

    def score(p, q):
        expected = project(p, truth)
        ok = ((expected >= 0) & (expected <= [W-1, H-1])).all(axis=1)
        return int((ok & (np.linalg.norm(q - expected, axis=1) <= 2.)).sum())

    def median_error(matrix):
        delta = project(pixels[visible], matrix) - target[visible]
        return float(np.median(np.linalg.norm(delta, axis=1)))

    pairs = np.asarray(result["pairs"]).reshape(-1, 4)
    matrix = result["transform"]
    sim = np.vstack((np.reshape(motion["matrix"], (2, 3)), [0, 0, 1]))
    return dict(raw=len(raw["pts1"]), raw_ok=score(raw["pts1"], raw["pts2"]),
                pairs=len(pairs), pairs_ok=score(pairs[:, :2], pairs[:, 2:]),
                deferred=result["reason"], median_px=median_error(matrix) if matrix else None,
                lk_median_px=median_error(sim) if motion["valid"] else None,
                ms=dict(raw=(t1-start)*1000, proposed=(t2-t1)*1000, lk=(t3-t2)*1000))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--mismatched", action="store_true",
                        help="pair different scenes in each group as a negative control")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.mismatched:
        groups = {}
        for row, rgb in scenes(args.root, args.split):
            groups.setdefault(row["group"], []).append((row["asset"], rgb))
        for group in groups.values():
            for (name, rgb), (other, second) in zip(group, group[1:] + group[:1]):
                for heading in (0, 120, 240):
                    rot = rotation(heading, 0, 0)
                    out = cross_view.match_views(view(rgb, rot), view(second, rot))
                    print(json.dumps(dict(asset=name, other=other, heading=heading,
                                          status=out["status"], reason=out["reason"])))
        return
    for row, rgb in scenes(args.root, args.split):
        for heading in (0, 120, 240):
            origin = rotation(heading, 0, 0)
            ref = view(rgb, origin)
            for angles in [(3, -2, 2), (12, -8, 18)]:
                delta = rotation(*angles)
                cur = view(rgb, delta @ origin)
                report = evaluate(ref, cur, delta)
                print(json.dumps(dict(asset=row["asset"], heading=heading, angles=angles,
                                      **report), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
