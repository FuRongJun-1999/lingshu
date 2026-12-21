"""Audit registered depth on local BOP scene-wise ZIPs. No inference from masks or poses."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lingshu.world_video.engine import VideoWorld
from lingshu.world_video.geometry import clip_box, iou
from lingshu.world_video.registered_depth import _axis


def image(archive, name):
    pixels = cv2.imdecode(
        np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_UNCHANGED
    )
    if pixels is None or pixels.ndim != 2:
        raise ValueError(f"invalid depth or mask: {name}")
    return pixels


def frames(archive):
    for name in sorted(archive.namelist()):
        if not name.endswith("/scene_camera.json"):
            continue
        prefix = name.removesuffix("scene_camera.json")
        camera = json.loads(archive.read(name))
        truth = json.loads(archive.read(prefix + "scene_gt.json"))
        info = json.loads(archive.read(prefix + "scene_gt_info.json"))
        for t in sorted(camera, key=int):
            stem = f"{int(t):06d}"
            raw = image(archive, f"{prefix}depth/{stem}.png")
            if raw.dtype != np.uint16:
                raise ValueError("expected uint16 depth")
            depth = raw.astype(np.float64) * camera[t]["depth_scale"] / 1000.0
            targets = []
            for j, target in enumerate(info[t]):
                if target["visib_fract"] < 0.1 or min(target["bbox_visib"][2:]) < 8:
                    continue
                key = f"{stem}_{j:06d}.png"
                targets.append(
                    {
                        "visible": target["bbox_visib"],
                        "full": target["bbox_obj"],
                        "mask": image(archive, f"{prefix}mask/{key}") > 0,
                        "seen": image(archive, f"{prefix}mask_visib/{key}") > 0,
                        "origin_z": truth[t][j]["cam_t_m2c"][2],
                    }
                )
            yield prefix, depth, targets, f"{prefix}rgb/{stem}.png"


def _reading(target, index, variant, width, height):
    box = target["full" if variant == "full" else "visible"]
    if variant == "padded":
        x, y, w, h = box
        box = [x - 0.1 * w, y - 0.1 * h, 1.2 * w, 1.2 * h]
    return {
        "label": "object",
        "box": clip_box(box, width, height),
        "template_id": f"B{index:03d}",
    }


def _surface(stats, depth, box, target, measurement):
    x, y, w, h = box
    xs, _ = _axis(x, w)
    ys, _ = _axis(y, h)
    # Score on OTHER valid pixels on the visible mask. Use the same grid for
    # the simple median control, including pixels shared with nearby boxes.
    held = target["seen"] & (depth > 0)
    held[np.ix_(ys, xs)] = False
    if held.sum() < 32:
        stats["unscored"] += 1
        return
    ref = float(np.median(depth[held]))
    samples = depth[np.ix_(ys, xs)]
    valid = samples[samples > 0]
    stats["scorable"] += 1
    if "z_m" in measurement:
        stats["measured"] += 1
        err = abs(measurement["z_m"] - ref) * 1000
        baseline = abs(float(np.median(valid)) - ref) * 1000
        stats["error_mm"] += err
        stats["box_error_mm"] += baseline
        stats["over_50mm"] += int(err > 50 + 1e-8)
        stats["box_over_50mm"] += int(baseline > 50 + 1e-8)
        center = depth[y + h // 2, x + w // 2]
        if center > 0:
            stats["has_center"] += 1
            stats["center_error_mm"] += abs(float(center) - ref) * 1000
            stats["matched_error_mm"] += err


def _ordering(stats, kind, ref, near, front):
    stats[kind] += 1
    for label, pred in (("image", front), ("depth", near)):
        if pred is not None:
            stats[kind + "_" + label + "_issued"] += 1
            stats[kind + "_" + label + "_correct"] += int(pred == ref)
    if near is not None and front is not None:
        stats[kind + "_both"] += 1
        stats[kind + "_both_depth"] += int(near == ref)
        stats[kind + "_both_image"] += int(front == ref)


def _match(readings, targets):
    """Class-agnostic one-to-one box alignment for scoring only."""
    choices = sorted(
        (-iou(o["box"], t["visible"]), i, j)
        for i, o in enumerate(readings)
        for j, t in enumerate(targets)
    )
    matched = [None] * len(readings)
    used = set()
    for cost, i, j in choices:
        if cost > -0.5:
            break
        if j not in used and matched[i] is None:
            matched[i] = targets[j]
            used.add(j)
    return matched


def score(depth, targets, variant, detections=None):
    h, w = depth.shape
    if variant != "detected":
        detections = [_reading(t, i, variant, w, h) for i, t in enumerate(targets)]
    # Each still image is independent. Neither motion nor appearance history is available.
    record = VideoWorld(w, h).step(0, 0.0, detections, depth_m=depth)
    report = record["registered_depth"]
    stats = Counter(frames=1, boxes=len(detections), targets=len(targets))
    if variant == "detected":
        targets = _match(record["objects"], targets)
    mapping = {}
    for obs, target in zip(record["objects"], targets, strict=True):
        result = report["surfaces"][obs["id"]]
        stats[result["reason"]] += 1
        if target is None:
            stats["unmatched_boxes"] += 1
            continue
        mapping[obs["id"]] = target
        _surface(stats, depth, obs["box"], target, result)

    fronts = {tuple(it["pair"]): it.get("front_id") for it in record["interactions"]}
    for pair in report["pairs"]:
        a, b = pair["pair"]
        if a not in mapping or b not in mapping:
            continue
        near = pair.get("nearer_id")
        first, second = mapping[a], mapping[b]
        front = fronts[a, b]
        if abs(first["origin_z"] - second["origin_z"]) > 50:
            ref = a if first["origin_z"] < second["origin_z"] else b
            _ordering(stats, "origin", ref, near, front)
        overlap = first["mask"] & second["mask"]
        n = int(np.count_nonzero(overlap & first["seen"] & ~second["seen"]))
        m = int(np.count_nonzero(overlap & second["seen"] & ~first["seen"]))
        if max(n, m) >= 32 and max(n, m) >= 4 * min(n, m):
            _ordering(stats, "visible", a if n > m else b, near, front)
    return stats


def evaluate(path, variants):
    per_scene = defaultdict(Counter)
    if "detected" in variants:
        from lingshu.world_video.perception import ObjectDetector

        detector = ObjectDetector()
    with ZipFile(path) as archive:
        for scene, depth, targets, rgb in frames(archive):
            for variant in variants:
                detections = None
                if variant == "detected":
                    frame = cv2.imdecode(
                        np.frombuffer(archive.read(rgb), np.uint8), cv2.IMREAD_COLOR
                    )
                    if frame is None or frame.shape[:2] != depth.shape:
                        raise ValueError(f"RGB and depth dimensions differ: {rgb}")
                    detections = detector(frame)
                per_scene[scene, variant].update(
                    score(depth, targets, variant, detections)
                )
    if not per_scene:
        raise ValueError("expected BOP scene-wise camera, depth, masks and annotations")
    return [
        {"scene": scene, "boxes_from": variant, **c}
        for (scene, variant), c in sorted(per_scene.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--boxes",
        choices=("visible", "full", "padded", "detected", "all"),
        default="visible",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    variants = ("visible", "full", "padded") if args.boxes == "all" else (args.boxes,)
    print(json.dumps(evaluate(args.archive, variants), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
