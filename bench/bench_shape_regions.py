"""Offline paired replay for video geometry. Only the scorer receives labels or boxes."""

import argparse
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lingshu.nn.hex_hier import make_scene
from lingshu.nn.hex_search import make_multi_object_scene
from lingshu.world_video.geometry import center, iou
from lingshu.world_video.perception import shape_observations


def score(detected, truth):
    # Each target has a separate footprint. A detection can supply at most one hit.
    left = set(range(len(detected)))
    result = Counter(frames=1, targets=len(truth), detected=len(left))
    for label, box in truth:
        shape = label.split("|")[0]
        result[shape] += 1
        matches = [
            (iou(box, detected[j]["box"]), j)
            for j in left
            if detected[j]["label"] == label
        ]
        overlap, j = max(matches, default=(0.0, -1))
        if overlap >= 0.5:
            left.remove(j)
            result["hits"] += 1
            result[shape + "_hits"] += 1
            result["iou_sum"] += overlap
    result["unmatched"] = len(left)
    result["exact"] = int(not left and result["hits"] == len(truth))
    return result


def stamp(frame, n, rng, *, foreground=None):
    """Draw local antialiased masks with Pillow at 4x, in unrestricted orientations."""
    height, width = frame.shape[:2]
    truth, occupied = [], []
    hue = int(rng.integers(3)) if rng.random() < 0.25 else None
    for _ in range(n):
        for attempt in range(160):
            r = int(rng.integers(max(9, height // 20), max(13, height // 7)))
            x = int(rng.integers(r + 4, width - r - 3))
            y = int(rng.integers(r + 4, height - r - 3))
            if all(
                math.hypot(x - cx, y - cy) > r + radius + 8
                for cx, cy, radius in occupied
            ):
                break
        else:
            raise ValueError("could not place disjoint shapes")
        occupied.append((x, y, r))
        index = int(rng.integers(3)) if hue is None else hue
        color = rng.integers(15, 65, 3)
        color[index] = int(rng.integers(185, 251))
        shape = ("circle", "triangle", "stripe")[int(rng.integers(3))]
        side = 2 * r + 1
        mask = Image.new("L", (4 * side, 4 * side))
        draw = ImageDraw.Draw(mask)
        if shape == "circle":
            draw.ellipse((1, 1, 4 * side - 2, 4 * side - 2), fill=255)
        elif shape == "triangle":
            angles = (
                rng.uniform(-math.pi, math.pi)
                + np.arange(3) * math.tau / 3
                + rng.uniform(-0.30, 0.30, 3)
            )
            points = [
                (
                    round(2 * side + 4 * r * math.cos(a)),
                    round(2 * side + 4 * r * math.sin(a)),
                )
                for a in angles
            ]
            draw.polygon(points, fill=255)
        else:
            pitch = int(rng.integers(max(4, r // 4), max(5, r // 2 + 1)))
            line = max(1, int(pitch * rng.uniform(0.33, 0.67)))
            for i in range(0, side - line + 1, pitch):
                draw.rectangle((4 * i, 0, 4 * (i + line) - 1, 4 * side - 1), fill=255)
        alpha = np.asarray(mask.resize((side, side), Image.Resampling.BOX))
        if foreground is not None:
            foreground[y - r : y + r + 1, x - r : x + r + 1] |= alpha >= 128
        u, v, w, h = cv2.boundingRect(np.uint8(alpha >= 128))
        label = shape + "|" + ("blue", "green", "red")[index]
        truth.append((label, [x - r + u, y - r + v, w, h]))
        region = frame[y - r : y + r + 1, x - r : x + r + 1]
        weight = alpha[:, :, None] / 255
        region[:] = np.rint(region * (1 - weight) + color * weight)
    return truth


def free_layout(read, rng, count, targets):
    totals = {}
    for i in range(count):
        w, h = [(173, 137), (352, 230), (537, 309), (704, 396)][i % 4]
        frame = np.full((h, w, 3), int(rng.integers(12, 210)), np.uint8)
        if i % 5 == 0:
            frame[:] = np.linspace(20, 214, w, dtype=np.uint8)[None, :, None]
        truth = stamp(frame, targets if targets else int(rng.integers(2, 6)), rng)
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 79])
        if not ok:
            raise ValueError("JPEG encoding failed")
        jpeg = cv2.imdecode(buffer, 1)
        blur = cv2.GaussianBlur(frame, (5, 5), 1.0)
        noise = rng.normal(0, 12, frame.shape)
        mixed = np.clip(np.rint(jpeg + noise), 0, 255).astype(np.uint8)
        for name, image in (
            ("plain", frame),
            ("blur", blur),
            ("jpeg", jpeg),
            ("jpeg_noise", mixed),
        ):
            totals.setdefault(name, Counter()).update(score(read(image), truth))
    return totals


def lattice(read, rng, count):
    totals = {}
    for group in ("single", "complete", "partial", "blocker", "hidden"):
        c = Counter()
        for size in (48, 96, 156):
            for i in range(count):
                if group == "single":
                    image, label = make_scene(rng, size)
                    found = read(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                    hits = int(len(found) == 1 and found[0]["label"] == label["obj"])
                    c.update(
                        frames=1, targets=1, hits=hits, detected=len(found), exact=hits
                    )
                    continue
                fraction = (
                    0 if group == "complete" else 1 if group == "hidden" else 0.35
                )
                image, meta = make_multi_object_scene(
                    rng, 2 + i % 3, size, fraction, group == "blocker"
                )
                expected = {(o["pos"], o["obj"]): o for o in meta["labels"]}
                found = read(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                frame_hits = 0
                c["frames"] += 1
                c["detected"] += len(found)
                c["targets"] += sum(not o["occluded"] for o in expected.values())
                c["partial_targets"] += sum(
                    o["occluded"] and o["visible_ratio"] > 0 for o in expected.values()
                )
                for obj in found:
                    x, y = center(obj["box"])
                    zone = "r" + str(int(y * 3 / size) * 3 + int(x * 3 / size))
                    label = expected.pop((zone, obj["label"]), None)
                    if label is None or not label["visible_ratio"]:
                        c["unmatched"] += 1
                    elif label["occluded"]:
                        c["partial_hits"] += 1
                    else:
                        frame_hits += 1
                        c["hits"] += 1
                c["exact"] += int(
                    frame_hits == len(found)
                    and all(o["occluded"] for o in expected.values())
                )
        totals[group] = c
    return totals


def distractions(read, rng, count):
    totals = {}
    for kind in (
        "square",
        "ring",
        "ellipse",
        "cut",
        "cross",
        "joined",
        "two_bars",
        "low_color",
        "random",
        "interleaved",
    ):
        c = Counter()
        for i in range(count):
            image = np.full((170, 246, 3), 32, np.uint8)
            color = [27, 30, 23]
            color[int(rng.integers(3))] = int(rng.integers(163, 243))
            r = int(rng.integers(9, 46))
            x, y = int(rng.integers(r + 5, 240 - r)), int(rng.integers(r + 5, 165 - r))
            angle = float(rng.uniform(0, 180))
            if kind == "square":
                points = cv2.boxPoints(((x, y), (r * 1.4, r * 1.4), angle))
                cv2.fillConvexPoly(image, np.int32(np.rint(points)), color, cv2.LINE_AA)
            elif kind == "ring":
                cv2.circle(image, (x, y), r, color, max(1, r // 3), cv2.LINE_AA)
            elif kind == "ellipse":
                cv2.ellipse(
                    image,
                    (x, y),
                    (r, int(0.64 * r)),
                    angle,
                    0,
                    360,
                    color,
                    -1,
                    cv2.LINE_AA,
                )
            elif kind == "cut":
                cv2.circle(image, (int(0.75 * r), y), r, color, -1, cv2.LINE_AA)
            elif kind == "cross":
                cv2.line(image, (x - r, y), (x + r, y), color, r // 3)
                cv2.line(image, (x, y - r), (x, y + r), color, r // 3)
            elif kind == "joined":
                for sign in (-1, 1):
                    cv2.circle(
                        image,
                        (x + sign * (r // 2), y),
                        r * 2 // 3,
                        color,
                        -1,
                        cv2.LINE_AA,
                    )
            elif kind == "two_bars":
                for offset in (0, 5):
                    image[y - r : y + r, x + offset : x + offset + 2] = color
            elif kind == "low_color":
                cv2.circle(image, (x, y), r, (91, 99, 70), -1, cv2.LINE_AA)
            elif kind == "random":
                image = rng.integers(0, 256, image.shape, dtype=np.uint8)
            else:
                for j in range(12):
                    left = 36 + i % 8 + j * 5
                    image[41:101, left : left + 3] = (
                        (24, 29, 220) if j % 2 else (30, 215, 27)
                    )
            if i % 2:
                image = cv2.imdecode(
                    cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 79])[1], 1
                )
            found = read(image)
            c.update(frames=1, detected=len(found), with_detection=int(bool(found)))
        totals[kind] = c
    return totals


def _small_contours(rng, key, n):
    for i in range(n):
        x, y = map(int, rng.integers(18, 51, 2))
        r = int(rng.integers(5, 16))
        f = np.full((72, 72, 3), int(rng.integers(10, 230)), np.uint8)
        angle = rng.uniform(0, 180)
        c = [int(t) for t in rng.integers(12, 64, 3)]
        h = int(rng.integers(3))
        c[h] = int(rng.integers(169, 248))
        if key == "disk" or key == "cut" or key == "hole":
            cv2.circle(f, (x, y), r, c, -1, cv2.LINE_AA)
            if key == "cut":
                f[: y - r // 2] = f[0, 0]
            if key == "hole":
                cv2.circle(
                    f, (x, y), max(2, r // 3), tuple(map(int, f[0, 0])), -1, cv2.LINE_AA
                )
        elif key in ("ellipse", "near_ellipse"):
            cv2.ellipse(
                f,
                (x, y),
                (r, round(r * (0.72 if key == "ellipse" else 0.82))),
                float(angle),
                0,
                360,
                c,
                -1,
                cv2.LINE_AA,
            )
        elif key == "square":
            p = cv2.boxPoints(((x, y), (1.65 * r, 1.65 * r), float(angle)))
            cv2.fillConvexPoly(f, np.int32(np.rint(p)), c, cv2.LINE_AA)
        else:
            count = int(key)
            a = np.deg2rad(angle) + np.arange(count) * 2 * np.pi / count
            p = np.array([x + r * np.cos(a), y + r * np.sin(a)]).T
            cv2.fillConvexPoly(f, np.int32(np.rint(p)), c, cv2.LINE_AA)
        if i % 3 == 2:
            f = np.uint8(np.clip(np.rint(f + rng.normal(0, 9, f.shape)), 0, 255))
        if i % 3:
            f = cv2.imdecode(
                cv2.imencode(
                    ".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(63, 93))]
                )[1],
                1,
            )
        yield (
            f,
            (
                "circle|" + ("blue", "green", "red")[h],
                [x - r, y - r, 2 * r + 1, 2 * r + 1],
            ),
            i % 3,
        )


def contours(read, rng, count):
    """Small shapes can have almost identical raster footprints. Report false activations separately."""
    totals = {}
    for kind in (
        "disk",
        "square",
        "hole",
        "cut",
        "ellipse",
        "near_ellipse",
        "5",
        "6",
        "8",
    ):
        c = Counter()
        for image, truth, condition in _small_contours(rng, kind, count):
            found = read(image)
            c.update(score(found, [truth] if kind == "disk" else []))
            c[("plain", "jpeg", "noise_jpeg")[condition]] += len(found)
        totals[kind] = c
    return totals


def real_background(read, folder, rng):
    if not __package__:
        from bench_video_rgbd import _unpack
    else:
        from .bench_video_rgbd import _unpack

    paths = sorted(folder.glob("fr3_*.fo.mcap"))
    if not paths:
        raise ValueError("expected local Freiburg 3 recordings")
    totals = {}
    for p in paths:
        counts = Counter()
        with tempfile.TemporaryDirectory() as temp:
            bitstream = Path(temp) / "rgb.h264"
            n = len(_unpack(p, bitstream)[0])
            cap = cv2.VideoCapture(str(bitstream))
            try:
                for t in range(n):
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError("missing RGB frame")
                    if t % 30:
                        continue
                    plain = read(image)
                    counts["original_activations"] += len(plain)
                    counts["original_active_frames"] += int(bool(plain))
                    truth = stamp(image, 3, rng)
                    counts.update(score(read(image), truth))
            finally:
                cap.release()
        totals[p.name] = counts
    return totals


def depth_grid(read, rng, count):
    """Count background errors and unmeasured shapes separately, with and without color."""
    from lingshu.world_video.registered_depth import (
        measure_observations,
        measure_surfaces,
    )

    totals = {}
    for i in range(count):
        w, h = [(173, 137), (352, 230), (537, 309), (704, 396)][i % 4]
        frame = np.full((h, w, 3), int(rng.integers(12, 210)), np.uint8)
        foreground = np.zeros((h, w), dtype=bool)
        truth = stamp(frame, int(rng.integers(2, 6)), rng, foreground=foreground)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 79])
        if not ok:
            raise ValueError("JPEG encoding failed")
        noisy = cv2.imdecode(buf, 1) + rng.normal(0, 12, frame.shape)
        mixed = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
        for name, image in (("plain", frame), ("jpeg_noise", mixed)):
            objects = read(image)
            counts = totals.setdefault(name, Counter())
            counts.update(score(objects, truth))
            boxes = [obj["box"] for obj in objects]
            for case, z in (("valid", 2.0), ("holes", 0.0), ("shifted", 2.0)):
                depth = np.where(foreground, z, 3.5)
                if case == "shifted":
                    depth[:, 1:] = depth[:, :-1].copy()
                    depth[:, 0] = 3.5
                without = measure_surfaces(depth, boxes, w, h)
                masked = measure_observations(depth, objects, w, h)
                for obj, box, color in zip(objects, without, masked, strict=True):
                    shape = obj["label"].split("|")[0]
                    for method, reading in (("box", box), ("color", color)):
                        outcome = {None: "unknown", 2.0: "hit", 3.5: "background"}[
                            reading.get("z_m")
                        ]
                        counts[f"{case}_{method}_{outcome}"] += 1
                        counts[f"{case}_{shape}_{method}_{outcome}"] += 1
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", choices=("shapes", "shape-regions"), required=True)
    parser.add_argument(
        "--group",
        choices=(
            "lattice",
            "single",
            "multiple",
            "distractors",
            "contours",
            "rgbd",
            "depth",
        ),
        required=True,
    )
    parser.add_argument("--seed", type=int, default=1641)
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    if args.count <= 0 or (args.group == "rgbd" and args.directory is None):
        parser.error("positive count required, and --directory for rgbd")
    cv2.setNumThreads(1)
    read = shape_observations
    if args.reader == "shape-regions":
        from lingshu.world_video.shape_regions import detect_shape_regions

        def read(frame):
            return detect_shape_regions(frame)[0]

    rng = np.random.default_rng(args.seed)
    if args.group == "depth":
        if args.reader != "shape-regions":
            parser.error("--group depth requires --reader shape-regions")
        results = depth_grid(read, rng, args.count)
    elif args.group == "lattice":
        results = lattice(read, rng, args.count)
    elif args.group == "distractors":
        results = distractions(read, rng, args.count)
    elif args.group == "contours":
        results = contours(read, rng, args.count)
    elif args.group == "rgbd":
        results = real_background(read, args.directory, rng)
    else:
        results = free_layout(
            read, rng, args.count, 1 if args.group == "single" else None
        )
    print(json.dumps(results, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
