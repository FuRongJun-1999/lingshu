"""Reproducible video, shape, forecast and durability measurements on the working tree."""

import argparse
import json
import math
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lingshu.nn.hex_hier import make_scene_dataset, perceive_scene_hex
from lingshu.world_video.geometry import center, iou
from lingshu.world_video.session import analyze, file_hash, video_reader


def shapes():
    counts = {}
    for sigma in (0, 45, 90):
        stats = {
            method: dict(correct=0, wrong=0, unknown=0)
            for method in ("baseline", "current")
        }
        for seed in (103, 214, 317, 429):
            images, labels = make_scene_dataset(48, 48, seed=seed)
            rng = np.random.default_rng(seed + 820)
            for im, truth in zip(images, labels["obj"]):
                img = np.clip(
                    im.astype(float) + rng.normal(0, sigma, im.shape), 0, 255
                ).astype(np.uint8)
                for method in stats:
                    pred = perceive_scene_hex(
                        img,
                        cells_across=24 if sigma == 0 else 8,
                        recover_noise=method == "current",
                    )
                    key = (
                        "unknown"
                        if pred is None
                        else "correct"
                        if pred["category"] == truth
                        else "wrong"
                    )
                    stats[method][key] += 1
        counts[str(sigma)] = stats
    rng = np.random.default_rng(779)
    blanks = [
        np.clip(rng.normal(90, 62, (48, 48, 3)), 0, 255).astype(np.uint8)
        for _ in range(48)
    ]
    counts["noise_only_false_detections"] = sum(
        perceive_scene_hex(im, cells_across=8, recover_noise=True) is not None for im in blanks
    )
    return counts


def _annotations(labels):
    rows = np.loadtxt(labels, delimiter=",", ndmin=2)
    if not len(rows) or rows.shape[1] not in (4, 8) or not np.isfinite(rows).all():
        raise ValueError("expected one finite rectangle or quadrilateral per frame")
    polygons = None
    boxes = rows
    if rows.shape[1] == 8:
        import cv2

        corners = rows.reshape(-1, 4, 2)
        low = corners.min(axis=1)
        boxes = np.column_stack((low, corners.max(axis=1) - low))
        polygons = corners.astype(np.float32)
        if not all(cv2.isContourConvex(poly) for poly in polygons):
            raise ValueError("expected four ordered corners of a convex quadrilateral")
    if (boxes[:, 2:] <= 0).any():
        raise ValueError("annotation width and height must be positive")
    return boxes, polygons


def _polygon_iou(box, polygon):
    import cv2

    x, y, w, h = box
    rect = np.array([(x, y), (x+w, y), (x+w, y+h), (x, y+h)], dtype=np.float32)
    intersection, _ = cv2.intersectConvexConvex(rect, polygon, handleNested=True)
    union = w*h + cv2.contourArea(polygon) - intersection
    return max(0.0, min(1.0, intersection / union))


def tracking(video, labels, db, start, mode="target"):
    from lingshu.world_video.session import REGION_MODES

    truth, polygons = _annotations(labels)
    # Ground truth is provided to the tracker once at initialization.
    out = analyze(
        video, db, mode, truth[0].astype(int).tolist() if mode in REGION_MODES else None
    )
    if not out["complete"] or out["last_frame"] + 1 != len(truth):
        raise ValueError("video and annotation frame counts must agree")
    overlap = []
    region_overlap = []
    distances = []
    predictions = []
    holds = []
    found = 0
    prev = None
    with closing(sqlite3.connect(db)) as con:
        records = con.execute("SELECT n, record FROM frames ORDER BY n")
        for index, ((n, line), annotation) in enumerate(zip(records, truth, strict=True)):
            if index != n:
                raise ValueError("session frame numbers must match annotation rows")
            row = json.loads(line)
            gt = annotation.tolist()
            objects = row["objects"]
            obj = next((v for v in objects if v["id"] == "T00001"), None)
            if index:
                overlap.append(iou(obj["box"], gt) if obj else 0.0)
                if polygons is not None:
                    region_overlap.append(_polygon_iou(obj["box"], polygons[index]) if obj else 0.0)
                if obj:
                    found += 1
                    distances.append(math.dist(center(obj["box"]), center(gt)))
                if prev:
                    predictions.append(math.dist(prev["next_xy"], center(gt)))
                    holds.append(math.dist(center(prev["box"]), center(gt)))
            prev = obj
    if polygons is None:
        region_overlap = overlap
    box_hits = sum(value >= 0.5 for value in overlap)
    polygon_hits = sum(value >= 0.5 for value in region_overlap)
    return dict(
        frames=len(truth),
        first_original_index=start,
        source_sha256=file_hash(video),
        annotation_sha256=file_hash(labels),
        scored=len(overlap),
        observed=found,
        mean_iou=float(np.mean(overlap)) if overlap else None,
        iou_at_50=box_hits / len(overlap) if overlap else None,
        box_hits=box_hits,
        polygon_hits=polygon_hits,
        mean_polygon_iou=float(np.mean(region_overlap)) if region_overlap else None,
        observed_mean_center_error_px=float(np.mean(distances)) if distances else None,
        forecasts_scored=len(predictions),
        forecast_error_px=float(np.mean(predictions)) if predictions else None,
        hold_error_px=float(np.mean(holds)) if holds else None,
    )


def _mask_region(line, width, height):
    """Decode one VOT RLE region, including its all-background representation."""
    if not line.startswith("m"):
        raise ValueError("expected a VOT mask region")
    x, y, w, h, *runs = map(int, line[1:].split(","))
    if w == h == 0 and runs == [0]:
        return x, y, np.empty((0, 0), dtype=bool), None
    if (
        not 0 < w <= width
        or not 0 < h <= height
        or not runs
        or min(runs) < 0
        or sum(runs) != w * h
    ):
        raise ValueError("invalid VOT mask extent or run lengths")
    pixels = (
        np.repeat(np.arange(len(runs), dtype=np.int64) % 2, runs)
        .astype(bool)
        .reshape(h, w)
    )
    ys, xs = np.nonzero(pixels)
    box = (
        None
        if not len(xs)
        else [
            int(x + xs.min()),
            int(y + ys.min()),
            int(np.ptp(xs)) + 1,
            int(np.ptp(ys)) + 1,
        ]
    )
    return x, y, pixels, box


def tracking_longterm(video, labels, db, mode="target"):
    """Score continuous tracking against VOT-LT rectangles and explicit NaN gaps."""
    truth = np.loadtxt(labels, delimiter=",", ndmin=2)
    if not len(truth) or truth.shape[1] != 4:
        raise ValueError("expected one rectangle or four NaNs per frame")
    absent = np.isnan(truth).all(axis=1)
    visible = np.isfinite(truth).all(axis=1) & (truth[:, 2:] > 0).all(axis=1)
    if not (absent | visible).all() or not visible[0]:
        raise ValueError("expected a visible first rectangle and valid VOT-LT rows")
    info = analyze(video, db, mode, truth[0].astype(int).tolist())
    if not info["complete"] or info["last_frame"] + 1 != len(truth):
        raise ValueError("video and annotation frame counts must agree")
    result = {
        "scored": len(truth) - 1,
        "visible": int(visible[1:].sum()),
        "absent": int(absent.sum()),
        "observed_visible": 0,
        "false_positives": 0,
        "box_hits": 0,
        "reappearances": 0,
        "hits_on_first_reappearing_frame": 0,
        "gaps": [],
        "source_sha256": file_hash(video),
        "annotation_sha256": file_hash(labels),
    }
    with closing(sqlite3.connect(db)) as con:
        records = con.execute("SELECT n,record FROM frames WHERE n>0 ORDER BY n")
        for n, (ref, (number, record)) in enumerate(zip(truth[1:], records, strict=True), 1):
            if number != n:
                raise ValueError("session frame numbers must match annotation rows")
            box = next((o["box"] for o in json.loads(record)["objects"] if o["id"] == "T00001"), None)
            if absent[n]:
                result["false_positives"] += box is not None
                if not absent[n - 1]:
                    result["gaps"].append({"first_absent": n, "last_absent": n,
                                           "false_positives": 0, "reappeared": None, "first_hit": None})
                gap = result["gaps"][-1]
                gap["last_absent"] = n
                gap["false_positives"] += int(box is not None)
                continue
            hit = int(box is not None and iou(box, ref) >= 0.5)
            result["observed_visible"] += box is not None
            result["box_hits"] += hit
            if absent[n - 1]:
                result["reappearances"] += 1
                result["hits_on_first_reappearing_frame"] += hit
                result["gaps"][-1]["reappeared"] = n
            if hit and result["gaps"] and result["gaps"][-1]["first_hit"] is None:
                result["gaps"][-1]["first_hit"] = n
    return result


def tracking_masks(video, labels, db, mode="target"):
    with video_reader(video) as cap:
        ok, first = cap.read()
        if not ok:
            raise ValueError("could not decode first frame")
    height, width = first.shape[:2]
    lines = labels.read_text(encoding="utf8").splitlines()
    if not lines:
        raise ValueError("missing first-frame annotation")
    roi = _mask_region(lines[0], width, height)[3]
    if roi is None:
        raise ValueError("the first frame needs a visible target")
    info = analyze(video, db, mode, roi)
    if not info["complete"] or len(lines) != info["last_frame"] + 1:
        raise ValueError("video and annotation frame counts must agree")
    result = dict(
        visible=0,
        absent=0,
        observed=0,
        false_positives=0,
        box_hits=0,
        mask_hits=0,
        source_sha256=file_hash(video),
        annotation_sha256=file_hash(labels),
    )
    with closing(sqlite3.connect(db)) as con:
        rows = con.execute("SELECT n,record FROM frames WHERE n>0 ORDER BY n")
        for index, (line, (number, record)) in enumerate(
            zip(lines[1:], rows, strict=True), 1
        ):
            if number != index:
                raise ValueError("session frame numbers must match annotation rows")
            x, y, mask, truth = _mask_region(line, width, height)
            box = next(
                (
                    o["box"]
                    for o in json.loads(record)["objects"]
                    if o["id"] == "T00001"
                ),
                None,
            )
            if truth is None:
                result["absent"] += 1
                result["false_positives"] += box is not None
                continue
            result["visible"] += 1
            if box is None:
                continue
            result["observed"] += 1
            result["box_hits"] += int(iou(box, truth) >= 0.5)
            bx, by, bw, bh = box
            left, top = max(0, bx - x), max(0, by - y)
            right, bottom = (
                min(mask.shape[1], bx + bw - x),
                min(mask.shape[0], by + bh - y),
            )
            intersection = (
                int(mask[top:bottom, left:right].sum())
                if left < right and top < bottom
                else 0
            )
            result["mask_hits"] += int(
                intersection / (bw * bh + int(mask.sum()) - intersection) >= 0.5
            )
    return result


def soak(video, db, roi, realtime=False):
    from lingshu.world_video.demo import make_demo

    if not video.exists():
        make_demo(video, frames=14400, fps=4.0, compact=True)
    import psutil

    this = psutil.Process()
    samples = []
    begin = time.monotonic()

    def record(row, frame, total):
        if realtime:
            delay = begin + (row["n"] + 1) / 4.0 - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        if row["n"] % 300 == 0:
            samples.append([row["n"], this.memory_info().rss])

    out = analyze(video, db, "target", roi, progress=record)
    with sqlite3.connect(db) as con:
        cnt, lo, hi = con.execute(
            "select count(*),min(n),max(n) from frames"
        ).fetchone()
        integrity = con.execute("pragma integrity_check").fetchone()[0]
    assert integrity == "ok" and out["complete"] and (cnt, lo, hi) == (14400, 0, 14399)
    return dict(
        frames=cnt,
        media_seconds=cnt / out["fps"],
        wall_seconds=time.monotonic() - begin,
        realtime=realtime,
        integrity=integrity,
        rss_bytes_samples=samples,
        database_bytes=db.stat().st_size,
    )


if __name__ == "__main__":
    from lingshu.world_video.session import REGION_MODES

    p = argparse.ArgumentParser()
    p.add_argument("case", choices=("shapes", "tracking", "tracking-masks", "tracking-longterm", "soak"))
    p.add_argument("--video", type=Path)
    p.add_argument("--truth", type=Path)
    p.add_argument("--mode", choices=REGION_MODES, default="target")
    p.add_argument("--db", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--realtime",
        action="store_true",
        help="Process the soak clip at its recorded frame rate",
    )
    a = p.parse_args()
    if a.case == "shapes":
        result = shapes()
    elif a.case == "tracking":
        result = tracking(a.video, a.truth, a.db, a.start, a.mode)
    elif a.case == "tracking-masks":
        result = tracking_masks(a.video, a.truth, a.db, a.mode)
    elif a.case == "tracking-longterm":
        result = tracking_longterm(a.video, a.truth, a.db, a.mode)
    else:
        result = soak(a.video, a.db, [43, 26, 17, 17], a.realtime)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "rss_bytes_samples"},
            ensure_ascii=False,
        )
    )
