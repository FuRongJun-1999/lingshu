"""Reproducible video, shape, forecast and durability measurements on the working tree."""

import argparse
import json
import math
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lingshu.nn.hex_hier import make_scene_dataset, perceive_scene_hex
from lingshu.world.forecast_evaluation import ForecastComparison
from lingshu.world_video.geometry import center, iou
from lingshu.world_video.session import analyze, connect, file_hash, make_target_tracker, session_info, video_reader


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


def tracking(video, labels, db, start, mode="target", tracker=None):
    truth, polygons = _annotations(labels)
    # Ground truth is provided to the tracker once at initialization.
    out = analyze(
        video, db, mode, truth[0].astype(int).tolist() if mode == "target" else None,
        tracker=tracker,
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


def _target(line):
    return next((obj for obj in json.loads(line)["objects"] if obj["id"] == "T00001"), None)


def compare_tracking(labels, baseline, candidate):
    boxes, _ = _annotations(labels)
    meta = [session_info(db) for db in (baseline, candidate)]
    roi = boxes[0].astype(int).tolist()
    if not all(m["complete"] and m["mode"] == "target" and m["last_frame"] + 1 == len(boxes)
               and m["roi"] == roi for m in meta):
        raise ValueError("expected complete target sessions with the annotated frame count and initial ROI")
    if meta[0]["sha256"] != meta[1]["sha256"]:
        raise ValueError("target sessions must use the same source video")

    coverage = Counter()
    scores = [ForecastComparison("px"), ForecastComparison("px")]
    query = "SELECT n, record FROM frames ORDER BY n"
    with closing(connect(baseline, True)) as first, closing(connect(candidate, True)) as second:
        for n, (before, after, truth) in enumerate(zip(first.execute(query), second.execute(query), boxes, strict=True)):
            if before[0] != n or after[0] != n:
                raise ValueError("session frame numbers must match annotation rows")
            if n == len(boxes) - 1:
                continue
            objects = [_target(before[1]), _target(after[1])]
            if all(objects):
                group = "_".join("hit" if iou(obj["box"], truth) >= 0.5 else "off" for obj in objects)
                coverage["both"] += 1
            elif objects[0]:
                group = "baseline_only"
            elif objects[1]:
                group = "candidate_only"
            else:
                group = "neither"
            coverage[group] += 1
            destination = center(boxes[n + 1])
            for score, obj in zip(scores, objects):
                if obj:
                    position = center(obj["box"])
                    score.verify(group, obj["next_xy"], position, destination)
                    if all(objects):
                        score.verify("both", obj["next_xy"], position, destination)

    return {
        "source_sha256": meta[0]["sha256"], "annotation_sha256": file_hash(labels),
        "scored_transitions": len(boxes) - 1, "coverage": dict(coverage),
        **{key: {"tracker": m.get("tracker", "vittrack"), "by_group": score.report()["by_group"]}
           for key, m, score in zip(("baseline", "candidate"), meta, scores)},
    }


def absence_controls(video, labels, tracker, scene):
    """Count false observations after an eight-frame prefix with the selected object."""
    import cv2

    cv2.setNumThreads(1)
    roi = _annotations(labels)[0][0].astype(int).tolist()

    def first_frames(path, count):
        with video_reader(path) as cap:
            for _ in range(count):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"expected at least {count} frames in {path}")
                yield frame

    prefix = list(first_frames(video, 8))
    height, width = prefix[0].shape[:2]
    rng = np.random.default_rng(616)
    noise = rng.integers(0, 256, prefix[0].shape, dtype=np.uint8)
    tile = cv2.resize(rng.integers(0, 256, (12, 16, 3), dtype=np.uint8), (width, height))
    black = np.zeros_like(prefix[0])
    controls = {
        "dark": (black for _ in range(18)),
        "noise": (np.roll(noise, (2 * i, 4 * i), (0, 1)) for i in range(18)),
        "texture": (np.roll(tile, (2 * i, 4 * i), (0, 1)) for i in range(18)),
        "scene_cut": (cv2.resize(frame, (width, height)) for frame in first_frames(scene, 18)),
    }
    counts = {}
    for name, frames in controls.items():
        model = make_target_tracker(tracker, roi)
        for frame in prefix:
            model.observe(frame)
        counts[name] = sum(bool(model.observe(frame)) for frame in frames)
    return {"tracker": tracker, "frames_per_control": 18, "false_positives": counts}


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
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=("shapes", "tracking", "paired", "absence", "soak"))
    p.add_argument("--video", type=Path)
    p.add_argument("--truth", type=Path)
    p.add_argument("--tracker", choices=("vittrack", "nanotrack-v3"))
    p.add_argument("--scene", type=Path, default=ROOT / "lingshu/world_video/assets/real-demo.avi")
    p.add_argument("--db", type=Path)
    p.add_argument("--candidate-db", type=Path, help="Completed candidate session for the paired comparison")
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
        result = tracking(a.video, a.truth, a.db, a.start, tracker=a.tracker)
    elif a.case == "paired":
        if not all((a.truth, a.db, a.candidate_db)):
            p.error("paired requires --truth, --db and --candidate-db")
        result = compare_tracking(a.truth, a.db, a.candidate_db)
    elif a.case == "absence":
        result = absence_controls(a.video, a.truth, a.tracker or "vittrack", a.scene)
    else:
        result = soak(a.video, a.db, [43, 26, 17, 17], a.realtime)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "rss_bytes_samples"},
            ensure_ascii=False,
        )
    )
