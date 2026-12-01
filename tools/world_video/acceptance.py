"""Reproducible video, shape, forecast and durability measurements on the working tree."""

import argparse
import json
import math
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lingshu.nn.hex_hier import make_scene_dataset, perceive_scene_hex
from lingshu.world_video.perception import center, iou
from lingshu.world_video.session import analyze, file_hash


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


def tracking(video, labels, db, start, mode="target"):
    truth = np.loadtxt(labels, delimiter=",").reshape(-1, 4)
    # Ground truth is provided to the tracker once at initialization.
    out = analyze(
        video, db, mode, truth[0].astype(int).tolist() if mode == "target" else None
    )
    overlap = []
    distances = []
    predictions = []
    holds = []
    found = 0
    prev = None
    with sqlite3.connect(db) as con:
        for index, (line,) in enumerate(
            con.execute("SELECT record FROM frames ORDER BY n")
        ):
            if index >= len(truth):
                break
            row = json.loads(line)
            gt = truth[index].tolist()
            objects = row["objects"]
            obj = next((v for v in objects if v["id"] == "T00001"), None)
            if index:
                overlap.append(iou(obj["box"], gt) if obj else 0.0)
                if obj:
                    found += 1
                    distances.append(math.dist(center(obj["box"]), center(gt)))
                if prev:
                    predictions.append(math.dist(prev["next_xy"], center(gt)))
                    holds.append(math.dist(center(prev["box"]), center(gt)))
            prev = obj
    assert out["complete"] and out["last_frame"] + 1 == len(truth), (out, len(truth))
    return dict(
        frames=len(truth),
        first_original_index=start,
        source_sha256=file_hash(video),
        annotation_sha256=file_hash(labels),
        scored=len(overlap),
        observed=found,
        mean_iou=float(np.mean(overlap)),
        iou_at_50=float(np.mean(np.array(overlap) >= 0.5)),
        observed_mean_center_error_px=float(np.mean(distances)),
        forecasts_scored=len(predictions),
        forecast_error_px=float(np.mean(predictions)),
        hold_error_px=float(np.mean(holds)),
    )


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
    p.add_argument("case", choices=("shapes", "tracking", "soak"))
    p.add_argument("--video", type=Path)
    p.add_argument("--truth", type=Path)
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
        result = tracking(a.video, a.truth, a.db, a.start)
    else:
        result = soak(a.video, a.db, [43, 26, 17, 17], a.realtime)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "rss_bytes_samples"},
            ensure_ascii=False,
        )
    )
