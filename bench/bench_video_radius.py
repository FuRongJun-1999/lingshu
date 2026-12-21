"""Replay MOT detection streams or TUM RGB-D videos. Compare radii issued for exactly the same forecast."""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bench_video_association import load, pair
else:
    from .bench_video_association import load, pair

from lingshu.world_video.engine import VideoWorld
from lingshu.world_video.geometry import center


def add(group, error, base, radius):
    group["checks"] += 1
    for name, r in (("track", base), ("calibrated", radius)):
        group[name + "_inside"] += error <= r
        group[name + "_radius_sum"] += r
        group[name + "_loss_sum"] += max(.9 * (error - r), .1 * (r - error))
        group[name + "_outside_by_5"] += error > r + 5


def check(groups, issued, observed):
    error = math.dist(issued["next_xy"], center(observed["box"]))
    receipt = observed["verified"]
    radius = issued["radius_px"]
    if (receipt["error_px"] != error or receipt["radius_px"] != radius
            or receipt["inside"] != (error <= radius)):
        raise ValueError("verification disagrees with the issued forecast")
    base = issued["radius_evidence"]["track_radius_px"]
    add(groups["all"], error, base, radius)
    count = issued["evidence"]
    phase = "first" if not count else "one_two" if count < 3 else "established"
    add(groups[phase], error, base, radius)
    if not count:
        kind = "recovered" if issued["association"].get("unseen_frames") else "new"
        add(groups[kind], error, base, radius)
    if issued["radius_evidence"]["method"] == "rolling_quantile":
        add(groups["pooled"], error, base, radius)
    return error


def replay_rgbd(path):
    import cv2
    if not __package__:
        from bench_video_rgbd import _observe, _unpack
    else:
        from .bench_video_rgbd import _observe, _unpack

    groups = defaultdict(Counter)
    previous = {}

    def score(objects):
        nonlocal previous
        for obj in objects:
            if obj["id"] in previous:
                check(groups, previous[obj["id"]], obj)
        previous = {r["id"]: r for r in objects}

    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory() as folder:
        stream = Path(folder) / "rgb.h264"
        frames = len(_unpack(path, stream)[0])
        _observe(stream, frames, "session", on_objects=score)
    return {"name": path.name, "groups": groups}


def replay(job):
    path, name = job
    with ZipFile(path) as archive:
        cfg, detections, labels = load(archive, name, .5)
    world = VideoWorld(cfg.getint("imWidth"), cfg.getint("imHeight"))
    fps = cfg.getint("frameRate")
    groups = defaultdict(Counter)
    digest = hashlib.sha256()
    previous = {}
    for n in range(1, cfg.getint("seqLength") + 1):
        readings = world.step(n - 1, (n - 1) / fps, detections[n])["objects"]
        digest.update(json.dumps((n - 1, [r["id"] for r in readings])).encode())
        # References are kept on the scoring side, even if a detection was lost.
        matched = dict(pair(readings, labels[n]))
        truth = {i: center(box) for i, box in labels[n]}
        current = {r["id"]: r for r in readings}
        for track, (issued, label) in previous.items():
            base = issued["radius_evidence"]["track_radius_px"]
            radius = issued["radius_px"]
            if label in truth:
                add(groups["reference"], math.dist(issued["next_xy"], truth[label]), base, radius)
            observed = current.get(track)
            if not observed:
                continue
            error = check(groups, issued, observed)
            if label is not None and track in matched:
                kind = "same_id" if label == matched[track] else "changed_id"
                add(groups[kind], error, base, radius)
        previous = {t: (r, matched.get(t)) for t, r in current.items()}
    return {"name": name, "identity_digest": digest.hexdigest(), "groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder containing MOTxxLabels.zip or fr3_*.fo.mcap")
    parser.add_argument("--dataset", choices=("MOT15", "MOT17", "MOT20", "RGBD"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    source = args.directory / (args.dataset + "Labels.zip")
    if args.dataset == "MOT15":
        with ZipFile(source) as archive:
            names = sorted("MOT15-" + p.split("/")[2] for p in archive.namelist()
                           if p.startswith("MOT15Labels/train/") and p.endswith("/seqinfo.ini"))
    elif args.dataset == "MOT20":
        names = ["MOT20-" + s for s in ("01", "02", "03", "05")]
    elif args.dataset == "MOT17":
        names = [s + "-" + d for d in ("SDP", "FRCNN", "DPM")
                 for s in ("02", "04", "05", "09", "10", "11", "13")]
    if args.dataset == "RGBD":
        worker, jobs = replay_rgbd, sorted(args.directory.glob("fr3_*.fo.mcap"))
    else:
        worker, jobs = replay, [(source, name) for name in names]
    if not jobs:
        parser.error("no sequences found")
    if args.workers == 1:
        results = list(map(worker, jobs))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(worker, jobs))
    totals = defaultdict(Counter)
    for result in results:
        for group, counts in result["groups"].items():
            totals[group].update(counts)
    print(json.dumps({"sequences": results, "totals": totals}, allow_nan=False))


if __name__ == "__main__":
    main()
