"""Replay public MOT17 / MOT20 detections through VideoWorld. This is an association diagnostic.

Run with MOT17Labels.zip or MOT20Labels.zip, NumPy and SciPy. The benchmark never reads
images or injects reference identities into the tracker. The independent scorer
uses SciPy for frame and trajectory pairing; VideoWorld does not require SciPy.
"""

import argparse
import configparser
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lingshu.world_video.engine import VideoWorld


def load(archive, name, threshold):
    root = ("MOT20Labels/train/" + name) if name.startswith("MOT20-") else ("train/MOT17-" + name)
    mot15 = name.startswith("MOT15-")
    if mot15:
        root = "MOT15Labels/train/" + name.removeprefix("MOT15-")
    meta = configparser.ConfigParser()
    meta.read_string(archive.read(root + "/seqinfo.ini").decode("utf8"))
    config = meta["Sequence"]
    detections = defaultdict(list)
    truth = defaultdict(list)
    for row in archive.read(root + "/det/det.txt").splitlines():
        frame, _, x, y, w, h, score, *_ = map(float, row.split(b","))
        if score >= threshold:
            detections[int(frame)].append({"label": "person", "box": [x - 1, y - 1, w, h], "score": score})
    for row in archive.read(root + "/gt/gt.txt").splitlines():
        frame, eid, x, y, w, h, active, category, *_ = map(float, row.split(b","))
        # MOT15 uses the columns following the active flag for world coordinates.
        if active == 1 and (mot15 or category == 1):
            truth[int(frame)].append((int(eid), [x - 1, y - 1, w, h]))
    return config, detections, truth


def pair(readings, labels):
    if not labels or not readings:
        return []
    a = np.asarray([item["box"] for item in readings], dtype=float)[:, None, :]
    b = np.asarray([box for _, box in labels], dtype=float)[None, :, :]
    upper = np.minimum(a[:, :, :2] + a[:, :, 2:], b[:, :, :2] + b[:, :, 2:])
    lower = np.maximum(a[:, :, :2], b[:, :, :2])
    common = np.maximum(upper - lower, 0).prod(axis=2)
    overlap = common / (a[:, :, 2:].prod(axis=2) + b[:, :, 2:].prod(axis=2) - common)
    # First maximize the number of matches at IoU >= .5, then total overlap.
    value = np.where(overlap >= 0.5, min(overlap.shape) + overlap, 0)
    ids, refs = linear_sum_assignment(value, maximize=True)
    return [(readings[i]["id"], labels[j][0]) for i, j in zip(ids, refs) if value[i, j] > 0]


def score_trajectory(counts):
    tracks = sorted({track for track, _ in counts})
    labels = sorted({label for _, label in counts})
    hits = np.array([[counts[track, label] for label in labels] for track in tracks])
    return int(hits[linear_sum_assignment(hits, maximize=True)].sum()) if counts else 0


def replay(archive, name, threshold):
    cfg, det, gt = load(archive, name, threshold)
    fps = cfg.getint("frameRate")
    frames = cfg.getint("seqLength")
    world = VideoWorld(cfg.getint("imWidth"), cfg.getint("imHeight"))
    seen, assigned, counts = {}, {}, Counter()
    totals = {
        "frames": frames,
        "detections": 0,
        "matches": 0,
        "links": 0,
        "breaks": 0,
        "gap_links": 0,
        "gap_breaks": 0,
        "reused": 0,
        "wrong_reuse": 0,
    }
    for n in range(1, frames + 1):
        rows = world.step(n - 1, (n - 1) / fps, det[n])["objects"]
        if len({item["id"] for item in rows}) != len(rows) or len(rows) != len(det[n]):
            raise ValueError("detection count or identity uniqueness changed")
        totals["detections"] += len(rows)
        for track, label in pair(rows, gt[n]):
            counts[track, label] += 1
            totals["matches"] += 1
            if label in seen:
                old_frame, previous = seen[label]
                if n - old_frame <= world.MAX_GAP:
                    totals["links"] += 1
                    totals["breaks"] += previous != track
                    if n - old_frame > 1:
                        totals["gap_links"] += 1
                        totals["gap_breaks"] += previous != track
            if track in assigned:
                old_frame, previous = assigned[track]
                if n - old_frame <= world.MAX_GAP:
                    totals["reused"] += 1
                    totals["wrong_reuse"] += previous != label
            seen[label] = n, track
            assigned[track] = n, label
    return dict(**totals, consistent=score_trajectory(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--detector", choices=["SDP", "FRCNN", "DPM", "MOT20"], default="SDP")
    args = parser.parse_args()
    if args.detector == "MOT20":
        names = ["MOT20-" + seq for seq in ("01", "02", "03", "05")]
    else:
        names = [seq + "-" + args.detector for seq in ("02", "04", "05", "09", "10", "11", "13")]
    with ZipFile(args.archive) as zf:
        results = {name: replay(zf, name, 0.5) for name in names}
    total = {k: sum(r[k] for r in results.values()) for k in next(iter(results.values()))}
    print(json.dumps({"detector": args.detector, "sequences": results, "total": total}, indent=2))


if __name__ == "__main__":
    main()
