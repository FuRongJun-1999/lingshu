"""Replay official VOT19-LT JPEGs directly, without transcoding or a session DB.

python bench/bench_hextrack_vot.py --folder /path/to/vot ballet bird1
The folder contains list.json and NAME-gt.zip / NAME-rgb.zip for each sequence.
One JSON record per sequence. The first rectangle initializes each tracker and
is not scored. Only the pixels, in chronological order, reach observe().
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lingshu.world_video.geometry import iou
from lingshu.world_video.hextrack import LiteTracker

MODES = ("hex63-lite", "hex64-lite")


def checked(path, spec):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha1").hexdigest() != spec["checksum"]:
            raise ValueError(f"{path}: SHA-1 differs from list.json")
    return ZipFile(path)


def labels(folder, info):
    with checked(folder / (info["name"] + "-gt.zip"), info["annotations"]) as archive:
        with archive.open("groundtruth.txt") as stream:
            truth = np.loadtxt(stream, delimiter=",", ndmin=2)
    if truth.shape != (info["length"], 4):
        raise ValueError("Expected one VOT-LT rectangle per frame")
    missing = np.isnan(truth).all(axis=1)
    visible = np.isfinite(truth).all(axis=1) & (truth[:, 2:] > 0).all(axis=1)
    if not visible[0] or not (missing | visible).all():
        raise ValueError("Invalid rectangle or missing initial target")
    # Match tools/world_video/acceptance.py: truncate only the initial ROI.
    x, y, w, h = roi = truth[0].astype(int).tolist()
    if min(x, y) < 0 or min(w, h) < 5 or x + w > info["width"] or y + h > info["height"]:
        raise ValueError(f"Invalid initial ROI {roi}")
    return roi, [None if absent else row for row, absent in zip(truth.tolist(), missing)]


def frames(folder, info):
    spec = info["channels"]["color"]
    with checked(folder / (info["name"] + "-rgb.zip"), spec) as archive:
        keys = sorted(k for k in archive.namelist() if k.endswith(".jpg"))
        if len(keys) != info["length"]:
            raise ValueError("Frame count differs from list.json")
        for n, key in enumerate(keys, 1):
            if key != spec["pattern"] % n:
                raise ValueError(f"Unexpected frame name {key}")
            frame = cv2.imdecode(np.frombuffer(archive.read(key), np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (info["height"], info["width"]):
                raise ValueError(f"Invalid frame {key}")
            yield frame


class Score:
    def __init__(self):
        self.counts = dict(visible=0, hits=0, wrong=0, missing=0, false_boxes=0,
                           long_gaps=0, recovered=0, stable=0, window_hits=0)
        self.gap = 0
        self.window = None

    def update(self, truth, prediction):
        c = self.counts
        if truth is None:
            c["missing"] += 1
            c["false_boxes"] += prediction is not None
            self.gap += 1
            self.window = None
            return
        c["visible"] += 1
        overlap = iou(truth, prediction["box"]) if prediction else 0.0
        hit = overlap >= 0.5
        c["hits"] += hit
        c["wrong"] += prediction is not None and overlap < 0.1
        if self.gap >= 30:
            c["long_gaps"] += 1
            self.window = []
            self.stable = False
        self.gap = 0
        if self.window is not None and len(self.window) < 30:
            self.window.append(hit)
            c["window_hits"] += hit
            c["recovered"] += hit and sum(self.window) == 1
            if not self.stable and len(self.window) >= 5 and all(self.window[-5:]):
                c["stable"] += 1
                self.stable = True


def run(folder, info, modes=MODES, *, shared_search=False):
    if shared_search and tuple(modes) != MODES:
        raise ValueError("Shared search requires both modes in default order")
    roi, truth = labels(folder, info)
    active = ("hex64-lite",) if shared_search else modes
    trackers = {mode: LiteTracker(roi, mode) for mode in active}
    scores = {m: Score() for m in modes}
    paired = dict(added=0, removed=0, shared=0, changed=0) if len(trackers) == 2 else None
    for n, frame in enumerate(frames(folder, info)):
        out = {}
        for mode, tracker in trackers.items():
            obs = tracker.observe(frame)
            out[mode] = obs[0] if obs else None
        if not n:
            continue
        if shared_search:
            # A withheld V6.3 box is retained on that exact frame. Search state
            # never sees the verdict. Only independent runs can test that claim.
            out["hex63-lite"] = trackers["hex64-lite"].rejection or out["hex64-lite"]
        for mode, pred in out.items():
            scores[mode].update(truth[n], pred)
        if paired is not None:
            old, new = (out[m] for m in MODES)
            paired["added"] += old is None and new is not None
            paired["removed"] += old is not None and new is None
            if old and new:
                paired["shared"] += 1
                paired["changed"] += (old["box"], old["score"]) != (new["box"], new["score"])
    return dict(sequence=info["name"], frames=len(truth), roi=roi, shared_search=shared_search,
                scores={m: s.counts for m, s in scores.items()}, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("sequences", nargs="+")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--shared-search", action="store_true",
                        help="Compare boxes before and after the filter in one pass")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifest = json.loads((args.folder / "list.json").read_text(encoding="utf-8"))
    index = {s["name"]: s for s in manifest["sequences"]}
    for name in args.sequences:
        result = run(args.folder, index[name], args.modes, shared_search=args.shared_search)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
