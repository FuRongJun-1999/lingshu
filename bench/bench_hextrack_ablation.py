"""Ablate V6.5 search feedback or prototype updates on one official sequence.

Run each variant in its own process. Patches are scoped to this replay only.
No ground truth reaches the tracker. Confirmation counts are a subset of
the ordinary scores, not extra hits or errors.
"""

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import cv2

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.bench_hextrack_vot import Score, frames, labels
from lingshu.world_video.geometry import iou
from lingshu.world_video.hextrack import LiteTracker, _recovery


def replay(folder, info, variant):
    roi, truth = labels(folder, info)
    tracker = LiteTracker(roi, "hex65-lite")
    score = Score()
    confirmed = dict(frames=0, hits=0, wrong=0, false_boxes=0)
    # Retain the confirmed output and visibility bookkeeping. Suppress only
    # the reset of the two search arms and their controller histories.
    guard = (patch.object(_recovery, "_recenter", lambda *args: None)
             if variant == "no-writeback" else nullcontext())
    with guard:
        for n, frame in enumerate(frames(folder, info)):
            if n and variant == "seed-only":
                tracker.recovery.prototype = tracker.obj.a.memory_net.v[0].copy()
            obs = tracker.observe(frame)
            if not n:
                continue
            pred = obs[0] if obs else None
            score.update(truth[n], pred)
            if pred and "relocalization" in pred:
                confirmed["frames"] += 1
                if truth[n] is None:
                    confirmed["false_boxes"] += 1
                else:
                    overlap = iou(truth[n], pred["box"])
                    confirmed["hits"] += overlap >= .5
                    confirmed["wrong"] += overlap < .1
    return dict(sequence=info["name"], variant=variant, scores=score.counts, confirmed=confirmed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("sequence")
    parser.add_argument("variant", choices=("full", "no-writeback", "seed-only"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifest = json.loads((args.folder / "list.json").read_text(encoding="utf-8"))
    index = {s["name"]: s for s in manifest["sequences"]}
    print(json.dumps(replay(args.folder, index[args.sequence], args.variant)))


if __name__ == "__main__":
    main()
