"""Score rectangles from one completed target session against VOT short-term RLE masks."""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lingshu.world_video.geometry import iou
from lingshu.world_video.session import analyze, connect, file_hash, session_info


def decode_mask(line):
    if not line.startswith("m"):
        raise ValueError("expected a VOT mask record")
    x, y, w, h, *runs = map(int, line[1:].split(","))
    if min(w, h) < 0 or not runs or min(runs) < 0 or sum(runs) != w * h:
        raise ValueError("mask runs must cover its bounding region")
    mask = np.repeat(np.arange(len(runs), dtype=np.uint8) % 2, runs).reshape(h, w)
    yy, xx = np.nonzero(mask)
    bounds = [x + int(xx.min()), y + int(yy.min()), int(np.ptp(xx)) + 1, int(np.ptp(yy)) + 1] if xx.size else None
    return (x, y), mask, bounds


def score_masks(truth, db):
    meta = session_info(db)
    if meta["mode"] != "target" or not meta["complete"]:
        raise ValueError("expected a complete target session")
    counts = dict(visible=0, observed=0, absent=0, false_positives=0, box_hits=0, mask_hits=0)
    frames = 0
    with truth.open(encoding="utf-8") as labels, closing(connect(db, True)) as con:
        for n, ((index, record), line) in enumerate(zip(con.execute("SELECT n, record FROM frames ORDER BY n"), labels, strict=True)):
            if n != index:
                raise ValueError("session frame numbers must match annotation rows")
            frames += 1
            (x, y), mask, bounds = decode_mask(line.strip())
            if n == 0:
                if meta["roi"] != bounds or bounds is None:
                    raise ValueError("initial ROI must be the first visible mask's bounding box")
                continue
            obj = next((o for o in json.loads(record)["objects"] if o["id"] == "T00001"), None)
            if bounds is None:
                counts["absent"] += 1
                counts["false_positives"] += int(obj is not None)
                continue
            counts["visible"] += 1
            if obj is None:
                continue
            counts["observed"] += 1
            box = obj["box"]
            counts["box_hits"] += int(iou(box, bounds) >= 0.5)
            bx, by, bw, bh = box
            height, width = mask.shape
            x0, y0 = max(0, bx - x), max(0, by - y)
            x1, y1 = min(width, bx + bw - x), min(height, by + bh - y)
            intersection = int(mask[y0:y1, x0:x1].sum()) if x1 > x0 and y1 > y0 else 0
            union = bw * bh + int(mask.sum()) - intersection
            counts["mask_hits"] += int(2 * intersection >= union)
    if frames != meta["last_frame"] + 1:
        raise ValueError("annotation count does not match the completed session")
    return {**counts, "source_sha256": meta["sha256"], "annotation_sha256": file_hash(truth)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("db", type=Path)
    parser.add_argument("--video", type=Path, help="Analyze this video using the first mask's visible bounding box")
    parser.add_argument("--tracker", choices=("vittrack", "nanotrack-v3"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.video:
        with args.truth.open(encoding="utf-8") as labels:
            _, _, roi = decode_mask(labels.readline().strip())
        if roi is None:
            parser.error("expected a visible target in the first frame")
        analyze(args.video, args.db, "target", roi, tracker=args.tracker)
    elif args.tracker:
        parser.error("--tracker requires --video")
    args.out.write_text(json.dumps(score_masks(args.truth, args.db), indent=2), encoding="utf-8")
