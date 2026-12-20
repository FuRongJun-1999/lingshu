"""Compare spherical grids with identical pairs, gallery, and matching budget.

No downloads. Default: native ring statistics. External modes need a trusted
separate installation. See docs/spherical.md for data and scoring conventions.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from bridges.recon_ext import panorama
from bench.bench_cross_view import scenes
from lingshu.world.recon import spherical as sp


def _pose(yaw, pitch, roll):
    def turn(axis, degree):
        return cv2.Rodrigues(np.eye(3)[axis] * np.deg2rad(degree))[0]
    return turn(2, yaw) @ turn(1, pitch) @ turn(0, roll)


POSES = [_pose(37, -26, 19), _pose(151, 58, -33)]


def views(rgb):
    def resize(x):
        return np.asarray(Image.fromarray(x).resize((512, 256), Image.Resampling.BICUBIC))
    return [resize(rgb)] + [resize(sp.rotate_erp(rgb, r)) for r in POSES]


def _pooled(grid):
    vector = (sp.area_weights()[..., None] * grid).sum(axis=(0, 1))
    return vector / max(np.linalg.norm(vector), 1e-12)


def _angular_error(result, truth):
    if result["rotation"] is None:
        return None
    relative = np.asarray(result["rotation"]) @ truth.T
    return float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1.) / 2, -1., 1.))))


def evaluate(root, split, encoder):
    # No angles or asset identifiers cross the encoder boundary.
    records = []
    for row, rgb in scenes(root, split):
        batch = views(rgb)
        start = perf_counter()
        ref, first, second = encoder(batch)
        elapsed = perf_counter() - start
        records.append((row, ref, [first, second], elapsed))
    gallery = np.stack([_pooled(r[1]) for r in records])
    for i, (row, ref, queries, elapsed) in enumerate(records):
        for k, (query, pose) in enumerate(zip(queries, POSES)):
            start = perf_counter()
            matches = gallery @ _pooled(query)
            order = np.argsort(-matches, kind="stable")
            unique = bool(matches[order[0]] > matches[order[1]] + 1e-7)
            estimated = sp.estimate_turn(ref, query)
            match_ms = (perf_counter() - start) * 1000
            # Hard negative: most similar *different* asset under this encoder.
            wrong = next(int(j) for j in order if j != i)
            false_pair = sp.estimate_turn(records[wrong][1], query)
            scores = sp.score(ref, query, pose)
            yield dict(asset=row["asset"], group=row["group"], turn=k, scores=scores,
                       source_top1=bool(unique and order[0] == i), gallery=len(gallery),
                       distractor=records[wrong][0]["asset"], false_turn=false_pair["status"] == "candidate",
                       turn_error=_angular_error(estimated, pose), deferred=estimated["reason"],
                       encode_batch_ms=1000 * elapsed, match_ms=match_ms)


def summary(records):
    def median(values):
        return None if not values else float(np.median(values))
    def avg(values):
        return float(np.mean(values))

    results = dict(queries=len(records), sources=len({row["asset"] for row in records}),
                   source_top1=sum(row["source_top1"] for row in records),
                   false_turns=sum(row["false_turn"] for row in records),
                   median_batch_ms=median([row["encode_batch_ms"] for row in records]),
                   median_match_ms=median([row["match_ms"] for row in records]))
    errors = [row["turn_error"] for row in records if row["turn_error"] is not None]
    results.update(turns=len(errors), turns_within_5=sum(e <= 5 for e in errors),
                   median_turn_error_deg=median(errors))
    for key in ("all_rays", "polar", "seam"):
        samples = [row["scores"][key] for row in records]
        results[key] = dict(median_deg=median([v["median_deg"] for v in samples
                                               if v["median_deg"] is not None]),
                            mean_coverage=avg([v["coverage"] for v in samples]),
                            mean_within_15=avg([v["within_15"] for v in samples]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--interpreter", type=Path)
    parser.add_argument("--upstream", type=Path)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", type=Path)
    weights.add_argument("--dino-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if any((args.interpreter, args.upstream, args.device, args.checkpoint, args.dino_dir)):
        if not (args.interpreter and args.upstream and (args.checkpoint or args.dino_dir)):
            parser.error("external modes require --interpreter, --upstream and a local model")
        name = "360-jepa-c-dinov3-l" if args.checkpoint else "dinov3-l"

        def encoder(batch):
            return panorama.encode(batch, interpreter=args.interpreter, upstream=args.upstream,
                                   checkpoint=args.checkpoint, dino_dir=args.dino_dir,
                                   device=args.device or "cpu")
    else:
        name = "rings"

        def encoder(batch):
            return [sp.ring_features(img) for img in batch]

    rows = list(evaluate(args.root, args.split, encoder))
    data = dict(encoder=name, split=args.split, summary=summary(rows))
    if args.details:
        data["details"] = rows
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
