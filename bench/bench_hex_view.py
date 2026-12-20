"""Fit native view features on the training split, then measure unseen assets.

python -m bench.bench_hex_view DIR --split dev --details
python -m bench.bench_hex_view DIR --split test --save-head head.json
"""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from bench.bench_spherical import POSES, _angular_error, evaluate, scenes, sp, summary, views
from bridges.recon_ext import native_view
from lingshu.nn import hex_view


def _turns(rng):
    for _ in range(3):
        axes, triangular = np.linalg.qr(rng.normal(size=(3, 3)))
        axes = axes * np.sign(np.diag(triangular))[None, :]
        axes[:, 0] = axes[:, 0] * np.linalg.det(axes)
        yield axes


def _grid(rgb):
    return native_view.describe(np.asarray(Image.fromarray(rgb).resize((512, 256),
                                                                       Image.Resampling.BICUBIC)))


def training_examples(root, sources):
    rng = np.random.default_rng(813)
    for row, image in scenes(root, "train"):
        sources.append(row["sha256"])
        ref = _grid(image)
        for turn in _turns(rng):
            query = _grid(sp.rotate_erp(image, turn))
            yield native_view.training_pair(ref, query, turn)


def wrong_pairs(examples):
    # Shift correspondence labels a quarter turn, without changing any features.
    for ref, query, area in examples:
        wrong = np.roll(ref.reshape(16, 32, -1), 8, axis=1).reshape(ref.shape)
        yield wrong, query, area


def check_split(sources, split):
    with Path(__file__).with_name("cross_view_scenes.csv").open(encoding="utf-8") as stream:
        held = [row["sha256"] for row in csv.DictReader(stream) if row["split"] == split]
    native_view.check_split(sources, held)


def check_caps(root, split, head):
    from collections import Counter
    groups = {}
    for row, rgb in scenes(root, split):
        groups.setdefault(row["group"], []).append((row["asset"], rgb))
    records = []
    rays = sp.directions(256)
    for group in groups.values():
        for (name, rgb), (other, donor) in zip(group, group[1:] + group[:1]):
            reference, *queries = views(rgb)
            replacements = views(donor)[1:]
            for k, cap in enumerate([(-179, 5, 23), (35, 68, 23)]):
                lon, lat, radius = np.deg2rad(cap)
                axis = [np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)]
                zone = rays @ axis >= np.cos(radius)
                for case in ("clean", "occluded", "missing", "exposure"):
                    query = queries[k].copy()
                    if case == "occluded":
                        query[zone] = replacements[k][zone]
                    if case == "missing":
                        query[zone] = 0
                    if case == "exposure":
                        query = np.rint(.78 * query + 15).astype(np.uint8)
                    a, b, estimate, local = native_view.compare(reference, query, head=head, cap=cap)
                    full = sp.estimate_turn(a, b)
                    records.append(dict(asset=name, donor=other if case == "occluded" else None,
                                        case=case, region=local, full_turn=full["status"],
                                        background_error=_angular_error(estimate, POSES[k])))
    counts = {}
    for case in ("clean", "occluded", "missing", "exposure"):
        group = [r for r in records if r["case"] == case]
        counts[case] = dict(queries=len(group), full_turns=sum(r["full_turn"] == "candidate" for r in group),
                            local=Counter(r["region"]["status"] for r in group))
    return counts, records


def run(args):
    cv2.setNumThreads(1)
    models = {}
    if args.load_head:
        head, sources = native_view.load(args.load_head)
        check_split(sources, args.split)
    else:
        sources = []
        start = perf_counter()
        samples = list(training_examples(args.root, sources))
        check_split(sources, args.split)
        head = hex_view.fit(samples)
        elapsed = perf_counter() - start
        if args.save_head:
            native_view.save(args.save_head, head, sources)
        models["wrong"] = hex_view.fit(wrong_pairs(samples))
        del samples
    models["untrained"] = None
    models["learned"] = head
    report = dict(split=args.split, training_sources=len(sources), results={})
    if not args.load_head:
        report["training_seconds"] = elapsed
    for name, model in models.items():
        def encode(batch):
            features = [native_view.describe(x) for x in batch]
            return features if model is None else [model(f) for f in features]

        records = list(evaluate(args.root, args.split, encode))
        report["results"][name] = dict(summary=summary(records))
        if args.details:
            report["results"][name]["details"] = records
    if args.caps:
        counts, rows = check_caps(args.root, args.split, head)
        report["caps"] = dict(summary=counts)
        if args.details:
            report["caps"]["details"] = rows
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--caps", action="store_true", help="stress held-out local verification")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--save-head", type=Path)
    model.add_argument("--load-head", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args), allow_nan=False))


if __name__ == "__main__":
    main()
