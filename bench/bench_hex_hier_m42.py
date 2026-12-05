"""Measure the #73 whole-scene protocol or the current M4.2 crop protocol."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingshu.nn.hex_cnn import image_to_grid
from lingshu.nn.hex_hier import OBJ, HexHierNet, hier_report, make_scene_dataset, train_hier
from lingshu.nn.hex_text import make_multimodal_scene, spatial_detect
from lingshu.nn.hex_train import normalize_lattices

TRAIN_COUNT = 96
TEST_COUNT = 192
IMAGE_SIZE = 48
CROP_COLUMNS = 21
CONFIGS = {
    "stacked": {"stacked": True},
    "single": {"stacked": False},
    "stacked-asym": {"stacked": True, "conv2_mode": "asym"},
    "stacked-amp": {"stacked": True, "deep_norm": True, "amp_sep": True, "amp_log": True},
}


def lattices(images, columns):
    features = [image_to_grid(image, cells_across=columns)[0] / 255.0 for image in images]
    return normalize_lattices(np.stack(features))


def scene_batch(count, objects, seed):
    rng = np.random.default_rng(seed)
    images, records = zip(*(make_multimodal_scene(rng, IMAGE_SIZE, objects) for _ in range(count)))
    return lattices(images, CROP_COLUMNS), [record["labels"] for record in records]


def truth_crops(grids, labels):
    rows, cols = grids.shape[1:3]
    # The chosen lattice divides evenly into the same nine regions as spatial_detect.
    if rows % 3 or cols % 3:
        raise ValueError("crop benchmark requires equal 3×3 lattice partitions")
    height, width = rows // 3, cols // 3
    features, names = [], []
    for grid, truth in zip(grids, labels, strict=True):
        for item in truth:
            row, col = divmod(int(item["pos"][1:]), 3)
            features.append(grid[row * height:(row + 1) * height, col * width:(col + 1) * width])
            names.append(item["obj"])
    return np.stack(features), np.array(names)


def crop_scores(net, grids, labels):
    features, colors = net.l2_features(grids)
    predictions = np.asarray(OBJ)[net.l3_logits(features, colors).argmax(axis=1)]
    hits = int(np.count_nonzero(predictions == labels))
    return {"correct": hits, "total": len(labels), "accuracy": hits / len(labels)}


def scene_scores(net, grids, labels):
    exact = both = positions = false_positives = 0
    for expected, seen in zip(labels, spatial_detect(net, grids), strict=True):
        truth = Counter((row["pos"], row["obj"]) for row in expected)
        observed = Counter((row["pos"], row["obj"]) for row in seen)
        exact += truth == observed
        both += truth <= observed
        positions += {row["pos"] for row in expected} <= {row["pos"] for row in seen}
        false_positives += sum((observed - truth).values())
    return {"exact": exact, "both_found": both, "both_positions": positions, "total": len(labels),
            "false_positive_objects": false_positives, "exact_accuracy": exact / len(labels),
            "both_accuracy": both / len(labels)}


def fit(net, grids, labels):
    start = perf_counter()
    training = train_hier(net, grids, labels, steps=150, samples_per_step=20, lr=0.1, seed=7)
    return {"init_D": training["init_D"], "final_D": training["final_D"],
            "train_seconds": round(perf_counter() - start, 3)}


def whole_benchmark(net, seed):
    images, labels = make_scene_dataset(TRAIN_COUNT, IMAGE_SIZE, seed)
    held, held_labels = make_scene_dataset(TEST_COUNT, IMAGE_SIZE, 10_000 + seed)
    grids, held_grids = lattices(images, 16), lattices(held, 16)
    before = hier_report(net, grids, labels)
    held_before = hier_report(net, held_grids, held_labels)
    training = fit(net, grids, labels)
    return {"columns": 16, "test_seed": 10_000 + seed, "before": before, "held_out_before": held_before,
            **training, "after": hier_report(net, grids, labels),
            "held_out_after": hier_report(net, held_grids, held_labels)}


def crop_benchmark(net, seed):
    train, train_obj = truth_crops(*scene_batch(TRAIN_COUNT, 1, seed))
    shapes, colors = zip(*(name.split("|") for name in train_obj))
    labels = {"obj": train_obj, "shape": np.array(shapes), "color": np.array(colors)}
    held, held_obj = truth_crops(*scene_batch(TEST_COUNT, 1, 10_000 + seed))
    pairs, pair_truth = scene_batch(TEST_COUNT, 2, 20_000 + seed)
    pair_crops, pair_labels = truth_crops(pairs, pair_truth)
    before = crop_scores(net, held, held_obj)
    training = fit(net, train, labels)
    return {"columns": CROP_COLUMNS, "crop_shape": list(train.shape[1:]), "test_seed": 10_000 + seed,
            "pair_seed": 20_000 + seed, **training, "held_out_before": before,
            "train_crop": crop_scores(net, train, train_obj),
            "held_out_crop": crop_scores(net, held, held_obj),
            "held_out_pair_crop": crop_scores(net, pair_crops, pair_labels),
            "held_out_pair_scene": scene_scores(net, pairs, pair_truth)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("whole", "crop"), default="crop")
    parser.add_argument("--config", choices=tuple(CONFIGS), default="stacked")
    parser.add_argument("--data-seed", type=int, default=7)
    parser.add_argument("--model-seed", type=int, default=7)
    args = parser.parse_args()
    if args.data_seed < 0 or args.model_seed < 0:
        parser.error("seeds must be non-negative")
    options = CONFIGS[args.config]
    net = HexHierNet(seed=args.model_seed, **options)
    benchmark = whole_benchmark if args.protocol == "whole" else crop_benchmark
    result = {"schema": 1, "protocol": args.protocol, "config": args.config, "options": options,
              "data_seed": args.data_seed, "model_seed": args.model_seed,
              "train_count": TRAIN_COUNT, "test_count": TEST_COUNT, "image_size": IMAGE_SIZE,
              "numpy": np.__version__, "python": sys.version.split()[0],
              **benchmark(net, args.data_seed)}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
