"""Time both sparse stereo modes on fixed local inputs with no image I/O in the timer.

Use the same script in both checkouts with OPENBLAS_NUM_THREADS=1.
Run --memory separately to keep allocation tracing out of timings.
"""
import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import tracemalloc

import numpy as np
import PIL

from bench.bench_rectified import _extra
from bench.bench_rectified_order import _sources
from lingshu.world.recon.cross_view import match_rectified


def _inputs(eth, mobile, lamps, extra=None):
    for split, root, limit, names in (
        ("eth", eth, 192, ("facade_1s", "forest_1s", "electro_1l", "playground_2s",
                           "terrace_1s", "terrains_2l")),
        ("mobile", mobile, 256, ("chess1", "curule2", "ladder1", "pendulum1", "skiboots3")),
        ("lamps", lamps, 192, ("Baby1", "Bowling1", "Cloth4", "Rocks2", "Wood2")),
    ):
        read, _ = _sources(root, split)
        for i, name in enumerate(names):
            condition = ("exp0", "same", "exp1", "lamp2", "lamp3")[i] if split == "lamps" else "same"
            left, targets = read(name)
            yield split, name, condition, limit, left, targets[condition]
    if extra is not None:
        for condition in ("extra", "exposure", "lighting"):
            images, _ = _extra(extra, condition)
            for name, (left, right) in images.items():
                yield "2014", name, condition, 192, left, right


def _run(inputs, rounds, memory):
    records = []
    for iteration in range(1 + rounds):
        for split, name, condition, limit, left, right in inputs:
            for ranked in (False, True):
                if memory:
                    gc.collect()
                    tracemalloc.start()
                start = perf_counter_ns()
                row = match_rectified(left, right, max_disparity=limit, ranked=ranked)
                elapsed = (perf_counter_ns() - start) / 1.e6
                if memory:
                    _, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                result = dict(split=split, asset=name, condition=condition, ranked=ranked,
                              iteration=iteration, size=row["image_size"], status=row["status"],
                              reason=row["reason"], pairs=len(row["pairs"]), limit=limit)
                data = json.dumps(row, sort_keys=True, allow_nan=False).encode()
                result["checksum"] = sha256(data).hexdigest()
                if memory:
                    result["peak_bytes"] = peak
                else:
                    result["ms"] = elapsed
                records.append(result)
                del row
    return dict(python=sys.version.split()[0], numpy=np.__version__, pillow=PIL.__version__,
                initial=records[0], cases=[r for r in records if r["iteration"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("eth", "mobile", "lamps"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--extra", type=Path, help="also run all three additional 2014 conditions")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100:
        parser.error("rounds must be between 1 and 100")
    pairs = list(_inputs(args.eth, args.mobile, args.lamps, args.extra))
    print(json.dumps(_run(pairs, args.rounds, args.memory), allow_nan=False))
