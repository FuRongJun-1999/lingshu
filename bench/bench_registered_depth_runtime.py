"""Synthetic paired CPU and allocation checks for registered depth.

Run with and without --root /path/to/baseline using the same --seed.
Compare output digests first. Timings exclude PNG encoding and hashing the
benchmark results. Peak values include the result but exclude native PIL memory.
"""

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import time
import timeit
import tracemalloc
from pathlib import Path

import numpy as np
from PIL import Image


def measure(case, operation):
    result = operation()
    if isinstance(result, tuple):
        depth, digest = result
        fingerprint = hashlib.sha256(depth).hexdigest()
        del depth
    else:
        fingerprint = hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
        digest = None
    del result
    runs = timeit.repeat(operation, timer=time.process_time, number=1, repeat=5)
    tracemalloc.start()
    try:
        operation()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(json.dumps(dict(case=case, median_cpu_ms=round(1000 * statistics.median(runs), 3),
                          peak_bytes=peak, result_sha256=fingerprint, png_sha256=digest)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--seed", type=int, default=6301)
    args = parser.parse_args()
    if not (args.root / "lingshu" / "world_video" / "registered_depth.py").is_file():
        parser.error("--root must name a Lingshu checkout")
    sys.path.insert(0, str(args.root.resolve()))
    from lingshu.world_video.registered_depth import measure_surfaces, read_depth_png

    rng = np.random.default_rng(args.seed)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "depth.png"
        for w, h in ((640, 480), (1920, 1080), (3840, 2160)):
            codes = rng.integers(4900, 5100, (h, w), dtype=np.uint16)
            Image.fromarray(codes).save(path, compress_level=1)
            del codes
            measure(f"png-{w}x{h}", lambda: read_depth_png(path, w, h, 5000))
    w, h = 1920, 1080
    depth = rng.uniform(0.99, 1.01, (h, w)).astype(np.float32)
    for count in (2, 32, 128):
        for label, limits in (("spread", (w - 200, h - 200)), ("crowded", (220, 200))):
            positions = rng.integers(0, limits, (count, 2)).tolist()
            boxes = [[x, y, 200, 200] for x, y in positions]
            measure(f"{label}-{count}", lambda: measure_surfaces(depth, boxes, w, h))


if __name__ == "__main__":
    main()
