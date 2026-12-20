"""Single-process CPU timing with reproducible inputs. Run once per checkout.

Set OPENBLAS_NUM_THREADS=1 and put the intended checkout on PYTHONPATH.
The first call is reported separately. Tracing memory never overlaps timing.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import tracemalloc

import cv2
import numpy as np

from bench.bench_photometric import _render, _directions, _turn, scenes, check_split
from bridges.recon_ext import native_view as native

CAPS = ((-179, 5, 23), (35, 68, 23), (0, -85, 10), (165, -15, 40))
MODES = ("refined", "frame", "cap", "single")


def digest(value):
    if isinstance(value, tuple):
        return list(map(digest, value))
    if isinstance(value, np.ndarray):
        raw = value.tobytes()
    else:
        raw = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def main(args):
    cv2.setNumThreads(1)
    head, training = native.load(args.projection)
    check_split(training, "confirm")
    rng = np.random.default_rng(6477)
    rays = _directions(512)
    inputs = []
    for cap, (row, img) in zip(CAPS, scenes(args.root, "confirm")):
        frame = cv2.resize(img, (512, 256), interpolation=cv2.INTER_AREA)
        query = _render(img, rays, _turn(rng))
        inputs.append((row["asset"], frame, query, cap))
    assert len(inputs) == len(CAPS)
    if args.memory:
        first, second, cap = inputs[0][1:]
        gc.collect()
        tracemalloc.start()
        report = []
        for i in range(3):
            tracemalloc.reset_peak()
            out = native.compare(first, second, head=head, cap=cap, refine=True)
            del out
            gc.collect()
            retained, peak = tracemalloc.get_traced_memory()
            report.append(dict(iteration=i, retained=retained, peak=peak))
        tracemalloc.stop()
        return report

    measurements = []
    for repeat in range(1 + args.rounds):
        for asset, first, second, cap in inputs:
            for mode in MODES:
                start = perf_counter_ns()
                if mode == "single":
                    out = native.describe(first)
                else:
                    out = native.compare(first, second, head=head, cap=cap if mode != "frame" else None,
                                         refine=mode == "refined")
                elapsed = (perf_counter_ns() - start) / 1.e6
                measurements.append(dict(asset=asset, iteration=repeat, mode=mode, ms=elapsed,
                                         checksum=digest(out), status=out[2]["status"] if mode != "single" else None))
                del out
    return dict(cold=measurements[0]["ms"], cases=[r for r in measurements if r["iteration"] > 0],
                numpy=np.__version__, python=sys.version.split()[0], opencv=cv2.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("projection", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100:
        parser.error("rounds must be between 1 and 100")
    print(json.dumps(main(args), allow_nan=False))
