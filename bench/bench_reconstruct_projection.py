"""Run unchanged before/after. Pin BLAS to one thread for comparable CPU timings."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import tempfile
import time
import tracemalloc

import numpy as np

from lingshu.world.reconstruct.verify import dense_cross_view_report


def run(folder, height, width, stride, masked, repeats, percentile=25.0):
    rng = np.random.default_rng(643)
    poses = {}
    for index in range(3):
        depth = rng.uniform(1, 5, (height, width)).astype(np.float32)
        confidence = rng.random(depth.shape, dtype=np.float32)
        extra = {"input_valid_mask": confidence > 0.4} if masked else {}
        np.savez(folder / f"{index}.npz", depth=depth, confidence=confidence, **extra)
        poses[f"{index}.jpg"] = {
            "source_index": index, "width": width, "height": height,
            "intrinsics": [[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]],
            "cam_from_world": [[1, 0, 0, -0.05 * index], [0, 1, 0, 0], [0, 0, 1, 0]],
        }

    def report():
        return dense_cross_view_report(poses, folder, confidence_percentile=percentile, stride=stride)

    expected = report()
    samples = []
    for _ in range(repeats):
        start = time.process_time_ns()
        actual = report()
        samples.append((time.process_time_ns() - start) / 1e6)
        if actual != expected:
            raise RuntimeError("inconsistent projection report")
    tracemalloc.start()
    try:
        report()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {"shape": [height, width], "stride": stride, "mask": masked, "percentile": percentile,
            "median_cpu_ms": round(statistics.median(samples), 3),
            "peak_traced_mib": round(peak / 2**20, 3),
            "report_sha256": hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(run(Path(tmp), 480, 640, 8, False, args.repeats, percentile=0.0)), flush=True)
        for case in ((480, 640, 8, False), (479, 641, 1, True), (720, 1280, 1, False)):
            print(json.dumps(run(Path(tmp), *case, args.repeats)), flush=True)
