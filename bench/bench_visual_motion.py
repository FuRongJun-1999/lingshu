"""Paired CPU time of simulated camera-to-action runs. No timing threshold in CI."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lingshu.world import motion
from lingshu.world_video.approach import run_approach


def _general_check(pos):
    """Generic coordinate validation used before the native-float path (ac77c6c4)."""
    if isinstance(pos, (str, bytes, bytearray)):
        return False
    try:
        values = list(pos)
        return (
            len(values) == 3
            and all(not isinstance(v, bool) and math.isfinite(float(v)) for v in values)
        )
    except (TypeError, ValueError, IndexError, OverflowError):
        return False


def measure(repeats):
    if repeats < 3:
        raise ValueError("at least three pairs required")
    checks = [("general", _general_check), ("current", motion._finite_pos)]
    times = {name: [] for name, _ in checks}
    digest = None
    for i in range(repeats + 1):
        for name, check in (checks if i % 2 else reversed(checks)):
            with patch.object(motion, "_finite_pos", check):
                start = time.thread_time_ns()
                runs = [run_approach(side, 24, hidden, target_motion="patrol", policy=policy)
                        for side in ("left", "right") for hidden in ((), (7,))
                        for policy in ("predictive", "intercept")]
                elapsed = time.thread_time_ns() - start
            data = json.dumps(runs, allow_nan=False, sort_keys=True).encode()
            current = hashlib.sha256(data).hexdigest()
            if digest is not None and digest != current:
                raise RuntimeError("camera or action trace changed")
            digest = current
            if i:  # discard one warm-up pair
                times[name].append(elapsed / 1e6)
    medians = {name: statistics.median(samples) for name, samples in times.items()}
    return {"frames_per_batch": 24 * len(runs), "trace_sha256": digest, "thread_ms": times,
            "median_thread_ms": medians, "speedup": medians["general"] / medians["current"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9)
    print(json.dumps(measure(parser.parse_args().repeats), indent=2))
