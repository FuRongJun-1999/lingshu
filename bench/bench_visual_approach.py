"""Time complete action loops and hash the externally visible action receipts."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--patrol", action="store_true", help="use a checkout supporting target_motion")
    args = parser.parse_args()
    if not 1 <= args.frames <= 120 or args.repeats < 1:
        parser.error("frames must be in 1..120 and repeats must be positive")
    sys.path.insert(0, str(args.checkout.resolve()))
    from lingshu.world_video.approach import run_approach

    params = {"target_motion": "patrol"} if args.patrol else {}
    cases = {"visible": [], "brief_gaps": [n for n in range(1, args.frames + 1) if n % 12 in (5, 6)],
             "lost_track": list(range(3, min(args.frames, 20) + 1))}
    report = {}
    for name, hidden in cases.items():
        durations, hashes = [], set()
        for i in range(args.repeats + 1):
            start = time.perf_counter()
            steps = run_approach("right", args.frames, hidden, **params)["steps"]
            elapsed = time.perf_counter() - start
            # Include all public fields in each frame. Hashing is outside the timed section.
            payload = json.dumps(steps, sort_keys=True, allow_nan=False).encode()
            hashes.add(hashlib.sha256(payload).hexdigest())
            if i:
                durations.append(elapsed * 1000)
        if len(hashes) != 1:
            raise RuntimeError(f"receipts changed across repetitions for {name}")
        report[name] = {"median_ms": round(statistics.median(durations), 2),
                        "runs_ms": [round(t, 2) for t in durations], "receipt_sha256": hashes.pop()}
    print(json.dumps({"frames_per_run": args.frames, "python": sys.version.split()[0], "cases": report}, indent=2))


if __name__ == "__main__":
    main()
