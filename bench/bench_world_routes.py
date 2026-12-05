"""Time the same ordered goals and return route/mask hashes for a chosen checkout."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    checkout = args.checkout.resolve()
    sys.path.insert(0, str(checkout))
    from lingshu.world.recon.reconstruct import world_planner as planner

    if not Path(planner.__file__).resolve().is_relative_to(checkout):
        raise RuntimeError("planner was imported from a different checkout")
    rng = np.random.default_rng(51)
    occupancy = rng.random((48, 48, 48)) < .10
    grid = np.zeros((13, 7, 5), np.int8)
    divided = grid.copy()
    divided[6, :, :] = 1
    detour = divided.copy()
    detour[6, 4:, :] = 0
    bounds = ((0, 0, 0), (12, 6, 4))
    start = (1, 2, 2)
    ranked = [(x, 2, 2) for x in range(8, 13)] + [(4, 2, 2)]

    def route(scene, goals):
        if hasattr(planner, "plan_first_reachable_path"):
            result = planner.plan_first_reachable_path(scene, bounds, start, goals)
        else:
            for index, goal in enumerate(goals):
                result = planner.plan_3d_path(scene, bounds, start, goal)
                if result["ok"]:
                    result["goal_index"] = index
                    break
        assert result["ok"]
        return json.dumps([result["goal_index"], result["grid_path"]]).encode()

    cases = {"inflate": lambda: planner.inflate_obstacles(occupancy, 2).tobytes(),
             "clear": lambda: route(grid, ranked[:1]),
             "detour": lambda: route(detour, ranked[:1]),
             "partition": lambda: route(divided, ranked)}
    report = {}
    for name, run in cases.items():
        expected = run()
        samples = []
        for _ in range(args.repeats):
            start_time = perf_counter()
            value = run()
            samples.append((perf_counter() - start_time) * 1000)
            assert value == expected
        report[name] = {"ms": samples, "median_ms": median(samples),
                        "sha256": hashlib.sha256(expected).hexdigest()}
    print(json.dumps(report))


if __name__ == "__main__":
    main()
