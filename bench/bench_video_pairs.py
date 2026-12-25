"""Time pairwise interaction reporting with each checkout on PYTHONPATH."""

import hashlib
import json
import random
from statistics import median
from time import thread_time_ns

from lingshu.world_video.engine import VideoWorld


def measure(side):
    rng = random.Random(6301)
    world = VideoWorld(side + 120, side + 120)
    objects = []
    for n in range(128):
        x, y = rng.randrange(side), rng.randrange(side)
        eid = f"T{n + 1:05}"
        objects.append(dict(id=eid, box=[x, y, rng.randrange(10, 120), rng.randrange(15, 120)],
                            depth=dict(ground_contact=rng.random(), relative_depth=rng.random()),
                            score=rng.random()))
        world.tracks[eid] = dict(path=[[1, x + 1, y + 2], [2, x, y]])
    times = []
    for _ in range(12):
        start = thread_time_ns()
        entries = world._pair_interactions(2, objects, [])
        times.append((thread_time_ns() - start) / 1e6)
    digest = hashlib.sha256(json.dumps(entries).encode()).hexdigest()
    return dict(side=side, interactions=len(entries), median_thread_ms=median(times[2:]), sha256=digest)


if __name__ == "__main__":
    for size in (180, 4096):
        print(json.dumps(measure(size)))
