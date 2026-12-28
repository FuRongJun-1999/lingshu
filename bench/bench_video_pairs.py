"""Time interaction reporting and anonymous tracking with each checkout on PYTHONPATH."""

import hashlib
import json
import random
from statistics import median
from time import thread_time_ns

from lingshu.world_video.engine import VideoWorld
from lingshu.world_video.geometry import center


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


def measure_association(side, gap):
    rng = random.Random(643)
    tracks = {}
    detections = []
    for i in range(128):
        box = [rng.randrange(side), rng.randrange(side), rng.randrange(10, 120), rng.randrange(10, 120)]
        x, y = center(box)
        tracks[f"T{i + 1:05}"] = dict(label="person", box=box, forecast=[x + 1, y + 2],
                                     path=[[1, x - 1, y - 2], [2, x, y]])
        moved = [box[0] + gap, box[1] + 2 * gap, *box[2:]]
        detections.append(dict(label="person", box=moved, score=1.0))
    rng.shuffle(detections)
    times = []
    for repeat in range(12):
        # Association may create new tracks. Each run starts with the same snapshot.
        state = dict(tracks=tracks.copy(), next_id=len(tracks) + 1)
        replay = VideoWorld(side + 120, side + 120, state=state)
        start = thread_time_ns()
        result = replay.associate(2 + gap, detections)
        times.append((thread_time_ns() - start) / 1e6)
        if repeat == 0:
            expected = result
        elif result != expected:
            raise RuntimeError("inconsistent association receipts")
    digest = hashlib.sha256(json.dumps(expected).encode()).hexdigest()
    return dict(side=side, gap=gap, detections=len(detections), median_thread_ms=median(times[2:]), sha256=digest)


if __name__ == "__main__":
    for size in (180, 4096):
        print(json.dumps(measure(size)))
        print(json.dumps(measure_association(size, 1)))
    print(json.dumps(measure_association(4096, 4)))
