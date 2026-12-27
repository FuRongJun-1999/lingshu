"""Run with each checkout on PYTHONPATH. Compare receipts and positions before timings."""

import hashlib
import json
import platform
from statistics import median
from time import perf_counter

from lingshu.world.scene_simulator import SceneSimulator


def scene(lanes, rotated, approaching):
    sim = SceneSimulator(size=80, seed=42)
    wall = {"half": (.5, .5, .5)}
    if rotated:
        wall["rot"] = ((.8, 0., .6), (0., 1., 0.), (-.6, 0., .8))
    for i in range(lanes):
        z = 4. + i * 6.
        a = sim.add_entity("mover", "wander", (5., 1.5, z), 0.)
        b = sim.add_entity("wall", "wander", (8., 1.5, z), 0.)
        sim.set_entity_collision_box(a, (.5, .5, .5))
        sim.set_entity_collision_box(b, wall, static=True)
        sim.set_command(a, "east", 5. if approaching else 1.)
        sim.set_command(b, "stay")
    return sim


def receipt(sim):
    # UUIDs are generated afresh. Keep every contact in its actual evaluation order.
    ids = {key: i for i, key in enumerate(sim.entities)}
    contacts = sim.collision_report()["contacts"]
    for row in contacts:
        row["i"], row["j"] = ids[row["i"]], ids[row["j"]]
    motion = [(e.pos, e.velocity) for e in sim.entities.values()]
    payload = json.dumps([contacts, motion], sort_keys=True, allow_nan=False).encode()
    return sum(row["hit"] for row in contacts), hashlib.sha256(payload).hexdigest()


def measure(lanes, rotated, approaching):
    times = []
    digests = set()
    for i in range(12):
        sim = scene(lanes, rotated, approaching)
        start = perf_counter()
        sim.step()
        elapsed = perf_counter() - start
        hits, digest = receipt(sim)
        assert hits == (lanes if approaching else 0)
        digests.add(digest)
        if i >= 2:
            times.append(elapsed * 1000)
    assert len(digests) == 1
    return {"median_ms": round(median(times), 4), "hits": hits, "sha256": digest}


if __name__ == "__main__":
    print(json.dumps({
        "python": platform.python_version(),
        "aabb_clear_24": measure(12, False, False),
        "aabb_contact_12": measure(6, False, True),
        "obb_clear_12": measure(6, True, False),
        "obb_contact_12": measure(6, True, True),
    }, indent=2))
