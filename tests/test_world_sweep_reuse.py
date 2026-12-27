"""Compare sweep and scene geometry reuse with freshly computed collisions."""

import copy
from itertools import combinations, permutations
import random

import pytest

from lingshu.world import physics as p
from lingshu.world.scene_simulator import SceneSimulator


ZERO = (0., 0., 0.)
TURN = ((.8, 0., .6), (0., 1., 0.), (-.6, 0., .8))
SKEW = ((1., .2, 0.), (0., 1., .3), (0., 0., 1.))


def _box(x, rot=None):
    return {"center": (x, 0., 0.), "half": (.5, .5, .5), "rot": rot}


def _compare_fresh(a, va, b, vb, steps):
    # Rebuild the two boxes and query static SAT at each point, including
    # both ends of the envelope and all 32 bisections, without reusing axes.
    def moved(t):
        return p._moved(a, va, t), p._moved(b, vb, t)

    result = p.sweep_obb(a, va, b, vb, 1., substeps=steps)
    if steps == 16:
        assert p._SweepBox(a, va).sweep(p._SweepBox(b, vb)) == result
    env = p.sweep_aabb(p._aabb_dict(*p._world_aabb(a)), va,
                       p._aabb_dict(*p._world_aabb(b)), vb, 1.)
    assert result["hit"] == env["hit"]
    if not env["hit"]:
        assert result["toi"] is result["envelope_toi"] is None
        return
    start = max(0., env["entry"])
    end = min(1., env["exit"] if env["exit"] is not None else 1.)
    assert result["envelope_toi"] == start
    lo = start
    for k in range(steps + 1):
        hi = start + (end - start) * k / steps
        if p.obb_overlap(*moved(hi)):
            break
        lo = hi
    else:
        assert not result["refined"]
        assert result["toi"] == start
        assert result["normal"] == env["normal"]
        return
    for _ in range(32):
        mid = (lo + hi) * .5
        if p.obb_overlap(*moved(mid)):
            hi = mid
        else:
            lo = mid
    axis, depth = p.obb_mtv(*moved(hi))
    assert result["refined"]
    assert (result["toi_lo"], result["toi_hi"], result["toi"]) == (lo, hi, hi)
    assert result["normal"] == tuple(-x for x in axis)
    assert result["depth"] == depth


@pytest.mark.parametrize("offset", [0., 1e8, 1e13])
@pytest.mark.parametrize("steps", [1, 7, 16])
def test_rotated_and_skew_boxes_match_fresh_projections_at_every_probe(offset, steps):
    rng = random.Random(7801)
    for rot in (None, TURN, SKEW):
        a, b = _box(offset, rot), _box(offset + 4., SKEW)
        vb = tuple(rng.uniform(-.8, .8) for _ in range(3))
        _compare_fresh(a, (vb[0] + 4., vb[1], vb[2]), b, vb, steps)
        _compare_fresh(a, ZERO, b, vb, steps)


def test_start_overlap_and_conservative_envelope_only():
    bars = p.collision_proxy_truth("bars_parallel")
    a = bars["a"]
    for key in ("b_crossed", "b_parallel"):
        _compare_fresh(a, ZERO, bars[key], ZERO, 16)
    assert p.sweep_obb(a, ZERO, bars["b_parallel"], ZERO, 1.)["refined"] is False
    assert p.sweep_obb(a, ZERO, bars["b_crossed"], ZERO, 1.)["refined"] is True


def test_each_sweep_prepares_axes_once_and_never_retains_a_mutable_box(monkeypatch):
    a, b = _box(0., TURN), _box(3., SKEW)
    original = copy.deepcopy((a, b))
    counts = []
    axes = p._sat_axes

    def counted(left, right):
        counts.append(True)
        return axes(left, right)

    monkeypatch.setattr(p, "_sat_axes", counted)
    first = p.sweep_obb(a, (4., 0., 0.), b, ZERO, 1., substeps=64)
    assert first["refined"] and len(counts) == 1
    assert (a, b) == original
    b["half"] = (.75, .5, .5)
    second = p.sweep_obb(a, (4., 0., 0.), b, ZERO, 1., substeps=64)
    assert first["toi"] > second["toi"] and len(counts) == 2
    b["rot"] = (ZERO, ZERO, ZERO)
    with pytest.raises(p.PhysicsError):
        p.sweep_obb(a, (4., 0., 0.), b, ZERO, 1.)


def test_free_flight_validates_each_box_once_and_ignores_stale_bounds(monkeypatch):
    a, b = _box(0.), _box(20.)
    a.update(lo=(-50., -50., -50.), hi=(50., 50., 50.))
    frames = []
    frame = p._box_frame

    def counted(box):
        frames.append(box)
        return frame(box)

    monkeypatch.setattr(p, "_box_frame", counted)
    assert not p.sweep_aabb(a, (4., 0., 0.), b, ZERO, 1.)["hit"]
    assert frames == [a, b]
    a["half"] = (1., -1., 1.)
    with pytest.raises(p.PhysicsError):
        p.sweep_aabb(a, (4., 0., 0.), b, ZERO, 1.)


@pytest.mark.parametrize("rot,stop", [(None, 5.), (TURN, 4.8)])
def test_later_pair_cannot_pull_mover_through_nearer_wall(rot, stop):
    # The rotated wall extends .5 * (.8 + .6) along x. Both walls are
    # within the original 10-unit step. Test all entity insertion orders.
    for order in permutations((2., 6., 10.)):
        sim = SceneSimulator(size=16, seed=42)
        ids = {}
        for x in order:
            eid = ids[x] = sim.add_entity("box", "wander", (x, 1.5, 4.), 0.)
            box = {"half": (.5, .5, .5), "rot": rot if x != 2. else None}
            sim.set_entity_collision_box(eid, box, static=x != 2.)
        sim.set_command(ids[2.], "east", 10.)
        sim.step()
        mover = sim.entities[ids[2.]]
        assert mover.pos == pytest.approx((stop, 1.5, 4.))
        assert mover.velocity == pytest.approx((stop - 2., 0., 0.))
        contacts = sim.collision_report()["contacts"]
        assert [(c["i"], c["j"]) for c in contacts] == list(combinations(ids.values(), 2))
        if order.index(6.) < order.index(10.):
            assert sum(c["hit"] for c in contacts) == 1


def test_free_flight_prepares_each_box_once_per_tick(monkeypatch):
    sim = SceneSimulator(size=48, seed=42)
    for x in range(4, 45, 4):
        eid = sim.add_entity("box", "wander", (x, 1.5, 4.), 0.)
        sim.set_entity_collision_box(eid, {"half": (.5,) * 3, "rot": TURN if x % 8 else None})
    original = p.obb_of
    centers = []

    def counted(**kwargs):
        box = original(**kwargs)
        centers.append(box["center"])
        return box

    monkeypatch.setattr(p, "obb_of", counted)
    for _ in range(2):
        before = [e.pos for e in sim.entities.values()]
        sim.set_command(eid, "east", 1.)
        sim.step()
        assert centers == before
        centers.clear()
        contacts = sim.collision_report()["contacts"]
        assert len(contacts) == len(before) * (len(before) - 1) // 2
        assert not any(c["hit"] for c in contacts)
