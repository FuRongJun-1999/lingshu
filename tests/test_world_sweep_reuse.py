"""Compare sweep-local projection reuse with fresh geometry at every probe."""

import copy
import random

import pytest

from lingshu.world import physics as p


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
