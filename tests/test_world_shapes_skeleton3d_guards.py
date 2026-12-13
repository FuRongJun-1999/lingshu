"""Input validation, shape round trips, and skeleton parent-chain invariants."""
from copy import deepcopy
import json
import math

import pytest

from lingshu.world import shapes
from lingshu.world.skeleton3d import Joint, Skeleton3D, fit_camera


ORIGIN = (0, 0, 0)
PART = {"kind": "cone", "size": (1, 2, 3)}
POINTS = [(-1, 0, 0), (1, 0, 0)]
BAD_NUMBERS = [
    None, True, False, "0.25", b"0.25", bytearray(b"0.25"),
    math.nan, math.inf, -math.inf,
    pytest.param(10**400, id="overflow"),
    pytest.param(-10**400, id="negative-overflow"),
]
BAD_VECTORS = [
    "123", b"123", bytearray(b"123"), {1: 0, 2: 0, 3: 0},
    "", False, 0, (), [], (1, 2), (1, 2, 3, 4), (1, 2, None),
    (True, 0, 0), (0, False, 0), (True, 128, 128),
    ("1", "2", "3"), (1, b"2", 3), (1, 2, bytearray(b"3")),
    (math.nan, 0, 0), (math.inf, 0, 0), (1, 2, -math.inf),
    (10**400, 0, 0), (-10**400, 0, 0),
]


@pytest.mark.parametrize("seg,top", [(3, 0), (16, 0.5), (512, math.nextafter(1.0, 0.0))])
def test_normalize_part_boundaries_and_color_rounding(seg, top):
    part = dict(PART, pos=[1, -2, 3], rot=[0, -0.25, 1], color=[-2, 127.6, 300], seg=seg, top=top)
    normalized = shapes.normalize_part(part)
    assert normalized == {
        "kind": "cone", "pos": (1.0, -2.0, 3.0), "size": (1.0, 2.0, 3.0),
        "rot": (0.0, -0.25, 1.0), "color": (0, 128, 255), "seg": seg, "top": top,
    }
    assert type(normalized["seg"]) is int
    assert type(normalized["top"]) is float
    assert all(type(c) is int for c in normalized["color"])
    assert part["color"] == [-2, 127.6, 300]


def test_none_rotation_is_optional_but_other_vectors_require_components():
    assert shapes._finite3(None) is None
    defaults = shapes.normalize_part(PART)
    assert defaults == {**PART, "pos": ORIGIN, "color": (170, 170, 175)}
    assert shapes.normalize_part(dict(PART, rot=None)) == defaults
    assert shapes.normalize_part(dict(PART, rot=ORIGIN))["rot"] == ORIGIN
    for field in ("pos", "size", "color"):
        with pytest.raises(ValueError, match=field):
            shapes.normalize_part({**PART, field: None})


@pytest.mark.parametrize("bad", BAD_VECTORS)
def test_part_vectors_reject_coercion_overflow_and_wrong_length(bad):
    assert shapes._finite3(bad) is None
    for field in ("pos", "size", "rot", "color"):
        with pytest.raises(ValueError, match=field):
            shapes.normalize_part({**PART, field: bad})


@pytest.mark.parametrize("seg", [None, True, False, 16.5, 16.0, "16", 2, 513, math.inf, 10**400])
def test_part_rejects_invalid_segments(seg):
    with pytest.raises(ValueError, match="seg"):
        shapes.normalize_part(dict(PART, seg=seg))


@pytest.mark.parametrize("top", [*BAD_NUMBERS, -0.1, 1.0])
def test_part_rejects_invalid_top(top):
    with pytest.raises(ValueError, match="top"):
        shapes.normalize_part(dict(PART, top=top))


@pytest.fixture
def isolated_registry(monkeypatch):
    for name in ("SHAPE_LIBRARY", "_SHAPE_SOURCES", "_SHAPE_ORIGINS"):
        monkeypatch.setattr(shapes, name, {})


def test_registry_roundtrip_preserves_normalized_anchor_part(isolated_registry, tmp_path):
    part = dict(PART, pos=[1, -2, 3], rot=[0, 0.25, 0], color=[1, 2.6, 300], seg=16, top=0.3)
    expected = shapes.normalize_part(part)
    assert shapes.register_shape("sample", [part], recenter=False) == 1
    assert shapes.get_shape("sample") == [expected]
    path = tmp_path / "shapes.json"
    assert shapes.dump_shapes(path, source="roundtrip") == 1
    shapes.SHAPE_LIBRARY.clear()
    assert shapes.load_shapes(path) == (1, 1)
    assert shapes.get_shape("sample") == [expected]
    assert shapes.shape_origin("sample") == "anchor"
    assert shapes.shape_sources()["sample"] == "roundtrip"


def test_rejected_registration_and_load_leave_registry_unchanged(isolated_registry, tmp_path):
    shapes.register_shape("sample", [PART], source="original")
    before = shapes.get_shape("sample")
    bad = dict(PART, color=[True, 2, 3])
    with pytest.raises(ValueError, match="color"):
        shapes.register_shape("sample", [PART, bad])
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({
        "schema": shapes.SHAPES_SCHEMA, "pos_origin": "anchor",
        "shapes": {"new": [PART], "sample": [bad]},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="color"):
        shapes.load_shapes(path)
    assert shapes.SHAPE_LIBRARY == {"sample": before}
    assert shapes.shape_sources() == {"sample": "original"}
    assert shapes.shape_origin("sample") == "bbox_center"


@pytest.mark.parametrize("margin", [0.0, 0.08, 0.49, math.nextafter(0.5, 0.0)])
def test_fit_camera_consumes_generator_once_and_respects_margin(margin):
    cam = fit_camera(iter(POINTS), 400, 240, azimuth_deg=0, elevation_deg=0,
                     fov_deg=60, margin_frac=margin, iters=1)
    assert cam.fov_deg == 60.0
    left, right = sorted(cam.project(p, 400, 240) for p in POINTS)
    assert left == pytest.approx((400 * margin, 120))
    assert right == pytest.approx((400 * (1 - margin), 120))


@pytest.mark.parametrize("fov", [0.1, math.nextafter(180.0, 0.0)])
def test_camera_accepts_smallest_screen_and_signed_angles(fov):
    cam = fit_camera([ORIGIN], 1, 1, azimuth_deg=-450, elevation_deg=-23, fov_deg=fov)
    assert cam.fov_deg == fov
    assert cam.cx < 0 and cam.cy < 0
    assert cam.project(ORIGIN, 1, 1) == pytest.approx((0.5, 0.5))


def test_camera_midpoint_does_not_overflow_for_large_finite_offset():
    point = (1e308, 0, 0)
    cam = fit_camera([point], 400, 240, azimuth_deg=0, elevation_deg=0)
    assert cam.cx == point[0]
    assert cam.project(point, 400, 240) == pytest.approx((200, 120))


@pytest.mark.parametrize("points,kwargs", [
    ([ORIGIN], {"fov_deg": math.nextafter(0.0, 1.0)}),
    ([ORIGIN], {"fov_deg": 1e-307}),
    ([(-1e308, 0, 0), (1e308, 0, 0)], {}),
    ([(-1e306, 0, 0), (1e306, 0, 0)], {}),
])
def test_camera_rejects_unrepresentable_focal_length_distance_or_projection(points, kwargs):
    with pytest.raises(ValueError):
        fit_camera(points, 400, 240, **kwargs)


@pytest.mark.parametrize("field", ["screen_w", "screen_h", "iters"])
@pytest.mark.parametrize("bad", [0, -1, 400.0, 1.5, "400", *BAD_NUMBERS])
def test_camera_requires_positive_integers(field, bad):
    args = {"screen_w": 400, "screen_h": 240, "iters": 2}
    args[field] = bad
    with pytest.raises(ValueError, match=field):
        fit_camera(POINTS, **args)


@pytest.mark.parametrize("field", ["azimuth_deg", "elevation_deg", "fov_deg", "margin_frac"])
@pytest.mark.parametrize("bad", BAD_NUMBERS)
def test_camera_requires_finite_numbers(field, bad):
    with pytest.raises(ValueError, match=field):
        fit_camera(POINTS, 400, 240, **{field: bad})


@pytest.mark.parametrize("margin", [-0.1, 0.5, 0.6])
def test_camera_rejects_margins_before_scaling(margin):
    with pytest.raises(ValueError, match="margin_frac"):
        fit_camera(POINTS, 400, 240, margin_frac=margin)


@pytest.mark.parametrize("fov", [-10.0, 0.0, 180.0, 200.0])
def test_camera_rejects_out_of_range_field_of_view(fov):
    with pytest.raises(ValueError, match="fov_deg"):
        fit_camera(POINTS, 400, 240, fov_deg=fov)


@pytest.mark.parametrize("points", [
    None, 1, [], iter(()), "123", b"123", bytearray(b"123"), {ORIGIN: 1},
])
def test_camera_requires_nonempty_point_iterable(points):
    with pytest.raises(ValueError):
        fit_camera(points, 400, 240)


@pytest.mark.parametrize("bad", [None, *BAD_VECTORS])
def test_camera_validates_every_point(bad):
    with pytest.raises(ValueError, match="point"):
        fit_camera([ORIGIN, bad], 400, 240)


def test_joint_and_center_normalize_numeric_inputs_and_allow_zero_radius():
    joint = Joint("child", [1, 2, 3], parent="root", rot=[0, 1, 0], radius=0)
    sk = Skeleton3D(center=[4, 5, 6])
    assert joint.pos == (1.0, 2.0, 3.0)
    assert joint.rot == (0.0, 1.0, 0.0)
    assert sk.center == (4.0, 5.0, 6.0)
    assert all(isinstance(x, float) for x in (*joint.pos, *joint.rot, *sk.center, joint.radius))
    assert joint.radius == 0.0


@pytest.mark.parametrize("bad", [None, *BAD_VECTORS])
def test_skeleton_rejects_invalid_vectors(bad):
    with pytest.raises(ValueError, match="center"):
        Skeleton3D(center=bad)
    with pytest.raises(ValueError, match="pos"):
        Joint("root", bad)
    with pytest.raises(ValueError, match="rot"):
        Joint("root", ORIGIN, rot=bad)


@pytest.mark.parametrize("bad", [-0.01, *BAD_NUMBERS])
def test_joint_rejects_invalid_radius(bad):
    with pytest.raises(ValueError, match="radius"):
        Joint("root", ORIGIN, radius=bad)


@pytest.mark.parametrize("bad", [None, "", True, 1, b"a", []])
def test_joint_requires_nonempty_string_names(bad):
    sk = Skeleton3D()
    with pytest.raises(ValueError, match="name"):
        Joint(bad, ORIGIN)
    with pytest.raises(ValueError, match="name"):
        sk.add_joint(bad, ORIGIN)
    if bad is not None:
        with pytest.raises(ValueError, match="parent"):
            Joint("a", ORIGIN, parent=bad)
        with pytest.raises(ValueError, match="parent"):
            sk.add_joint("a", ORIGIN, parent=bad)
    assert sk.joints == {}


@pytest.fixture
def chain():
    sk = Skeleton3D(center=(1, 2, 5))
    sk.add_joint("a", ORIGIN, rot=(0, 0, math.pi / 2), radius=0.0)
    sk.add_joint("b", (1, 0, 0), parent="a")
    sk.add_joint("c", (0, 2, 0), parent="b")
    return sk


def test_valid_reparenting_updates_world_positions_and_framing(chain):
    memo = {}
    assert chain.world_pos("c", memo) == pytest.approx((-1, 3, 5))
    assert memo["b"] == pytest.approx((1, 3, 5))
    assert chain.add_joint("c", (0, 2, 0), parent="a", radius=0) is chain
    assert chain.world_pos("c") == pytest.approx((-1, 2, 5))
    cam = chain.frame_camera(400, 240, margin_frac=0.08)
    for name in chain.joints:
        x, y = cam.project(chain.world_pos(name), 400, 240)
        assert 0 < x < 400 and 0 < y < 240


def test_first_joint_cannot_be_its_own_parent():
    sk = Skeleton3D()
    with pytest.raises(ValueError, match="cycle"):
        sk.add_joint("a", ORIGIN, parent="a")
    assert sk.joints == {}


def test_memoized_parent_keeps_rotation_order_without_recomputing_ancestors(chain):
    chain.joints["b"].rot = (math.pi / 2, 0, 0)
    memo = {"b": chain.world_pos("b")}
    # The child's +Y offset rotates to +Z before the root rotates around Z.
    assert chain.world_pos("c", memo) == pytest.approx((1, 3, 7))
    assert set(memo) == {"b", "c"}


@pytest.mark.parametrize("parent", ["a", "b", "c"])
def test_reparenting_rejects_self_and_descendant_cycles_atomically(chain, parent):
    before = deepcopy(chain.joints)
    with pytest.raises(ValueError, match="cycle"):
        chain.add_joint("a", (9, 8, 7), parent=parent)
    assert chain.joints == before
    assert chain.world_pos("c") == pytest.approx((-1, 3, 5))


@pytest.mark.parametrize("bad", [
    {"pos": (10**400, 1, 1)}, {"rot": (0, True, 0)}, {"radius": -1},
    {"radius": math.nan}, {"parent": "missing"},
])
def test_bad_joint_cannot_replace_or_insert(chain, bad):
    before = deepcopy(chain.joints)
    for name in ("b", "new"):
        with pytest.raises(ValueError):
            chain.add_joint(name, **{"pos": ORIGIN, "parent": "a", **bad})
        assert chain.joints == before


@pytest.mark.parametrize("parent", ["a", "b", "c"])
def test_direct_parent_cycle_rejected_even_with_cached_positions(chain, parent):
    memo = {}
    chain.world_pos("c", memo)
    chain.joints["a"].parent = parent
    before = deepcopy(chain.joints)
    cached = memo.copy()
    with pytest.raises(ValueError, match="cycle"):
        chain.world_pos("a")
    with pytest.raises(ValueError, match="cycle"):
        chain.world_pos("c", memo)
    with pytest.raises(ValueError, match="cycle"):
        chain.add_joint("new", ORIGIN, parent="c")
    assert chain.joints == before
    assert memo == cached


@pytest.mark.parametrize("field,bad", [
    ("center", (0, math.nan, 0)), ("pos", (0, True, 0)),
    ("rot", (0, 0, 10**400)), ("parent", "missing"), ("parent", []),
])
def test_world_position_rechecks_mutable_data(chain, field, bad):
    target = chain if field == "center" else chain.joints["b"]
    setattr(target, field, bad)
    with pytest.raises(ValueError, match=field):
        chain.world_pos("c")


def test_world_position_rejects_overflow_of_finite_offsets():
    sk = Skeleton3D(center=(1e308, 0, 0)).add_joint("a", (1e308, 0, 0))
    with pytest.raises(ValueError, match="world_pos"):
        sk.world_pos("a")
