"""Regression tests for voxel traversal and reconstruction input contracts."""
import math

import numpy as np
import pytest

from lingshu.world.recon import scale
from lingshu.world.recon.reconstruct import joint_ba as ba
from lingshu.world.recon.reconstruct import surface_mesh as mesh
from lingshu.world.recon.reconstruct import temporal_world as temporal
from lingshu.world.recon.reconstruct import visibility as vis
from lingshu.world.recon.reconstruct import world_planner
from lingshu.world.recon.worldstate import WorldState


BOUNDS = ((0, 0, 0), (1, 1, 1))
POSE = (np.eye(3), np.zeros(3))
INVALID_NUMBERS = [True, np.bool_(False), np.nan, np.inf, -np.inf, "1", None, np.timedelta64(1, "D")]
INVALID_BOUNDS = [
    ((0, 0, 0), (1, 0, 1)), ((0, 0, 0), (1, 1, -1)),
    ((0, np.nan, 0), (1, 1, 1)), ((0, 0, 0), (np.inf, 1, 1)),
    ((False, 0, 0), (1, 1, 1)), ((0, 0), (1, 1)), (*BOUNDS, (2, 2, 2)), None,
]
INVALID_K = [
    np.diag([0, 1, 1]), np.diag([1, -1, 1]), np.diag([1, 1, np.inf]),
    np.diag([1, np.nan, 1]), np.eye(2), np.eye(3, dtype=bool),
    [[True, 0, 0], [0, 1, 0], [0, 0, 1]],
]
INVALID_ROTATIONS = [
    np.diag([-1, 1, 1]), np.diag([2, .5, 1]), np.diag([1, 1, np.nan]),
    np.diag([1, np.inf, 1]), np.eye(3, dtype=bool), np.eye(2),
]
INVALID_VECTORS = [[0, True, 0], [np.nan, 0, 0], [1, 2, np.inf], [[0, 0, 0]], [0, 1]]


def test_dda_dense_coverage_occlusion_and_reverse_gain():
    occupied = np.zeros((3, 1, 257), bool)
    occupied[1, 0, 180] = True
    bounds = ((-1, -1, 0), (1, 1, 256))
    front = (np.eye(3), np.array([0, 0, 30]))
    back = (np.diag([-1, 1, -1]), np.array([0, 0, 270]))
    result = vis.compute_visibility_grid(
        occupied, bounds, np.eye(3), {0: front}, (1, 1), ray_stride=1, n_steps=1)
    grid = result["grid"]
    assert result["n_free"] == 180 and result["n_occupied"] == 1
    assert np.all(grid[1, 0, :180] == vis.FREE)
    assert grid[1, 0, 180] == vis.OCCUPIED
    assert np.all(grid[1, 0, 181:] == vis.UNKNOWN)
    assert world_planner.plan_3d_path(
        grid, bounds, (0, 0, 0), (0, 0, 179), safety_radius_vox=0)["ok"]
    before = grid.copy()
    ranked = vis.score_next_best_view(
        grid, bounds, np.eye(3), [front, back], (1, 1), ray_stride=1, n_steps=2, traversal="dda")
    assert ranked["scores"] == [0, 76] and ranked["best_index"] == 1
    np.testing.assert_array_equal(grid, before)


def test_dda_diagonal_is_face_connected_and_cannot_see_through_a_corner():
    shape = (20, 20, 20)
    bounds = ((0, 0, 0), (19, 19, 19))
    K = np.array([[1, 0, -1], [0, 1, 1], [0, 0, 1]])
    occupied = np.zeros(shape, bool)
    result = vis.compute_visibility_grid(occupied, bounds, K, {0: POSE}, (1, 1),
                                         ray_stride=1, n_steps=1)
    expected = np.zeros(shape, bool)
    for i in range(19):
        expected[i:i+2, i:i+2, i:i+2] = True
    np.testing.assert_array_equal(result["grid"] == vis.FREE, expected)
    route = world_planner.plan_3d_path(result["grid"], bounds, *bounds, safety_radius_vox=0)
    assert route["ok"] and route["n_waypoints"] == 2

    occupied[5, 4, 4] = True
    blocked = vis.compute_visibility_grid(occupied, bounds, K, {0: POSE}, (1, 1), ray_stride=1)
    assert blocked["n_free"] == 1 + 4 * 7
    assert blocked["grid"][5, 4, 4] == vis.OCCUPIED
    assert blocked["grid"][4, 5, 4] == blocked["grid"][5, 5, 5] == vis.UNKNOWN


def _intersect_each_voxel(shape, span, eye, direction, occupied=None):
    """Independent slab test for every closed voxel, clipped at the first/last centers."""
    indices = np.indices(shape).reshape(3, -1).T
    step = span / np.maximum(np.array(shape) - 1, 1)
    lo = np.maximum(0, (indices - .5) * step)
    hi = np.where(np.array(shape) == 1, span, np.minimum(span, (indices + .5) * step))
    parallel = np.abs(direction) < 1e-12
    inside = np.all(~parallel | ((lo <= eye) & (eye <= hi)), axis=1)
    a = (lo - eye) / np.where(parallel, 1, direction)
    b = (hi - eye) / np.where(parallel, 1, direction)
    enter = np.maximum(0, np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1))
    leave = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1)
    hits = inside & (enter <= leave + 1e-12)
    if occupied is not None:
        first_hit = np.min(enter[hits & occupied.ravel()], initial=np.inf)
        hits &= enter < first_hit - 1e-12
    return hits.reshape(shape)


@pytest.mark.parametrize(("shape", "extent", "eye", "slope"), [
    ((11, 8, 10), (2, 7, 9), (2.2, 4.5, -.5), (-1.2, -4/3)),
    ((5, 9, 12), (2, 7, 9), (.25, 2, -40), (0, 0)),  # along an internal face
    ((5, 9, 12), (2, 7, 9), (.25 + 1e-8, 2, 4), (0, 0)),
    ((8, 3, 1), (7, 1, 8), (3.5, .25, 2), (-2, 0)),
    ((1, 9, 7), (2, 8, 3), (2, 4, 0), (0, -.75)),
    ((1, 1, 1), (1, 1, 1), (.1, .5, .7), (0, 0)),
    ((3, 5, 8), (2, 3, 4), (-1e-8, 2, -1), (0, 0)),  # parallel miss
    ((3, 5, 8), (2, 3, 4), (0, 2, 5), (0, 0)),       # box behind ray
    ((3, 5, 8), (2, 3, 4), (-1, 0, 3), (1, 0)),       # tangent at exit
])
def test_dda_matches_independent_intersections(shape, extent, eye, slope):
    K = np.array([[1, 0, -slope[0]], [0, 1, slope[1]], [0, 0, 1]])
    bounds = ((0, 0, 0), extent)
    pose = (np.eye(3), -np.array(eye))
    expected = _intersect_each_voxel(shape, np.array(extent), np.array(eye), np.array([*slope, 1]))
    result = vis.compute_visibility_grid(
        np.zeros(shape, bool), bounds, K, {0: pose}, (1, 1), n_steps=1, ray_stride=1)
    np.testing.assert_array_equal(result["grid"] == vis.FREE, expected)
    gain = vis.score_next_best_view(
        np.full(shape, vis.UNKNOWN), bounds, K, [pose], (1, 1), ray_stride=1, traversal="dda")
    assert gain["best_gain"] == expected.sum()


@pytest.mark.parametrize(("n_steps", "sampled_z"), [(1, [5]), (4, [5, 90])])
def test_open_ray_coverage_and_gain_follow_traversal_defaults(n_steps, sampled_z):
    occupied = np.zeros((1, 1, 101), bool)
    unknown = np.full(occupied.shape, vis.UNKNOWN, np.int8)
    options = dict(bounds=BOUNDS, K=np.eye(3), image_size=(1, 1), ray_stride=1, n_steps=n_steps)
    dda = vis.compute_visibility_grid(occupied, poses={0: POSE}, traversal="dda", **options)
    march = vis.compute_visibility_grid(occupied, poses={0: POSE}, traversal="march", **options)
    default = vis.compute_visibility_grid(occupied, poses={0: POSE}, **options)
    assert np.all(dda["grid"] == vis.FREE)
    np.testing.assert_array_equal(default["grid"], dda["grid"])
    np.testing.assert_array_equal(np.flatnonzero(march["grid"] == vis.FREE), sampled_z)

    exact = vis.score_next_best_view(unknown, candidate_poses=[POSE], traversal="dda", **options)
    sampled = vis.score_next_best_view(unknown, candidate_poses=[POSE], traversal="march", **options)
    assert exact["best_gain"] == dda["n_free"] == 101
    assert sampled["best_gain"] == march["n_free"] == len(sampled_z)
    assert vis.score_next_best_view(unknown, candidate_poses=[POSE], **options) == sampled
    assert np.all(unknown == vis.UNKNOWN)


@pytest.mark.parametrize(("traversal", "n_steps"), [("dda", 1), ("march", 64)])
def test_nbv_counts_each_visible_unknown_once_for_overlapping_rays(traversal, n_steps):
    grid = np.full((1, 1, 8), vis.UNKNOWN, np.int8)
    grid[0, 0, 2] = vis.FREE
    grid[0, 0, 5] = vis.OCCUPIED
    options = dict(bounds=((-1, -1, 0), (1, 1, 7)), K=np.diag([100, 100, 1]),
                   image_size=(5, 5), ray_stride=1, n_steps=n_steps, traversal=traversal)
    carved = vis.compute_visibility_grid(grid == vis.OCCUPIED, poses={0: POSE}, **options)
    np.testing.assert_array_equal(carved["grid"].ravel(), [vis.FREE] * 5 + [vis.OCCUPIED] + [vis.UNKNOWN] * 2)
    gain = vis.score_next_best_view(grid, candidate_poses=[POSE], **options)
    assert gain["scores"] == [4]


def test_nbv_on_divided_map_matches_independent_cell_intersections():
    # Same two-room geometry as the active mapping controller. Each camera
    # samples 16 pixels. Compute the exact visible union without using DDA.
    grid = np.full((17, 9, 13), vis.FREE, np.int8)
    grid[8, :, :] = vis.OCCUPIED
    grid[10:, :, 5:] = grid[1:4, :, 6:8] = vis.UNKNOWN
    span = np.array(grid.shape) - 1
    K = np.array([[45., 0, 32], [0, 45., 32], [0, 0, 1.]])
    eyes = [np.array([x, 4., 2.]) for x in (12, 3, 4)]
    expected = []
    for eye in eyes:
        seen = np.zeros_like(grid, dtype=bool)
        for u in range(8, 64, 16):
            for v in range(8, 64, 16):
                ray = np.array([u - 32., 32. - v, 45.])
                seen |= _intersect_each_voxel(grid.shape, span, eye, ray, grid == vis.OCCUPIED)
        expected.append(np.count_nonzero(seen & (grid == vis.UNKNOWN)))
    args = (grid, (np.zeros(3), span), K, [(np.eye(3), -eye) for eye in eyes], (64, 64))
    result = vis.score_next_best_view(*args, traversal="dda")
    assert result["scores"] == expected
    assert result["best_index"] == 0 and expected[0] > expected[2] > expected[1]
    sampled = vis.score_next_best_view(*args, traversal="march")
    assert sampled["scores"] == [84, 12, 16]
    assert vis.score_next_best_view(*args) == sampled


def test_single_pixel_image_and_occlusion_in_first_cell():
    occupied = np.zeros((1, 1, 3), bool)
    occupied[0, 0, 0] = True
    result = vis.compute_visibility_grid(occupied, BOUNDS, np.eye(3), {0: POSE}, (1, 1))
    assert result["n_free"] == 0 and result["n_unknown"] == 2
    occupied.fill(False)
    unblocked = vis.compute_visibility_grid(occupied, BOUNDS, np.eye(3), {0: POSE}, (1, 1))
    assert unblocked["n_free"] == 3
    gain = vis.score_next_best_view(np.full(occupied.shape, vis.UNKNOWN), BOUNDS,
                                    np.eye(3), [POSE], (1, 1), traversal="dda")
    assert gain["best_gain"] == 3


def test_near_corner_miss_does_not_stop_the_ray():
    occupied = np.zeros((2, 1, 2), bool)
    occupied[1, 0, 0] = True
    K = np.array([[1, 0, -1 + 1e-9], [0, 1, 0], [0, 0, 1]])
    result = vis.compute_visibility_grid(occupied, BOUNDS, K, {0: POSE}, (1, 1), ray_stride=1)
    assert result["n_free"] == 3 and result["n_occupied"] == 1


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(("lo", "hi"), [(1e308, 1.5e308), (0., 1e308)])
def test_march_avoids_overflow_in_midpoint_distances_and_samples(lo, hi):
    # The midpoint sum or the farthest sample exceeds the float64 range.
    pose = (np.eye(3), -np.full(3, lo))
    options = dict(bounds=((lo,) * 3, (hi,) * 3), K=np.eye(3), image_size=(1, 1),
                   ray_stride=1, n_steps=4, traversal="march")
    occupied = np.zeros((1, 1, 5), bool)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = vis.compute_visibility_grid(occupied, poses={0: pose}, **options)
        gain = vis.score_next_best_view(np.full(occupied.shape, vis.UNKNOWN),
                                        candidate_poses=[pose], **options)
    np.testing.assert_array_equal(np.flatnonzero(result["grid"] == vis.FREE), [0, 3])
    assert gain["best_gain"] == 2


@pytest.mark.parametrize("bad", ["invalid", "ray", "", "DDA", None, True, 123, [], np.array("dda")])
def test_visibility_rejects_invalid_traversal_even_without_poses(bad):
    grid = np.zeros((1, 1, 1), np.int8)
    for poses in ({}, {0: POSE}):
        with pytest.raises(vis.VisibilityError, match="traversal"):
            vis.compute_visibility_grid(grid, BOUNDS, np.eye(3), poses, (1, 1), traversal=bad)
    with pytest.raises(vis.VisibilityError, match="traversal"):
        vis.score_next_best_view(grid, BOUNDS, np.eye(3), [POSE], (1, 1), traversal=bad)


@pytest.mark.parametrize("traversal", ["dda", "march"])
@pytest.mark.parametrize(("key", "bad"), [
    *(("bounds", x) for x in INVALID_BOUNDS), *(("K", x) for x in INVALID_K),
    *(("pose", (x, POSE[1])) for x in INVALID_ROTATIONS),
    *(("pose", (POSE[0], x)) for x in INVALID_VECTORS),
    ("pose", (np.eye(3),)), ("pose", None),
    *(("image_size", x) for x in [(1,), (True, 2), (2, np.inf), (np.nan, 1), (0, 1), (2, -1)]),
    *((key, x) for key in ("n_steps", "ray_stride") for x in [True, np.bool_(True), 0, -2, 1.5]),
])
def test_visibility_rejects_invalid_camera_and_sampling(key, bad, traversal):
    options = dict(bounds=BOUNDS, K=np.eye(3), pose=POSE, image_size=(3, 3), ray_stride=1,
                   traversal=traversal)
    options[key] = bad
    pose = options.pop("pose")
    grid = np.zeros((2, 2, 2), np.int8)
    with pytest.raises(vis.VisibilityError):
        vis.compute_visibility_grid(grid, poses={0: POSE, 1: pose}, **options)
    with pytest.raises(vis.VisibilityError):
        vis.score_next_best_view(grid, candidate_poses=[POSE, pose], **options)


@pytest.mark.parametrize("grid", [np.zeros((2, 0, 2), int), np.ones((2, 2)), [[[np.nan]]]])
def test_bad_occupancy_rejected(grid):
    for traversal in ("dda", "march"):
        with pytest.raises(vis.VisibilityError):
            vis.compute_visibility_grid(grid, BOUNDS, np.eye(3), {}, (1, 1), traversal=traversal)
    with pytest.raises(mesh.SurfaceMeshError):
        mesh.extract_surface_mesh(grid, BOUNDS)


@pytest.mark.parametrize("traversal", ["dda", "march"])
@pytest.mark.parametrize("grid", [
    np.zeros((0, 2, 2), int), [[[True]]], [[[False, -1]]], [[[1.0]]], [[[-2]]], [[[256]]],
])
def test_nbv_rejects_invalid_states_before_cast(grid, traversal):
    with pytest.raises(vis.VisibilityError):
        vis.score_next_best_view(grid, BOUNDS, np.eye(3), [POSE], (1, 1), traversal=traversal)


def _frame(kind, tick=0, t=0.0, x=0.0):
    frame = WorldState(tick=tick, tick_hz=5, t=t)
    frame.add("box", (x, 0, 1), (1, 1, 1), kind=kind,
              prior_source=f"size_table_{tick}" if kind == "prior" else None,
              provenance=[{"view": "front", "frame": tick}] if kind == "observed" else [])
    return frame


@pytest.mark.parametrize(("previous", "incoming"), [
    ("prior", "prior"), ("inferred", "inferred"), ("observed", "observed"),
    ("observed", "prior"), ("observed", "inferred"), ("prior", "observed"),
])
def test_matched_track_preserves_incoming_evidence(previous, incoming):
    tracker = temporal.TemporalWorldTracker()
    first = tracker.update(_frame(previous)).entities[0]
    if previous == "prior":
        assert first["evidence"]["prior_source"] == "size_table_0"
    observation = _frame(incoming, tick=1, t=.2, x=.2)
    expected = observation.entities[0]["evidence"]
    second = tracker.update(observation).entities[0]
    assert second["eid"] == first["eid"] and second["attrs"]["hits"] == 2
    for key in ("kind", "prior_source", "provenance"):
        assert second["evidence"][key] == expected[key]


def test_new_prior_and_inferred_prediction_retain_source():
    tracker = temporal.TemporalWorldTracker()
    tracker.update(_frame("observed"))
    out = tracker.update(_frame("prior", tick=1, t=.2, x=10))
    assert out.stats()["n_prior"] == 1
    prior = next(e for e in out.entities if e["evidence"]["kind"] == "prior")
    assert prior["evidence"]["prior_source"] == "size_table_1"
    prediction = tracker.predict(1).entity(prior["eid"])
    assert prediction["evidence"]["kind"] == "inferred"
    assert prediction["evidence"]["prior_source"] == "size_table_1"


def test_matched_observed_fallback_uses_contract_provenance_fields():
    tracker = temporal.TemporalWorldTracker()
    tracker.update(_frame("inferred"))
    observation = _frame("observed", tick=1)
    observation.entities[0]["evidence"]["provenance"].clear()
    updated = tracker.update(observation)
    source = updated.entities[0]["evidence"]["provenance"][0]
    assert source["view"] == "temporal_tracker" and source["tool"] == "alpha_beta"


def test_tracker_uses_tick_delta_and_keeps_velocity_at_equal_times():
    tracker = temporal.TemporalWorldTracker(alpha=1, beta=.5)
    tracker.update(_frame("inferred"))
    tracker.update(_frame("inferred", tick=1, x=.4))
    state = tracker.update(_frame("inferred", tick=1, x=.6))
    assert state.entities[0]["attrs"]["velocity"] == pytest.approx([1, 0, 0])
    assert tracker.predict(.5).entities[0]["geometry"]["center"] == pytest.approx([1.1, 0, 1])


def test_tracker_does_not_store_overflowing_velocity():
    tracker = temporal.TemporalWorldTracker()
    initial = tracker.update(_frame("inferred"))
    with pytest.raises(temporal.TemporalWorldError):
        tracker.update(_frame("inferred", t=1e-320, x=.5))
    assert tracker.state is initial


@pytest.mark.parametrize(("tick", "t"), [(3, .5), (1, 1.5)])
def test_tracker_rejects_each_backward_clock_before_mutation(tick, t):
    tracker = temporal.TemporalWorldTracker()
    initial = tracker.update(_frame("inferred", tick=2, t=1))
    with pytest.raises(temporal.TemporalWorldError):
        tracker.update(_frame("inferred", tick=tick, t=t))
    assert tracker.state is initial
    assert tracker.hit_counts[initial.entities[0]["eid"]] == 1


@pytest.mark.parametrize(("field", "bad"), [
    *((key, x) for key in ("t", "tick_hz") for x in INVALID_NUMBERS),
    ("tick_hz", 0), ("tick_hz", -1), ("tick", True), ("tick", np.bool_(True)),
    ("tick", 1.5), ("tick", -1),
])
def test_tracker_validates_first_observation_clock(field, bad):
    frame = WorldState()
    # WorldState converts clock fields at construction, but they remain mutable.
    setattr(frame, field, bad)
    tracker = temporal.TemporalWorldTracker()
    with pytest.raises(temporal.TemporalWorldError):
        tracker.update(frame)
    assert tracker.state is None


@pytest.mark.parametrize("bad", [*INVALID_NUMBERS, -1])
def test_tracker_rejects_bad_prediction_time(bad):
    tracker = temporal.TemporalWorldTracker()
    tracker.update(WorldState())
    with pytest.raises(temporal.TemporalWorldError):
        tracker.predict(bad)


@pytest.mark.parametrize("name", ["alpha", "beta", "max_match_dist", "decay", "min_confidence"])
@pytest.mark.parametrize("bad", [*INVALID_NUMBERS, -.01])
def test_tracker_rejects_bad_parameters(name, bad):
    with pytest.raises(temporal.TemporalWorldError):
        temporal.TemporalWorldTracker(**{name: bad})


@pytest.mark.parametrize("name", ["alpha", "beta", "max_match_dist", "decay", "min_confidence"])
def test_tracker_parameter_bounds(name):
    with pytest.raises(temporal.TemporalWorldError):
        temporal.TemporalWorldTracker(**{name: 0 if name == "max_match_dist" else 1.01})
    temporal.TemporalWorldTracker(**{name: 2 if name == "max_match_dist" else 0})


@pytest.mark.parametrize("bounds", INVALID_BOUNDS)
def test_mesh_rejects_invalid_bounds_even_for_empty_occupancy(bounds):
    with pytest.raises(mesh.SurfaceMeshError):
        mesh.extract_surface_mesh(np.zeros((3, 3, 3), bool), bounds)


@pytest.mark.parametrize(("key", "bad"), [
    *(("iters", x) for x in [True, np.bool_(True), -1, 1.25, np.nan]),
    *(("lam", x) for x in [*INVALID_NUMBERS, -.1, 1.1]),
])
def test_mesh_rejects_invalid_smoothing_before_early_returns(key, bad):
    with pytest.raises(mesh.SurfaceMeshError):
        mesh.laplacian_smooth(np.empty((0, 3)), np.empty((0, 3), int), **{key: bad})
    option = "smooth_iters" if key == "iters" else "smooth_lambda"
    with pytest.raises(mesh.SurfaceMeshError):
        mesh.extract_surface_mesh(np.zeros((1, 1, 1), bool), BOUNDS, **{option: bad})


@pytest.mark.parametrize("fn", [mesh.laplacian_smooth, mesh.mesh_area_and_volume, mesh.to_obj_string])
@pytest.mark.parametrize("faces", [
    [[-1, 1, 2]], [[0, 1, 3]], [[0, 1, 2.0]], [[0, 1, 1.5]], [[0, True, 2]],
    np.zeros((1, 3), bool), np.array([[0, 1, "2"]], object), [0, 1, 2], [[1, 2]],
    np.array([[0, 1, 2**64-1]], np.uint64),
])
def test_mesh_rejects_invalid_indices(fn, faces):
    with pytest.raises(mesh.SurfaceMeshError):
        fn(np.eye(3), faces)


@pytest.mark.parametrize("fn", [mesh.laplacian_smooth, mesh.mesh_area_and_volume, mesh.to_obj_string])
@pytest.mark.parametrize("vertices", [
    np.diag([1, np.nan, 1]), np.diag([np.inf, 1, 1]), np.eye(3, dtype=bool),
    [[True, 0, 1], [2, 0, 0], [0, 1, 0]], np.zeros((3, 2)), [0, 1, 2],
])
def test_mesh_rejects_invalid_vertices(fn, vertices):
    with pytest.raises(mesh.SurfaceMeshError):
        fn(vertices, [[0, 1, 2]])


def test_far_from_origin_volume_is_translation_and_winding_invariant():
    cube = mesh.extract_surface_mesh(np.ones((1, 1, 1), bool), BOUNDS, smooth_iters=0)
    vertices = cube["vertices"] + 1e6
    area, volume = mesh.mesh_area_and_volume(vertices, cube["faces"][:, ::-1])
    assert area == pytest.approx(6.0, abs=1e-12)
    assert volume == pytest.approx(1.0, abs=1e-12)

    # A skew tetrahedron exposes cancellation even when a unit cube's sums are exact.
    tetra = 1e9 + np.array([[0, 0, 0], [.3, .1, .2], [0, .7, .2], [-.3, .6, .9]])
    faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    expected = abs(np.linalg.det(tetra[1:] - tetra[0])) / 6
    assert mesh.mesh_area_and_volume(tetra, faces)[1] == pytest.approx(expected, abs=1e-15)


def _ba_inputs():
    return dict(pts1=np.zeros((8, 2)), pts2=np.zeros((8, 2)), pts3=np.zeros((8, 2)),
                K=np.eye(3), R2=np.eye(3), t2=[1, 0, 0], R3=np.eye(3), t3=[0, 1, 0],
                iters=0)


@pytest.mark.parametrize(("key", "bad"), [
    *((key, x) for key in ("huber_px", "lam0", "fd_step", "improvement_tol")
      for x in [*INVALID_NUMBERS, -1]),
    *((key, 0) for key in ("huber_px", "lam0", "fd_step")),
    *(("iters", x) for x in [-1, True, np.bool_(False), 1.0, np.inf, "1"]),
    *(("K", x) for x in INVALID_K),
    *((key, x) for key in ("R2", "R3") for x in INVALID_ROTATIONS),
    *((key, x) for key in ("t2", "t3") for x in INVALID_VECTORS),
    *((key, x) for key in ("pts1", "pts2", "pts3") for x in [
        np.zeros((7, 2)), np.zeros((8, 3)), np.ones((8, 2), bool), np.full((8, 2), np.inf),
        np.full((8, 2), np.nan), [[0, 0]] * 7 + [[1, False]], [0, 1],
    ]),
])
def test_joint_ba_checks_parameters_and_arrays(key, bad):
    inputs = _ba_inputs()
    inputs[key] = bad
    with pytest.raises(ba.JointBAError):
        ba.joint_reproj_ba(**inputs)


@pytest.mark.parametrize("omega", INVALID_VECTORS)
def test_rodrigues_validates_rotation_vectors(omega):
    with pytest.raises(ba.JointBAError):
        ba.rodrigues(omega)


@pytest.mark.parametrize("axis", [*np.eye(3), [2, -5, 3], [-1, 1, -1]])
@pytest.mark.parametrize("offset", [0.0, -1e-7, 1e-7])
def test_so3_log_principal_value_at_half_turn(axis, offset):
    unit = np.asarray(axis, float) / np.linalg.norm(axis)
    if offset == 0.0:
        # Exactly symmetric, so the skew part gives no axis information.
        R = 2 * np.outer(unit, unit) - np.eye(3)
    else:
        R = ba.rodrigues(unit * (math.pi + offset))
    log = ba._log_so3(R)
    assert np.linalg.norm(log) == pytest.approx(math.pi - abs(offset), abs=1e-13)
    if offset:
        assert (log @ unit) * offset < 0
    np.testing.assert_allclose(ba.rodrigues(log), R, atol=1e-13, rtol=0)


@pytest.mark.parametrize("angle", [0., 1e-10, .8, 2.3])
def test_so3_log_away_from_half_turn(angle):
    omega = np.array([.6, -.8, 0]) * angle
    np.testing.assert_allclose(ba._log_so3(ba.rodrigues(omega)), omega, atol=1e-14, rtol=0)


@pytest.mark.parametrize("delta", [0., -1e-7, 1e-7])
@pytest.mark.parametrize("huber_px", [3., 1e308])
def test_joint_ba_optimizes_two_half_turn_cameras(delta, huber_px):
    K = np.array([[400., 0., 320.], [0., 400., 180.], [0., 0., 1.]])
    rng = np.random.default_rng(17)
    points = rng.uniform([-1, -.8, 4], [1, .8, 7], size=(32, 3))
    R2, t2 = ba.rodrigues([0, 0, math.pi + delta]), np.array([1., 0., 0.])
    R3, t3 = ba.rodrigues([0, math.pi - delta, 0]), np.array([.2, .5, 12.])

    def project(R, t):
        x, y, z = (points @ R.T + t).T
        assert np.all(z > 0)
        return np.column_stack([320 + 400 * x / z, 180 - 400 * y / z])

    with np.errstate(invalid="raise", divide="raise", over="raise"):
        result = ba.joint_reproj_ba(
            project(*POSE), project(R2, t2), project(R3, t3), K,
            R2, t2, R3, t3 + [.05, -.04, .06], iters=20, huber_px=huber_px, improvement_tol=0)
    assert result["ok"] and result["cost_after"] < result["cost_before"]
    assert result["cost_after"] < 1e-8
    for key in ("R2", "t2", "R3", "t3", "cost_before", "cost_after"):
        assert np.isfinite(result[key]).all()
    assert np.linalg.norm(result["t2"]) == pytest.approx(1.)


CAMERA = {"extrinsics": {"eye": [0, 2, 0]}}
POINTS = [[0, 0, 0], [2, 0, 1]]


@pytest.mark.parametrize(("source", "args"), [
    (scale.from_baseline, ([2, 0, 0],)),
    (scale.from_object_size, (POINTS,)),
    (scale.from_camera_height, (CAMERA, POINTS)),
])
def test_scale_source_validates_dimension_and_confidence(source, args):
    for bad in [*INVALID_NUMBERS, 0, -.5]:
        with pytest.raises(scale.ScaleError):
            source(*args, bad)
    for bad in [*INVALID_NUMBERS, -.01, 1.01]:
        with pytest.raises(scale.ScaleError):
            source(*args, 4, confidence=bad)
    for confidence in (0, 1):
        estimate = source(*args, 4, confidence=confidence)
        assert estimate.s == 2.0 and estimate.confidence == confidence


@pytest.mark.parametrize("bad", [-1, 3, 0., False, np.bool_(True), "0", np.nan, None])
def test_scale_requires_integer_axis(bad):
    with pytest.raises(scale.ScaleError):
        scale.from_object_size(POINTS, 2, axis=bad)


@pytest.mark.parametrize("bad", INVALID_NUMBERS)
def test_scale_rejects_invalid_coordinates_including_unused_axes(bad):
    vector = [1, 2, bad]
    points = [[0, 0, 0], vector]
    camera = {"extrinsics": {"eye": vector}}
    with pytest.raises(scale.ScaleError):
        scale.from_baseline(vector, 1)
    with pytest.raises(scale.ScaleError):
        scale.from_object_size(points, 1, axis=0)
    with pytest.raises(scale.ScaleError):
        scale.from_camera_height(CAMERA, points, 1)
    with pytest.raises(scale.ScaleError):
        scale.from_camera_height(camera, POINTS, 1)
    with pytest.raises(scale.ScaleError):
        scale.baseline_from_cameras(CAMERA, camera)
    with pytest.raises(scale.ScaleError):
        scale.baseline_from_cameras(camera, CAMERA)
    with pytest.raises(scale.ScaleError):
        scale.apply_to_points(points, 2)


@pytest.mark.parametrize("bad", [*INVALID_NUMBERS, 0., -.1])
def test_invalid_scale_rejected_even_without_entities(bad):
    with pytest.raises(scale.ScaleError):
        scale.apply_to_points(POINTS, bad)
    estimate = scale.from_baseline([1, 0, 0], 2)
    estimate.s = bad
    with pytest.raises(scale.ScaleError):
        scale.apply_to_entities([], estimate)


@pytest.mark.parametrize("bad", [
    np.ones((2, 3), bool), np.zeros((3, 2)), [1, 2, 3], [[1, 2], [1, 2, 3]],
])
def test_scale_requires_3d_point_rows(bad):
    with pytest.raises(scale.ScaleError):
        scale.apply_to_points(bad, 2)


def test_scale_rejects_nonfinite_derived_values():
    big = np.finfo(float).max
    with pytest.raises(scale.ScaleError, match="span"):
        scale.from_object_size([[-big, 0, 0], [big, 0, 0]], 1)
    with pytest.raises(scale.ScaleError, match="est_height"):
        scale.from_camera_height({"extrinsics": {"eye": [0, big, 0]}}, [[0, -big, 0]], 1)
    with pytest.raises(scale.ScaleError, match="y_ground"):
        scale.from_camera_height(CAMERA, [[0, -big, 0], [1, -big, 0]], 1)
    with pytest.raises(scale.ScaleError):
        scale.from_baseline([.1, 0, 0], big)
    with pytest.raises(scale.ScaleError):
        scale.apply_to_points([[big, 0, 0]], 2)


def test_scale_application_preserves_input_and_evidence():
    estimate = scale.from_object_size(POINTS, 4, axis=np.int64(0))
    assert scale.apply_to_points(POINTS, estimate.s) == [[0, 0, 0], [4, 0, 2]]
    entity = _frame("prior", x=1).entities[0]
    scaled = scale.apply_to_entities([entity], estimate)[0]
    assert entity["geometry"]["center"] == [1, 0, 1] and "scale" not in entity["evidence"]
    assert scaled["geometry"]["center"] == [2, 0, 2]
    assert scaled["geometry"]["size"] == [2, 2, 2]
    assert scaled["evidence"]["kind"] == "prior"
    assert scaled["evidence"]["scale"] == estimate.to_dict()
