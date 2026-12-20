"""Independent analytic oracles for spherical correspondence and evaluation."""
import json

import numpy as np
import pytest

from lingshu.world.recon import spherical as sp


def yaw(degrees):
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def test_pixel_centers_and_solid_angle():
    rays = sp.directions()
    np.testing.assert_allclose(np.linalg.norm(rays, axis=2), 1)
    assert rays[0, 0, 2] > .99 and rays[-1, -1, 2] < -.99
    assert rays[7, 16, 0] > .98 and rays[7, 16, 1] > 0
    weights = sp.area_weights()
    assert weights.sum() == pytest.approx(1)
    edges = np.linspace(0., np.pi, 17)
    np.testing.assert_allclose(weights.sum(axis=1), -np.diff(np.cos(edges)) / 2)
    assert weights[0].sum() < weights[7].sum() / 10


def test_seam_interpolates_across_both_sides_and_poles_do_not_wrap():
    ramp = np.arange(32).reshape(4, 8, 1).astype(np.float32)
    samples = sp.sample_erp(ramp, [[-1., 0., 0.], [0., 0., 1.], [0., 0., -1.]])
    np.testing.assert_allclose(samples[:, 0], [15.5, 3.5, 27.5])
    assert sp.sample_erp(ramp, [-1, 0, 0]).item() == pytest.approx(15.5)
    np.testing.assert_allclose(sp.rotate_erp(ramp, np.eye(3)), ramp, atol=1e-5)


def test_unknown_yaw_and_independent_score_including_seam_and_poles():
    rng = np.random.default_rng(4)
    grid = rng.normal(size=(16, 32, 24)).astype(np.float32)
    query = np.roll(grid, -8, axis=1)
    np.testing.assert_allclose(sp.rotate_erp(grid, yaw(90)), query, atol=1e-6)
    result = sp.estimate_turn(grid, query)
    assert result["status"] == "candidate" and not result["observed"]
    assert result["mutual"] == 512 and result["held_out_inliers"] == 256
    np.testing.assert_allclose(result["rotation"], yaw(90), atol=1e-12)
    ok = sp.score(grid, query, yaw(90))
    for region in ["all_rays", "polar", "seam", "mutual"]:
        assert ok[region]["median_deg"] < 1e-9 and ok[region]["within_15"] == 1
    assert sp.score(grid, query, yaw(-90))["all_rays"]["median_deg"] > 110
    json.dumps([result, ok], allow_nan=False)


def test_oblique_rotation_uses_all_three_axes():
    r = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    # Analytic vector field, defined directly in 3D. No image warp to define truth.
    rays = sp.directions()
    field = sp.directions(64)
    estimated = sp.sample_erp(field, rays @ r.T)
    np.testing.assert_allclose(estimated, rays @ r.T, atol=.001)
    result = sp.estimate_turn(rays, rays @ r.T)
    assert result["status"] == "candidate"
    np.testing.assert_allclose(result["rotation"], r, atol=.025)


def test_ties_zeros_and_unrelated_scenes_defer_and_count_as_misses():
    rng = np.random.default_rng(8)
    ref = rng.normal(size=(16, 32, 12))
    for x in [np.ones_like(ref), np.zeros_like(ref)]:
        out = sp.score(x, x, np.eye(3))
        assert out["all_rays"] == dict(coverage=0., within_15=0., median_deg=None)
        assert out["mutual"] is None
        assert sp.estimate_turn(x, x)["status"] == "deferred"
    other = rng.normal(size=ref.shape)
    out = sp.estimate_turn(ref, other)
    assert out["status"] == "deferred" and out["rotation"] is None
    assert out["reason"] and not out["observed"]
    partial = ref.copy()
    partial[:8] = 0
    observed = sp.score(ref, partial, np.eye(3))
    assert observed["all_rays"]["coverage"] == pytest.approx(.5)
    assert observed["all_rays"]["within_15"] == pytest.approx(.5)


def test_check_tiles_can_overrule_the_training_tiles():
    y, x = np.indices((16, 32))
    held = (y // 2 + x // 2) % 2 == 1
    grid = np.random.default_rng(0).normal(size=(16, 32, 8))
    query = grid.copy()
    query[held] = np.roll(grid, -16, axis=1)[held]
    out = sp.estimate_turn(grid, query)
    assert out["fit_inliers"] == 256 and out["reason"] == "held_out_disagreement"
    assert out["rotation"] is None


def test_no_projection_of_perspective_frames_or_improper_rotations():
    grid = sp.directions()
    for mat in [np.diag([1., 1., -1.]), np.eye(3) * 2, np.eye(3) * np.nan,
                np.eye(3, dtype=bool), np.eye(4)]:
        with pytest.raises(ValueError):
            sp.rotate_erp(grid, mat)
    for image in [grid[:, :16], grid[None], grid.astype(bool), grid * np.nan]:
        with pytest.raises(ValueError):
            sp.rotate_erp(image, np.eye(3))
    for ray in [[1., 1.], [0, 0, 0], [0, 0, np.inf]]:
        with pytest.raises(ValueError):
            sp.sample_erp(grid, ray)
    for array in [grid[1:], grid.astype(np.uint8), grid[..., :1], grid * np.nan]:
        with pytest.raises(ValueError):
            sp.correspondences(grid, array)


def test_concentric_features_follow_longitude_across_the_seam():
    image = np.random.default_rng(6).integers(0, 256, (64, 128, 3), dtype=np.uint8)
    grid = sp.ring_features(image)
    turned = sp.ring_features(np.roll(image, -12, axis=1))
    np.testing.assert_allclose(turned, np.roll(grid, -3, axis=1), atol=1e-6)
    assert sp.estimate_turn(grid, turned)["status"] == "candidate"
    blank = sp.ring_features(np.zeros_like(image))
    assert sp.estimate_turn(blank, blank)["status"] == "deferred"
    for invalid in (image[:, 1:], image[..., 0], image.astype(float)):
        with pytest.raises(ValueError):
            sp.ring_features(invalid)


def test_repeated_rgb_lookup_respects_layout_and_keeps_no_input_or_output():
    import weakref

    rng = np.random.default_rng(63)
    image = rng.integers(0, 256, (19, 38, 3), dtype=np.uint8)
    rays = sp.directions(13)[:, ::-2].copy()
    rays[0, :3] = [[-1., 0., 0.], [0., 0., 1.], [0., 0., -1.]]
    original = rays.copy()
    lookup = sp.rgb_sampler(19, rays)
    rays.fill(0.)
    for frame in (image, image[::-1, :, ::-1], np.asfortranarray(image)):
        result = lookup(frame)
        np.testing.assert_array_equal(result, sp.sample_erp(frame, original))
        result.fill(-1)
    image.fill(127)
    np.testing.assert_array_equal(lookup(image), sp.sample_erp(image, original))
    image_ref, rays_ref = weakref.ref(image), weakref.ref(rays)
    del image, rays, frame
    assert image_ref() is None and rays_ref() is None

    pixel = sp.rgb_sampler(19, [-1, 0, 0])
    rgb = rng.integers(0, 256, (19, 38, 3), dtype=np.uint8)
    np.testing.assert_array_equal(pixel(rgb), sp.sample_erp(rgb, [-1, 0, 0]))
    assert sp.rgb_sampler(19, np.empty((0, 3)))(rgb).shape == (0, 3)


def test_invalid_lookup_geometry_and_images():
    for h in (True, 0, 2., 1025):
        with pytest.raises(ValueError):
            sp.rgb_sampler(h, [0., 1., 0.])
    for rays in ([1., 2.], [0., 0., .1], [np.nan, 0., 0.], [1j, 0., 0.],
                 np.broadcast_to(np.array([1, 0, 0]), (2800000, 3))):
        with pytest.raises(ValueError):
            sp.rgb_sampler(2, rays)
    sample = sp.rgb_sampler(2, [1., 0., 0.])
    for bad in (None, np.zeros((2, 4, 3)), np.zeros((2, 4), np.uint8),
                np.zeros((2, 4, 4), np.uint8), np.zeros((3, 6, 3), np.uint8)):
        with pytest.raises(ValueError):
            sample(bad)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_masked_turn_matches_full_turn_in_pixel_order(dtype):
    rng = np.random.default_rng(132)
    rgb = rng.integers(0, 256, size=(32, 64, 3)).astype(dtype)[:, ::-1]
    mask = rng.random(rgb.shape[:2]) < .14
    mask[[0, -1], :] = True
    mask[:, [0, -1]] = True
    for rotation in (yaw(180 / 64), yaw(170) @ np.eye(3)[[1, 2, 0]]):
        expected = sp.rotate_erp(rgb, rotation)
        for use in (mask[:, ::-1], np.ones_like(mask), np.zeros_like(mask)):
            selected = sp.rotate_erp(rgb, rotation, mask=use)
            assert selected.shape == (use.sum(), 3) and selected.dtype == dtype
            np.testing.assert_array_equal(selected, expected[use])
    for bad in (mask.astype(int), mask[..., None], mask[:-1], True):
        with pytest.raises(ValueError):
            sp.rotate_erp(rgb, np.eye(3), mask=bad)
    with pytest.raises(ValueError):
        sp.rotate_erp(rgb[:, :-1], np.eye(3), mask=mask[:, :-1])
    with pytest.raises(ValueError):
        sp.rotate_erp(rgb, -np.eye(3), mask=np.zeros_like(mask))


def test_mutual_winner_and_runner_up_match_full_ordering():
    rng = np.random.default_rng(821)
    first, second = rng.normal(size=(2, 16, 32, 9))
    first[7] = 0
    first[0, :9] = first[1, :9]
    second[3] = second[2]
    second[7, :9] = first[1, :9]
    second[4, 1] = 0.

    def unit(x):
        flat = x.reshape(512, -1)
        return flat / np.maximum(1e-12, np.linalg.norm(flat, axis=1, keepdims=True))

    a, b = unit(first), unit(second)
    matrix = b @ a.T
    matrix[~b.any(axis=1)] = -np.inf
    matrix[:, ~a.any(axis=1)] = -np.inf

    def best(scores):
        rival, winner = np.sort(scores, axis=1)[:, -2:].T
        valid = np.isfinite(rival) & (winner > rival + 1e-7)
        return np.where(valid, scores.argmax(axis=1), -1)

    forward, back = best(matrix), best(matrix.T)
    ids, mutual = sp.correspondences(first, second)
    np.testing.assert_array_equal(ids, forward)
    np.testing.assert_array_equal(mutual, (forward >= 0) & (back[forward] == np.arange(512)))
    assert (ids.reshape(16, 32)[7, :9] == -1).all()
    first.fill(0.)
    first[0, 0] = 1.
    ids, mutual = sp.correspondences(first, second)
    assert (ids == -1).all() and not mutual.any()
