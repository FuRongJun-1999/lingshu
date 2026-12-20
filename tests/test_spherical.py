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
