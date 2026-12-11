# -*- coding: utf-8 -*-
"""two_view 的正向几何往返与 fail-closed 守卫测试。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from lingshu.world.recon import two_view
from lingshu.world.recon.two_view import TwoViewError


def _synthetic_two_view_pairs(n: int = 40, *, seed: int = 11):
    """生成带真实三维视差的立体匹配点对（非平面场景 + 平移旋转）。"""
    rng = np.random.default_rng(seed)
    pts3d = rng.uniform([-2.0, -1.5, 4.0], [2.0, 1.5, 10.0], size=(n, 3))
    fx, fy, cx, cy = 500.0, 500.0, 320.0, 240.0
    p1 = np.column_stack([
        pts3d[:, 0] / pts3d[:, 2] * fx + cx,
        pts3d[:, 1] / pts3d[:, 2] * fy + cy,
    ])
    angle = 0.08
    ca, sa = math.cos(angle), math.sin(angle)
    rot = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
    cam2 = (pts3d @ rot.T) + np.array([0.8, -0.15, 0.2])
    p2 = np.column_stack([
        cam2[:, 0] / cam2[:, 2] * fx + cx,
        cam2[:, 1] / cam2[:, 2] * fy + cy,
    ])
    return p1, p2


# ---------------------------------------------------------------------------
# 正向往返测试
# ---------------------------------------------------------------------------


def test_eight_point_and_sampson_distance_roundtrip():
    p1, p2 = _synthetic_two_view_pairs(32, seed=3)
    F = two_view.eight_point_f(p1, p2)
    assert F.shape == (3, 3)
    assert np.isfinite(F).all()
    assert np.linalg.matrix_rank(F, tol=1e-9) <= 2
    dists = two_view.sampson_distance(F, p1, p2)
    assert dists.shape == (32,)
    assert float(dists.max()) < 1e-6


def test_ransac_null_control_and_analyze_pair_roundtrip():
    p1, p2 = _synthetic_two_view_pairs(48, seed=5)
    res = two_view.analyze_pair(p1, p2, threshold_px=0.5, iters=120, seed=5)
    assert res["ok"] is True
    assert res["n_matches"] == 48
    assert res["real"]["n_inliers"] == 48
    assert res["real"]["n_inliers"] > res["control"]["n_inliers"]
    assert res["degeneracy"]["triangulable"] is True
    assert res["degeneracy"]["zero_baseline"] is False
    assert res["degeneracy"]["planar_or_pure_rotation"] is False


def test_degeneracy_check_detects_zero_baseline_and_planar_scene():
    p1, _ = _synthetic_two_view_pairs(24, seed=7)
    zero = two_view.degeneracy_check(p1, p1.copy(), iters=50)
    assert zero["zero_baseline"] is True
    assert zero["triangulable"] is False

    # 纯单应变换（平面 / 纯旋转）应被判为不可三角化
    H = np.array([[1.02, 0.03, 12.0], [-0.02, 0.98, -8.0], [1e-5, -1e-5, 1.0]])
    proj = np.hstack([p1, np.ones((len(p1), 1))]) @ H.T
    p2_planar = proj[:, :2] / proj[:, 2:3]
    planar = two_view.degeneracy_check(p1, p2_planar, threshold_px=1.0, iters=80)
    assert planar["zero_baseline"] is False
    assert planar["planar_or_pure_rotation"] is True
    assert planar["triangulable"] is False


def test_heldout_validate_roundtrip():
    p1, p2 = _synthetic_two_view_pairs(40, seed=13)
    res = two_view.heldout_validate(
        p1, p2, train_frac=0.7, threshold_px=0.5, iters=120, seed=13, n_repeats=3,
    )
    assert res["ok"] is True
    assert res["generalizes"] is True
    assert res["heldout_hit_rate"] > res["control_hit_rate"] + 0.10


def test_short_valid_pair_contracts_preserved():
    p1, p2 = _synthetic_two_view_pairs(12, seed=19)
    res_short = two_view.analyze_pair(p1[:7], p2[:7])
    assert res_short == {
        "ok": False,
        "reason": "匹配数不足 8，无法估计极几何",
        "n_matches": 7,
    }
    res_held = two_view.heldout_validate(p1, p2)
    assert res_held["ok"] is False
    assert "12 < 16" in res_held["reason"]


# ---------------------------------------------------------------------------
# Fail-closed 守卫测试
# ---------------------------------------------------------------------------


def test_hartley_normalize_rejects_zero_spread_and_non_finite():
    with pytest.raises(TwoViewError):
        two_view._hartley_normalize(np.ones((8, 2)))
    with pytest.raises(TwoViewError):
        two_view._hartley_normalize(np.array([[0.0, 0.0], [1.0, np.nan]]))
    with pytest.raises(TwoViewError):
        two_view._hartley_normalize(np.zeros((8, 3)))


def test_degeneracy_check_rejects_nan_with_zero_baseline_points():
    p1 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [np.nan, 0.0]])
    p2 = p1.copy()
    with pytest.raises(TwoViewError):
        two_view.degeneracy_check(p1, p2)


@pytest.mark.parametrize("bad_pts", [
    np.array([[0.0, 0.0], [1.0, np.nan]] * 5),
    np.array([[0.0, 0.0], [1.0, np.inf]] * 5),
    np.ones((10, 3)),
    np.ones((10,)),
    np.ones((10, 2), dtype=bool),
    np.array([[True, 1.0]] * 10, dtype=object),
])
def test_point_pair_guards_reject_invalid_arrays(bad_pts):
    good = np.arange(20.0).reshape(10, 2)
    with pytest.raises(TwoViewError):
        two_view.eight_point_f(bad_pts, good)
    with pytest.raises(TwoViewError):
        two_view.ransac_fundamental(good, bad_pts, iters=5)
    with pytest.raises(TwoViewError):
        two_view.null_control(bad_pts, good, iters=5)
    with pytest.raises(TwoViewError):
        two_view.degeneracy_check(good, bad_pts, iters=5)
    with pytest.raises(TwoViewError):
        two_view.analyze_pair(bad_pts, good, iters=5)
    with pytest.raises(TwoViewError):
        two_view.heldout_validate(good, bad_pts, iters=5, n_repeats=1)


def test_mismatched_lengths_and_too_few_points_fail_closed():
    p10 = np.arange(20.0).reshape(10, 2)
    p8 = np.arange(16.0).reshape(8, 2)
    p7 = np.arange(14.0).reshape(7, 2)
    p3 = np.arange(6.0).reshape(3, 2)
    p5 = np.arange(10.0).reshape(5, 2)

    for fn in (
        two_view.eight_point_f,
        two_view.ransac_fundamental,
        two_view.null_control,
        two_view._homography_ransac,
        two_view.degeneracy_check,
        two_view.analyze_pair,
        two_view.heldout_validate,
    ):
        with pytest.raises(TwoViewError):
            fn(p10, p8)
        with pytest.raises(TwoViewError):
            fn(p5, p3)

    with pytest.raises(TwoViewError):
        two_view.eight_point_f(p7, p7)
    with pytest.raises(TwoViewError):
        two_view.ransac_fundamental(p7, p7)
    with pytest.raises(TwoViewError):
        two_view.null_control(p7, p7)
    with pytest.raises(TwoViewError):
        two_view._homography_ransac(p3, p3)
    with pytest.raises(TwoViewError):
        two_view.degeneracy_check(p3, p3)


def test_sampson_distance_validates_f_and_points():
    p1, p2 = _synthetic_two_view_pairs(10, seed=2)
    F = two_view.eight_point_f(p1, p2)

    with pytest.raises(TwoViewError):
        two_view.sampson_distance(np.eye(4), p1, p2)
    with pytest.raises(TwoViewError):
        two_view.sampson_distance(np.ones((3, 3), dtype=bool), p1, p2)
    bad_f = F.copy()
    bad_f[0, 0] = np.nan
    with pytest.raises(TwoViewError):
        two_view.sampson_distance(bad_f, p1, p2)
    with pytest.raises(TwoViewError):
        two_view.sampson_distance(F, p1, p2[:8])
    with pytest.raises(TwoViewError):
        two_view.sampson_distance(F, np.empty((0, 2)), np.empty((0, 2)))


def test_parameter_validation_fail_closed():
    p1, p2 = _synthetic_two_view_pairs(20, seed=23)

    for bad_thresh in (0.0, -1.0, float("inf"), float("nan"), True):
        with pytest.raises(TwoViewError):
            two_view.ransac_fundamental(p1, p2, threshold_px=bad_thresh, iters=5)
        with pytest.raises(TwoViewError):
            two_view.null_control(p1, p2, threshold_px=bad_thresh, iters=5)
        with pytest.raises(TwoViewError):
            two_view._homography_ransac(p1, p2, threshold_px=bad_thresh, iters=5)
        with pytest.raises(TwoViewError):
            two_view.degeneracy_check(p1, p2, threshold_px=bad_thresh, iters=5)
        with pytest.raises(TwoViewError):
            two_view.heldout_validate(p1, p2, threshold_px=bad_thresh, iters=5, n_repeats=1)
        with pytest.raises(TwoViewError):
            two_view.analyze_pair(p1, p2, threshold_px=bad_thresh, iters=5)

    for bad_iters in (0, -3, 1.5, True, False):
        with pytest.raises(TwoViewError):
            two_view.ransac_fundamental(p1, p2, iters=bad_iters)
        with pytest.raises(TwoViewError):
            two_view.null_control(p1, p2, iters=bad_iters)
        with pytest.raises(TwoViewError):
            two_view._homography_ransac(p1, p2, iters=bad_iters)
        with pytest.raises(TwoViewError):
            two_view.degeneracy_check(p1, p2, iters=bad_iters)
        with pytest.raises(TwoViewError):
            two_view.heldout_validate(p1, p2, iters=bad_iters, n_repeats=1)
        with pytest.raises(TwoViewError):
            two_view.analyze_pair(p1, p2, iters=bad_iters)

    for bad_repeats in (0, -1, 2.0, True):
        with pytest.raises(TwoViewError):
            two_view.heldout_validate(p1, p2, iters=5, n_repeats=bad_repeats)

    for bad_frac in (float("nan"), float("inf"), 0.0, 1.0, -0.1, 1.2, True):
        with pytest.raises(TwoViewError):
            two_view.heldout_validate(p1, p2, train_frac=bad_frac, iters=5, n_repeats=1)

    for bad_floor in (-0.01, float("inf"), float("nan"), True):
        with pytest.raises(TwoViewError):
            two_view.degeneracy_check(p1, p2, disparity_floor_px=bad_floor, iters=10)
    # 边界 0.0 允许
    res_floor0 = two_view.degeneracy_check(p1, p2, disparity_floor_px=0.0, iters=10)
    assert res_floor0["zero_baseline"] is False

    for bad_hratio in (0.0, -0.5, 1.01, float("inf"), float("nan"), True):
        with pytest.raises(TwoViewError):
            two_view.degeneracy_check(p1, p2, homography_ratio=bad_hratio, iters=10)
    # 边界 1.0 允许
    res_hr1 = two_view.degeneracy_check(p1, p2, homography_ratio=1.0, iters=10)
    assert "planar_or_pure_rotation" in res_hr1
