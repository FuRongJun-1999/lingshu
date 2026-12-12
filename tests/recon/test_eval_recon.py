# -*- coding: utf-8 -*-
"""eval_recon 单元与守卫测试：正向往返 + 非有限数/bool/非正尺度 fail-closed。"""
import math

import numpy as np
import pytest

from lingshu.world.recon import camera_spec, eval_recon, scenes


# --------------------------------------------------------------------------
# 正向往返
# --------------------------------------------------------------------------


def test_summarize_roundtrip_and_none_handling():
    assert eval_recon.summarize([]) is None
    assert eval_recon.summarize([None, None]) is None
    res = eval_recon.summarize([1.0, None, 3.0, 2.0, 10.0])
    assert res == {"mean": 4.0, "p90": 10.0, "max": 10.0, "n": 4}


def test_pose_error_roundtrip_and_angle_wraparound():
    est = {"extrinsics": {"eye": [1.0, 2.0, 3.0], "yaw_deg": 359.0, "pitch_deg": 0.0, "roll_deg": 0.0}}
    gt = {"extrinsics": {"eye": [1.0, 2.0, 4.0], "yaw_deg": 1.0, "pitch_deg": -3.0, "roll_deg": 0.0}}
    err = eval_recon.pose_error(est, gt)
    assert err["trans_cm"] == pytest.approx(100.0)
    assert err["rot_deg"] == pytest.approx(3.0)

    with pytest.raises(ValueError, match="extrinsics"):
        eval_recon.pose_error({"basis": np.eye(3)}, gt)


def test_reprojection_rmse_roundtrip():
    cam = camera_spec.from_camera_spec(
        sensor="fullframe", lens_mm=36, resolution=(640, 480),
        eye=(0.0, 0.0, 0.0), yaw_deg=0.0, pitch_deg=0.0,
    )
    pts = [(0.0, 0.0, 5.0), (1.0, -0.5, 6.0)]
    gt_px = [scenes.project(cam, p, 640, 480)[:2] for p in pts]
    assert eval_recon.reprojection_rmse(cam, pts, gt_px) == pytest.approx(0.0)
    assert eval_recon.reprojection_rmse(cam, [(0.0, 0.0, -2.0)], [(320.0, 240.0)]) is None


def test_depth_absrel_point_error_bbox_iou_and_trajectory():
    assert eval_recon.depth_absrel([], []) is None
    assert eval_recon.depth_absrel([1.0], [0.0]) is None
    assert eval_recon.depth_absrel([1.5, 2.0, 9.0], [1.0, 4.0, -1.0]) == pytest.approx(0.5)

    pts_err = eval_recon.point_error_m([(0.0, 0.0, 0.0), (1.0, 2.0, 2.0)], [(0.0, 3.0, 4.0), (1.0, 2.0, 2.0)])
    assert pts_err == pytest.approx([5.0, 0.0])

    assert eval_recon.bbox_iou([0, 0, 2, 2], [1, 1, 3, 3]) == pytest.approx(1.0 / 7.0, abs=1e-6)
    assert eval_recon.bbox_iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0
    assert eval_recon.bbox_iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0

    assert eval_recon.trajectory_errors([], []) == {"ade_m": None, "fde_m": None}
    traj = eval_recon.trajectory_errors([(0.0, 0.0, 0.0), (3.0, 4.0, 0.0)], [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])
    assert traj == {"ade_m": 2.5, "fde_m": 5.0}


def test_umeyama_and_alignment_report_roundtrips():
    src = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    theta = math.radians(30.0)
    rot_z = np.array([
        [math.cos(theta), -math.sin(theta), 0.0],
        [math.sin(theta), math.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    t_gt = np.array([1.5, -2.0, 0.5])
    dst = 2.0 * (src @ rot_z.T) + t_gt

    s, R, t, aligned = eval_recon.umeyama(src, dst, with_scale=True)
    assert s == pytest.approx(2.0)
    assert R == pytest.approx(rot_z, abs=1e-9)
    assert t == pytest.approx(t_gt, abs=1e-9)
    assert aligned == pytest.approx(dst, abs=1e-9)

    s_fix, _, _, aligned_fix = eval_recon.umeyama(src, dst, fixed_scale=2.0)
    assert s_fix == pytest.approx(2.0)
    assert aligned_fix == pytest.approx(dst, abs=1e-9)

    s_noscale, _, _, _ = eval_recon.umeyama(src, src + [1.0, 2.0, 3.0], with_scale=False)
    assert s_noscale == pytest.approx(1.0)

    rep_small = eval_recon.alignment_report(src[:2], dst[:2])
    assert rep_small["s_used"] is None and rep_small["n"] == 2 and "点数不足" in rep_small["reason"]

    coincident = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    rep_deg = eval_recon.alignment_report(coincident, dst[:3])
    assert rep_deg["s_used"] is None and "退化" in rep_deg["reason"]


def test_eval_report_roundtrip_and_check():
    rep = eval_recon.EvalReport(bench="recon3d", baseline_commit="abc123")
    rep.add_scene("s1", {"pose_rot_deg": 0.5, "point_err_m": [0.1, None, 0.3]})
    rep.add_scene("s2", {}, failure="triangulation failed")
    doc = rep.to_doc()
    assert doc["schema"] == eval_recon.EVAL_SCHEMA
    assert doc["n_scenes"] == 1
    assert doc["failures"] == [{"scene": "s2", "reason": "triangulation failed"}]
    assert doc["pose_rot_deg"]["mean"] == pytest.approx(0.5)
    assert doc["point_err_m"]["mean"] == pytest.approx(0.2)
    assert doc["depth_absrel"] is None

    ok_res = rep.check({"pose_rot_deg": 1.0})
    assert ok_res["ok"] is True

    miss_res = rep.check({"pose_rot_deg": 1.0, "depth_absrel": 0.5})
    assert miss_res["ok"] is False
    assert miss_res["rows"]["depth_absrel"]["value"] is None


# --------------------------------------------------------------------------
# Fail-closed 守卫测试
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad_values", [
    [True, False],
    [1.0, False],
    [np.bool_(True)],
    [float("nan")],
    [1.0, float("inf")],
    [float("-inf")],
    ["not-a-number"],
])
def test_summarize_rejects_bool_non_finite_and_non_numeric(bad_values):
    with pytest.raises(ValueError):
        eval_recon.summarize(bad_values)


@pytest.mark.parametrize("pred_z,gt_z", [
    ([float("nan")], [1.0]),
    ([1.0], [float("nan")]),
    ([float("inf")], [1.0]),
    ([float("nan")], [-1.0]),
    ([True], [1.0]),
    ([1.0], [False]),
    ([1.0, 2.0], [1.0]),
])
def test_depth_absrel_rejects_bool_non_finite_and_length_mismatch(pred_z, gt_z):
    with pytest.raises(ValueError):
        eval_recon.depth_absrel(pred_z, gt_z)


@pytest.mark.parametrize("fixed_scale", [-2.0, 0.0, -0.0, float("nan"), float("inf"), float("-inf"), True, False, "2.0", "bad"])
def test_umeyama_rejects_invalid_fixed_scale(fixed_scale):
    pts = np.eye(3)
    with pytest.raises(ValueError):
        eval_recon.umeyama(pts, pts, fixed_scale=fixed_scale)
    with pytest.raises(ValueError):
        eval_recon.alignment_report(pts, pts, fixed_scale=fixed_scale)


def test_umeyama_rejects_non_finite_and_bool_point_clouds():
    eye = np.eye(3)
    bad_nan = np.array([[float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    bad_inf = np.array([[float("inf"), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError):
        eval_recon.umeyama(bad_nan, eye)
    with pytest.raises(ValueError):
        eval_recon.umeyama(eye, bad_inf)
    # 即使 n < 3，非有限点云也必须 fail-closed
    with pytest.raises(ValueError):
        eval_recon.umeyama(bad_nan[:2], eye[:2])
    with pytest.raises(ValueError):
        eval_recon.umeyama(np.array([[True, False, False], [False, True, False], [False, False, True]]), eye)
    with pytest.raises(ValueError):
        eval_recon.umeyama([[True, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], eye)


@pytest.mark.parametrize("est,gt", [
    ({"extrinsics": {"eye": [float("nan"), 0, 0]}}, {"extrinsics": {"eye": [0, 0, 0]}}),
    ({"extrinsics": {"eye": [True, 0, 0]}}, {"extrinsics": {"eye": [0, 0, 0]}}),
    ({"extrinsics": {"eye": [0, 0, 0], "yaw_deg": float("inf")}}, {"extrinsics": {"eye": [0, 0, 0]}}),
    ({"extrinsics": {"eye": [0, 0, 0], "pitch_deg": False}}, {"extrinsics": {"eye": [0, 0, 0]}}),
    ({"extrinsics": {"eye": [0, 0]}}, {"extrinsics": {"eye": [0, 0, 0]}}),
])
def test_pose_error_rejects_bool_non_finite_and_dim_mismatch(est, gt):
    with pytest.raises(ValueError):
        eval_recon.pose_error(est, gt)


@pytest.mark.parametrize("a,b", [
    ([True, 0, 1, 1], [0, 0, 1, 1]),
    ([0, 0, 1, 1], [0, False, 1, 1]),
    ([float("nan"), 0, 1, 1], [0, 0, 1, 1]),
    ([0, 0, float("inf"), 1], [0, 0, 1, 1]),
    ([0, 0, 1], [0, 0, 1, 1]),
])
def test_bbox_iou_rejects_bool_non_finite_and_wrong_length(a, b):
    with pytest.raises(ValueError):
        eval_recon.bbox_iou(a, b)


def test_other_metrics_and_eval_report_reject_bool_and_non_finite():
    cam = camera_spec.from_camera_spec(
        sensor="fullframe", lens_mm=36, resolution=(640, 480),
        eye=(0.0, 0.0, 0.0),
    )
    with pytest.raises(ValueError):
        eval_recon.reprojection_rmse(cam, [(float("nan"), 0.0, 5.0)], [(320.0, 240.0)])
    with pytest.raises(ValueError):
        eval_recon.reprojection_rmse(cam, [(0.0, 0.0, 5.0)], [(True, 240.0)])

    with pytest.raises(ValueError):
        eval_recon.point_error_m([(True, 0.0, 0.0)], [(0.0, 0.0, 0.0)])
    with pytest.raises(ValueError):
        eval_recon.point_error_m([(0.0, float("nan"), 0.0)], [(0.0, 0.0, 0.0)])

    with pytest.raises(ValueError):
        eval_recon.trajectory_errors([(False, 0.0, 0.0)], [(0.0, 0.0, 0.0)])
    with pytest.raises(ValueError):
        eval_recon.trajectory_errors([(0.0, float("inf"), 0.0)], [(0.0, 0.0, 0.0)])

    rep = eval_recon.EvalReport()
    with pytest.raises(ValueError):
        rep.add_scene("s_bad_bool", {"pose_rot_deg": True})
    with pytest.raises(ValueError):
        rep.add_scene("s_bad_nan", {"point_err_m": [0.1, float("nan")]})
