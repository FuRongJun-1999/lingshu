# -*- coding: utf-8 -*-
"""visibility 测试：三态空间（occupied/free/unknown）与 NBV 探索增益。"""
import math
import numpy as np
import pytest

from lingshu.world.recon import three_view as T3
from lingshu.world.recon.reconstruct import visibility as VIS


def test_registered_depth_distinguishes_surface_occlusion_and_unknown_rays():
    grid = np.full((5, 5, 7), VIS.UNKNOWN, dtype=np.int8)
    bounds = ((-0.2, -0.2, 0.7), (0.2, 0.2, 1.3))
    k = T3.intrinsics(10., 9., 9., principal_point=(4., 4.))
    pose = (np.eye(3), np.zeros(3))
    depth = np.ones((9, 9), dtype=np.float32)
    depth[3, 4] = np.nan
    depth[5, 4] = 0
    result = VIS.integrate_registered_depth(grid, bounds, k, pose, depth)
    assert np.all(grid == VIS.UNKNOWN)
    assert result[2, 2, :].tolist() == [0, 0, 0, 1, -1, -1, -1]
    assert result[2, 3, 3] == result[2, 1, 3] == VIS.UNKNOWN
    depth.fill(2.0)
    updated = VIS.integrate_registered_depth(result, bounds, k, pose, depth)
    assert updated[2, 2, 3] == VIS.OCCUPIED
    assert updated[2, 3, 3] == VIS.FREE
    assert result[2, 3, 3] == VIS.UNKNOWN


def test_registered_depth_respects_pose_and_rejects_wrong_units_or_grid():
    grid = np.full((4, 4, 5), VIS.UNKNOWN, dtype=np.int8)
    bounds = ((0, 0, 0.5), (0.3, 0.3, 0.9))
    k = T3.intrinsics(10., 5., 5., principal_point=(2., 2.))
    pose = (np.eye(3), np.array([-0.1, -0.1, 0.2]))
    depth = np.full((5, 5), np.nan)
    depth[2, 2] = 1.0
    result = VIS.integrate_registered_depth(grid, bounds, k, pose, depth)
    assert result[1, 1, 3] == VIS.OCCUPIED and result[0, 0, 3] == VIS.UNKNOWN
    for bad in (np.zeros((1, 1), np.uint16), np.zeros((2, 2, 1)), np.ma.masked_array(depth)):
        with pytest.raises(VIS.VisibilityError):
            VIS.integrate_registered_depth(grid, bounds, k, pose, bad)
    for slack in (-1, float("nan"), True):
        with pytest.raises(VIS.VisibilityError):
            VIS.integrate_registered_depth(grid, bounds, k, pose, depth, sensor_margin_m=slack)


def _rot_y(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def test_visibility_occlusion_and_next_best_view():
    # 场景中心有一个遮挡方块，相机 0 从正面 (z=-3) 观察：
    # 方块前方应为 free，方块后方（被遮挡区域）应保留为 unknown
    res = 16
    occ = np.zeros((res, res, res), dtype=bool)
    occ[6:10, 6:10, 6:9] = True
    bounds = ([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0])
    K = T3.intrinsics(180.0, 160.0, 120.0)
    poses = {0: (np.eye(3), np.array([0.0, 0.0, 0.0]))}

    vis = VIS.compute_visibility_grid(occ, bounds, K, poses, (160, 120), ray_stride=8, n_steps=32)
    assert vis["ok"]
    assert vis["n_free"] > 0
    assert vis["n_unknown"] > 0
    # 遮挡物正后方中心应为 unknown (-1)
    assert vis["grid"][8, 8, 12] == VIS.UNKNOWN

    # 候选视角 0：原地重复（增益低）；候选视角 1：绕到背面 (z=6, 看向 -z)（增益高）
    R_back = _rot_y(180.0)
    t_back = -R_back @ np.array([0.0, 0.0, 6.0])
    nbv = VIS.score_next_best_view(
        vis["grid"], bounds, K,
        [(np.eye(3), np.zeros(3)), (R_back, t_back)],
        (160, 120),
    )
    assert nbv["ok"]
    assert nbv["best_index"] == 1
    assert nbv["scores"][1] > nbv["scores"][0]


def test_visibility_validates_inputs():
    with pytest.raises(VIS.VisibilityError):
        VIS.compute_visibility_grid(np.zeros((4, 4), bool), ([0, 0, 0], [1, 1, 1]), np.eye(3), {}, (64, 64))
    with pytest.raises(VIS.VisibilityError):
        VIS.score_next_best_view(np.zeros((4, 4, 4), np.int8), ([0, 0, 0], [1, 1, 1]), np.eye(3), [], (64, 64))
