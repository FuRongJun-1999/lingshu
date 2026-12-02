# -*- coding: utf-8 -*-
"""visibility 测试：三态空间（occupied/free/unknown）与 NBV 探索增益。"""
import math
import numpy as np
import pytest

from lingshu.world.recon import three_view as T3
from lingshu.world.recon.reconstruct import visibility as VIS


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
