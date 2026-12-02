# -*- coding: utf-8 -*-
"""world_planner 测试：3D A* 绕障规划、未知区策略与路径平滑。"""
import numpy as np
import pytest

from lingshu.world.recon.reconstruct import visibility as VIS, world_planner as WP


def test_3d_astar_detours_around_wall_and_respects_unknown():
    res = 16
    grid = np.full((res, res, res), VIS.FREE, dtype=np.int8)
    # 在 z=8 处放一堵仅留右侧通道的障碍墙
    grid[:12, :, 7:9] = VIS.OCCUPIED
    bounds = ([0.0, 0.0, 0.0], [3.0, 3.0, 3.0])

    p = WP.plan_3d_path(
        grid, bounds, [0.4, 1.5, 0.4], [0.4, 1.5, 2.6],
        allow_unknown=False, safety_radius_vox=1, smooth=True,
    )
    assert p["ok"], p.get("reason")
    assert p["n_waypoints"] >= 3
    # 路径必须绕过障碍墙（x >= 2.2）且没有任何航点落在障碍墙膨胀区内
    assert float(p["world_path"][:, 0].max()) >= 2.0
    occ_infl = WP.inflate_obstacles(grid == VIS.OCCUPIED, radius_vox=1)
    for g_idx in p["grid_path"]:
        assert not occ_infl[g_idx]

    # 把通道处设为 UNKNOWN：strict 模式必须拒绝，allow_unknown=True 可通过
    grid[12:, :, 7:9] = VIS.UNKNOWN
    p_strict = WP.plan_3d_path(grid, bounds, [0.4, 1.5, 0.4], [0.4, 1.5, 2.6], allow_unknown=False)
    assert p_strict["ok"] is False
    p_opt = WP.plan_3d_path(grid, bounds, [0.4, 1.5, 0.4], [0.4, 1.5, 2.6], allow_unknown=True)
    assert p_opt["ok"] is True


def test_world_planner_validates_inputs():
    with pytest.raises(WP.WorldPlannerError):
        WP.plan_3d_path(np.zeros((4, 4), np.int8), ([0, 0, 0], [1, 1, 1]), [0, 0, 0], [1, 1, 1])
