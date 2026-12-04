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



@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("goal", [(1, 1, 0), (1, 1, 1)])
def test_path_cannot_cross_an_occupied_edge_or_corner(smooth, goal):
    start = (0, 0, 0)
    grid = np.full((2, 2, 2), VIS.OCCUPIED, dtype=np.int8)
    grid[start] = grid[goal] = VIS.FREE

    result = WP.plan_3d_path(
        grid, (start, (1, 1, 1)), start, goal, safety_radius_vox=0, smooth=smooth,
    )

    assert result["ok"] is False


def test_smoothing_cannot_shortcut_across_an_occupied_edge():
    start, goal = (0, 0, 0), (2, 2, 0)
    grid = np.full((3, 3, 1), VIS.FREE, dtype=np.int8)
    grid[0, 1, 0] = VIS.OCCUPIED

    result = WP.plan_3d_path(grid, (start, goal), start, goal, safety_radius_vox=0)

    assert result["ok"]
    assert result["grid_path"][0] == start
    assert result["grid_path"][-1] == goal
    assert result["n_waypoints"] >= 3


@pytest.mark.parametrize(
    ("start", "goal"), [((-0.1, 0, 0), (1, 1, 1)), ((0, 0, 0), (1, 1.1, 1))],
)
def test_path_rejects_outside_endpoints(start, goal):
    grid = np.full((2, 2, 2), VIS.FREE, dtype=np.int8)

    result = WP.plan_3d_path(grid, ((0, 0, 0), (1, 1, 1)), start, goal)

    assert result["ok"] is False


def test_path_rejects_voxel_values_that_alias_free():
    grid = np.full((2, 2, 2), VIS.FREE, dtype=np.int16)
    grid[1, :, :] = 256

    with pytest.raises(WP.WorldPlannerError):
        WP.plan_3d_path(grid, ((0, 0, 0), (1, 1, 1)), (0, 0, 0), (1, 1, 1))


@pytest.mark.parametrize("radius", [0, 1, 2, 3, 5, 12])
def test_separable_inflation_matches_chebyshev_distance(radius):
    rng = np.random.default_rng(51)
    for shape in ((1, 8, 5), (9, 11, 7)):
        occupied = rng.random(shape) < .04
        occupied[0, 0, 0] = True
        original = occupied.copy()
        coords = np.indices(shape).transpose(1, 2, 3, 0)
        expected = np.zeros(shape, dtype=bool)
        for cell in np.argwhere(occupied):
            expected |= np.abs(coords - cell).max(axis=-1) <= radius
        assert np.array_equal(WP.inflate_obstacles(occupied, radius), expected)
        assert np.array_equal(occupied, original)


def test_ranked_goals_search_a_disconnected_component_only_once(monkeypatch):
    grid = np.full((11, 5, 3), VIS.FREE, dtype=np.int8)
    grid[5, :, :] = VIS.UNKNOWN
    goals = [(x, 2, 1) for x in range(6, 11)] + [(3, 2, 1)]
    searches = []
    original = WP._search_grid
    def counted(blocked, start, goal, smooth):
        searches.append(goal)
        return original(blocked, start, goal, smooth)

    monkeypatch.setattr(WP, "_search_grid", counted)
    route = WP.plan_first_reachable_path(grid, ((0, 0, 0), (10, 4, 2)), (0, 2, 1), goals)
    assert route["goal_index"] == 5 and route["grid_path"][-1] == goals[5]
    assert searches == [goals[0], goals[5]]


@pytest.mark.parametrize("endpoint", ["start", "goal"])
@pytest.mark.parametrize("touching", [(1, 0, 0), (1, 1, 0), (1, 1, 1)])
def test_exact_route_endpoint_respects_faces_edges_and_corners(endpoint, touching):
    grid = np.full((4, 4, 4), VIS.FREE, dtype=np.int8)
    grid[touching] = VIS.OCCUPIED
    bounds = ((0, 0, 0), (3, 3, 3))
    contact = tuple(.5 * axis for axis in touching)
    safe = (0., 0., 0.)
    start, goal = (contact, safe) if endpoint == "start" else (safe, contact)
    assert not WP.plan_3d_path(grid, bounds, start, goal, safety_radius_vox=0)["ok"]
    near = tuple(.49 * axis for axis in touching)
    start, goal = (near, safe) if endpoint == "start" else (safe, near)
    assert WP.plan_3d_path(grid, bounds, start, goal, safety_radius_vox=0)["ok"]


def test_ranked_route_skips_a_goal_touching_unknown_space():
    grid = np.full((7, 7, 7), VIS.FREE, dtype=np.int8)
    grid[3:, :, :] = VIS.UNKNOWN
    bounds = ((0, 0, 0), (6, 6, 6))
    contact, clear = (2.5, 3, 2), (2., 3, 2)
    start = (1, 3, 1)
    strict = WP.plan_first_reachable_path(grid, bounds, start, [contact, clear])
    assert strict["ok"] and strict["goal_index"] == 1
    optimistic = WP.plan_first_reachable_path(grid, bounds, start, [contact, clear], allow_unknown=True)
    assert optimistic["ok"] and optimistic["goal_index"] == 0
