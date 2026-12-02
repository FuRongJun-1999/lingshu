# -*- coding: utf-8 -*-
"""world_planner · 三态栅格 3D 无碰撞路径规划与安全走廊检查（纯 NumPy）

★ 为什么需要（v0.50 → v0.51）
  `visibility.py` 区分了 `occupied(1) / free(0) / unknown(-1)` 三态空间。
  要让具身智能体在重建出的世界模型中安全移动（包括前往 NBV 探索点），
  需要一个直接在三态栅格上运行的 3D 路径规划器：
    · 支持体素膨胀（安全边距）；
    · 支持「仅走确认自由空间（strict）」或「允许穿越未知区（optimistic）」两种策略；
    · 提供路径碰撞检查与视距（Line-of-Sight）路径拉直优化。
"""
from __future__ import annotations

import heapq
import math
from itertools import product
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .visibility import FREE, OCCUPIED, UNKNOWN

Array = np.ndarray


class WorldPlannerError(ValueError):
    """输入或参数非法。"""


def world_to_grid(
    pt: Sequence[float],
    bounds: Tuple[Sequence[float], Sequence[float]],
    shape: Tuple[int, int, int],
) -> Tuple[int, int, int]:
    """世界坐标 → 最近栅格索引（自动裁剪到边界内）。"""
    p = np.asarray(pt, dtype=np.float64)
    bmin = np.asarray(bounds[0], dtype=np.float64)
    bmax = np.asarray(bounds[1], dtype=np.float64)
    span = bmax - bmin
    norm_p = np.divide(p - bmin, span, out=np.zeros(3), where=span > 0)
    idx = np.round(norm_p * (np.asarray(shape, float) - 1.0)).astype(np.int64)
    return (
        int(np.clip(idx[0], 0, shape[0] - 1)),
        int(np.clip(idx[1], 0, shape[1] - 1)),
        int(np.clip(idx[2], 0, shape[2] - 1)),
    )


def grid_to_world(
    idx: Sequence[int],
    bounds: Tuple[Sequence[float], Sequence[float]],
    shape: Tuple[int, int, int],
) -> Array:
    """栅格索引 → 世界坐标体素中心。"""
    bmin = np.asarray(bounds[0], dtype=np.float64)
    bmax = np.asarray(bounds[1], dtype=np.float64)
    denom = np.maximum(np.asarray(shape, float) - 1.0, 1.0)
    return bmin + (np.asarray(idx, float) / denom) * (bmax - bmin)


def inflate_obstacles(occ: Array, radius_vox: int = 1) -> Array:
    """对占据体素做 3D Chebyshev 膨胀，提供安全碰撞边距。"""
    occ_b = np.asarray(occ, dtype=bool)
    r = int(radius_vox)
    if r <= 0:
        return occ_b.copy()
    nx, ny, nz = occ_b.shape
    out = occ_b.copy()
    pts = np.argwhere(occ_b)
    for ix, iy, iz in pts:
        x0, x1 = max(0, int(ix) - r), min(nx, int(ix) + r + 1)
        y0, y1 = max(0, int(iy) - r), min(ny, int(iy) + r + 1)
        z0, z1 = max(0, int(iz) - r), min(nz, int(iz) + r + 1)
        out[x0:x1, y0:y1, z0:z1] = True
    return out


def _neighbors_26():
    offs = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                offs.append((dx, dy, dz, math.sqrt(dx * dx + dy * dy + dz * dz)))
    return offs


_NEIGHBORS = _neighbors_26()


def _line_clear(
    a: Tuple[int, int, int],
    b: Tuple[int, int, int],
    blocked: Array,
) -> bool:
    """检查线段触及的每个体素，包括仅触及的棱和角。"""
    if blocked[a] or blocked[b]:
        return False
    delta = tuple(y - x for x, y in zip(a, b))
    distance = tuple(abs(d) for d in delta)
    if sum(distance) <= 1:
        return True

    step = tuple(1 if d > 0 else -1 for d in delta)
    # 以整数刻度记录边界穿越时刻，使同时穿过多个面的判定不受舍入影响。
    ticks = math.lcm(*(d for d in distance if d))
    half_step = {axis: ticks // d for axis, d in enumerate(distance) if d}
    next_boundary = half_step.copy()
    cell = list(a)
    while next_boundary:
        first = min(next_boundary.values())
        crossed = [axis for axis, time in next_boundary.items() if time == first]
        offsets = [(0, step[axis]) if axis in crossed else (0,) for axis in range(3)]
        for dx, dy, dz in product(*offsets):
            if blocked[cell[0] + dx, cell[1] + dy, cell[2] + dz]:
                return False
        for axis in crossed:
            cell[axis] += step[axis]
            if cell[axis] == b[axis]:
                del next_boundary[axis]
            else:
                next_boundary[axis] += 2 * half_step[axis]
    return True


def _shortcut_path(
    grid_path: List[Tuple[int, int, int]],
    blocked: Array,
) -> List[Tuple[int, int, int]]:
    """视距剪枝平滑，去除冗余锯齿拐点。"""
    if len(grid_path) <= 2:
        return grid_path
    out = [grid_path[0]]
    i = 0
    while i < len(grid_path) - 1:
        j = len(grid_path) - 1
        while j > i + 1:
            if _line_clear(grid_path[i], grid_path[j], blocked):
                break
            j -= 1
        out.append(grid_path[j])
        i = j
    return out


def plan_3d_path(
    vis_grid: Array,
    bounds: Tuple[Sequence[float], Sequence[float]],
    start_world: Sequence[float],
    goal_world: Sequence[float],
    *,
    allow_unknown: bool = False,
    safety_radius_vox: int = 1,
    smooth: bool = True,
) -> Dict[str, Any]:
    """在三态栅格上执行 26-邻域 3D A* 路径规划。"""
    grid = np.asarray(vis_grid)
    if grid.ndim != 3 or not grid.size:
        raise WorldPlannerError("vis_grid 必须是非空 3D 数组")
    if not np.isin(grid, (FREE, OCCUPIED, UNKNOWN)).all():
        raise WorldPlannerError("vis_grid 包含未定义的体素状态")
    shape = grid.shape
    try:
        limits = np.asarray(bounds, dtype=np.float64)
        endpoints = np.asarray((start_world, goal_world), dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise WorldPlannerError("边界和起终点必须是有限的三维坐标") from exc
    if limits.shape != (2, 3) or endpoints.shape != (2, 3):
        raise WorldPlannerError("边界和起终点必须是有限的三维坐标")
    if not np.isfinite(limits).all() or not np.isfinite(endpoints).all():
        raise WorldPlannerError("边界和起终点必须是有限的三维坐标")
    lower, upper = limits
    with np.errstate(over="ignore"):
        span = upper - lower
    if not np.isfinite(span).all() or (span < 0).any() or ((span == 0) & (np.asarray(shape) > 1)).any():
        raise WorldPlannerError("栅格边界与体素维度不一致")
    if ((endpoints < lower) | (endpoints > upper)).any():
        return {"ok": False, "reason": "起点或终点位于栅格边界外"}

    occ = inflate_obstacles(grid == OCCUPIED, radius_vox=int(safety_radius_vox))
    blocked = occ if allow_unknown else (occ | (grid == UNKNOWN))
    world_bounds = (lower, upper)
    start, goal = (world_to_grid(point, world_bounds, shape) for point in endpoints)
    if blocked[start]:
        return {"ok": False, "reason": "起点位于障碍或禁行区"}
    if blocked[goal]:
        return {"ok": False, "reason": "终点位于障碍或禁行区"}

    def h_fn(a: Tuple[int, int, int]) -> float:
        return math.sqrt((a[0] - goal[0]) ** 2 + (a[1] - goal[1]) ** 2 + (a[2] - goal[2]) ** 2)

    open_heap: List[Tuple[float, float, Tuple[int, int, int]]] = [(h_fn(start), 0.0, start)]
    g_score: Dict[Tuple[int, int, int], float] = {start: 0.0}
    came_from: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
    closed: set = set()
    nx, ny, nz = shape

    found = False
    while open_heap:
        _f, g, cur = heapq.heappop(open_heap)
        if cur == goal:
            found = True
            break
        if cur in closed:
            continue
        closed.add(cur)
        cx, cy, cz = cur
        for dx, dy, dz, step_c in _NEIGHBORS:
            qx, qy, qz = cx + dx, cy + dy, cz + dz
            if not (0 <= qx < nx and 0 <= qy < ny and 0 <= qz < nz):
                continue
            nxt = (qx, qy, qz)
            if nxt in closed or not _line_clear(cur, nxt, blocked):
                continue
            ng = g + step_c
            if ng < g_score.get(nxt, float("inf")):
                g_score[nxt] = ng
                came_from[nxt] = cur
                heapq.heappush(open_heap, (ng + h_fn(nxt), ng, nxt))

    if not found:
        return {"ok": False, "reason": "未找到无碰撞路径"}

    raw_path = [goal]
    cur = goal
    while cur in came_from:
        cur = came_from[cur]
        raw_path.append(cur)
    raw_path.reverse()

    final_grid = _shortcut_path(raw_path, blocked) if smooth else raw_path
    world_pts = np.asarray([grid_to_world(idx, world_bounds, shape) for idx in final_grid], dtype=np.float64)
    length = float(np.sum(np.linalg.norm(np.diff(world_pts, axis=0), axis=1))) if len(world_pts) > 1 else 0.0
    return {
        "ok": True,
        "grid_path": final_grid,
        "world_path": world_pts,
        "n_waypoints": len(world_pts),
        "path_length_m": round(length, 4),
    }
