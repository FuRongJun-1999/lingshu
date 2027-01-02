# -*- coding: utf-8 -*-
"""visibility · 三态空间可见性（Occupied/Free/Unknown）与 NBV 探索评分（纯 NumPy）

★ 为什么需要（v0.47 → v0.48）
  体素占据网格只给出「哪里有物体（occupied）」，没有区分「确认畅通的自由空间（free）」
  与「被遮挡/尚未观测的未知盲区（unknown）」。
  三态栅格（1=occupied, 0=free, -1=unknown）默认用三维 DDA 逐体素构建，
  候选视角的信息增益（Next-Best-View, NBV）默认用固定步数采样。两者均可切换遍历方式。
"""
from __future__ import annotations

import math
from itertools import product
from typing import Any, Dict, Iterator, Mapping, Sequence, Tuple

import numpy as np

Array = np.ndarray
Cell = Tuple[int, int, int]

UNKNOWN = -1
FREE = 0
OCCUPIED = 1


class VisibilityError(ValueError):
    """输入或参数非法。"""


def _array(value: Any, name: str, *, allow_bool: bool = False) -> Array:
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VisibilityError(f"{name} 必须是规则数组") from exc
    # 混合序列中的 bool 在 NumPy 推断 dtype 时会被转成 0/1。
    if not allow_bool and not isinstance(value, np.ndarray) and any(
            isinstance(x, (bool, np.bool_)) for x in np.asarray(value, dtype=object).flat):
        raise VisibilityError(f"{name} 不接受布尔值")
    return raw


def _numbers(value: Any, name: str, shape: Tuple[int, ...]) -> Array:
    raw = _array(value, name)
    if raw.shape != shape or raw.dtype.kind not in "iuf":
        raise VisibilityError(f"{name} 必须是形状为 {shape} 的有限实数数组")
    arr = raw.astype(np.float64, copy=False)
    if not np.isfinite(arr).all():
        raise VisibilityError(f"{name} 必须是有限实数")
    return arr


def _validate_inputs(
    bounds: Tuple[Sequence[float], Sequence[float]], K: Array, image_size: Sequence[float],
    ray_stride: int, n_steps: int, traversal: str,
) -> Tuple[Array, Array, Array, Array, int, int, str]:
    if not isinstance(traversal, str) or traversal not in ("dda", "march"):
        raise VisibilityError('traversal 必须是 "dda" 或 "march"')
    for name, value in (("ray_stride", ray_stride), ("n_steps", n_steps)):
        if (isinstance(value, (bool, np.bool_, np.timedelta64))
                or not isinstance(value, (int, np.integer)) or value < 1):
            raise VisibilityError(f"{name} 必须是正整数")
    bmin, bmax = _numbers(bounds, "bounds", (2, 3))
    with np.errstate(over="ignore"):
        span = bmax - bmin
    if not np.isfinite(span).all() or (span <= 0.0).any():
        raise VisibilityError("bounds 各轴跨度必须是有限正数")
    K = _numbers(K, "K", (3, 3))
    if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
        raise VisibilityError("K 的 fx 和 fy 必须 > 0")
    size = _numbers(image_size, "image_size", (2,))
    if (size <= 0.0).any():
        raise VisibilityError("image_size 的宽高必须 > 0")
    return bmin, span, K, size, int(ray_stride), int(n_steps), traversal


def _validate_pose(pose: Tuple[Array, Array]) -> Tuple[Array, Array]:
    try:
        R, t = pose
    except (TypeError, ValueError) as exc:
        raise VisibilityError("相机位姿必须是 (R, t)") from exc
    R = _numbers(R, "R", (3, 3))
    t = _numbers(t, "t", (3,))
    with np.errstate(over="ignore", invalid="ignore"):
        if (not np.allclose(R.T @ R, np.eye(3), atol=1e-5, rtol=0.0)
                or abs(float(np.linalg.det(R)) - 1.0) > 1e-4):
            raise VisibilityError("R 必须是行列式为 +1 的正交旋转矩阵")
        origin = -R.T @ t
    if not np.isfinite(origin).all():
        raise VisibilityError("相机中心必须有限")
    return R, origin


def _ray_directions_world(
    K: Array,
    R: Array,
    image_size: Sequence[float],
    stride: int,
) -> Array:
    """生成相机稀疏采样像素在世界系下的单位射线方向 (N_rays, 3)（y-up 口径）。"""
    w, h = int(image_size[0]), int(image_size[1])
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    def pixels(length: int) -> Array:
        if stride // 2 >= length:  # 小图仍采样一个中心像素
            return np.array([length // 2], dtype=np.float64)
        return np.arange(stride // 2, length, stride, dtype=np.float64)

    uu, vv = np.meshgrid(pixels(w), pixels(h))
    # 归一化前乘同一正因子，避免除以极小焦距时溢出。
    z = min(fx, fy, 1.0)
    dx = (uu.ravel() - cx) * (z / fx)
    dy = (cy - vv.ravel()) * (z / fy)
    dirs_cam = np.column_stack([dx, dy, np.full_like(dx, z)])
    dirs_cam /= np.hypot(np.hypot(dx, dy), z)[:, None]
    return dirs_cam @ R  # cam->world is R^T => row @ R


def _ray_contacts(
    origin: Sequence[float], direction: Sequence[float], span: Sequence[float], shape: Cell,
) -> Iterator[Tuple[Cell, ...]]:
    """Amanatides–Woo 遍历，按同一时刻接触的体素分组。原点已平移到包围盒坐标系。"""
    # 与 [0, span] 的三个 slab 求交，裁掉相机背后的部分。
    t_start, t_exit = 0.0, math.inf
    step = [0, 0, 0]
    for axis, d in enumerate(direction):
        o = origin[axis]
        if abs(d) < 1e-12:
            if not 0.0 <= o <= span[axis]:
                return
            continue
        step[axis] = 1 if d > 0.0 else -1
        t0, t1 = -o / d, (span[axis] - o) / d
        t_start = max(t_start, min(t0, t1))
        t_exit = min(t_exit, max(t0, t1))
        if not math.isfinite(t_start) or t_exit < t_start - 4 * math.ulp(t_start):
            return

    # dense_voxel 和 world_planner 把上下界放在首末体素中心，内部面位于半整数处。
    cell = [0, 0, 0]
    contact = [(0,)] * 3
    t_max = [math.inf] * 3
    t_delta = [math.inf] * 3
    time_error = [0.0] * 3
    for axis, n in enumerate(shape):
        if n == 1:
            continue
        p = origin[axis] + (t_start * direction[axis] if step[axis] else 0.0)
        q = min(max(p / span[axis], 0.0), 1.0) * (n - 1)
        lo = math.floor(q)
        q_error = 4 * math.ulp(max(1.0, q))
        if step[axis]:
            # 从盒外入射时还需计入射线与 slab 求交的时间舍入误差。
            q_error += 8 * math.ulp(t_start) * abs(direction[axis]) / span[axis] * (n - 1)
        if lo + 1 < n and abs(q - lo - 0.5) <= q_error:
            # 从内部面出发时两侧都接触。沿面平行行进时全程保留两侧。
            contact[axis] = (lo, lo + 1)
            cell[axis] = lo + int(step[axis] > 0)
            q = lo + 0.5
        else:
            cell[axis] = round(q)
            contact[axis] = (cell[axis],)
        if step[axis]:
            t_delta[axis] = span[axis] / (n - 1) / abs(direction[axis])
            t_max[axis] = (0.5 + step[axis] * (cell[axis] - q)) * t_delta[axis]
            # 起点的格坐标舍入误差会按该轴的穿越时长放大，尤其在斜入射时。
            time_error[axis] = 4 * math.ulp(max(1.0, q)) * t_delta[axis]

    yield tuple(product(*contact))
    for axis in range(3):
        if step[axis]:
            contact[axis] = (cell[axis],)

    # 相对入射点计时，用首次穿越时间加整步数避免长射线的累积误差。
    first = t_max.copy()
    crossings = [0, 0, 0]
    while True:
        t = min(t_max)
        if not math.isfinite(t):
            return
        tol = time_error[t_max.index(t)] + 8 * math.ulp(max(t_start, t))
        if t > t_exit - t_start + tol:
            return
        # 棱/角处检查所有相邻格，保持六连通，也防止从障碍物角上穿过。
        axes = [a for a in range(3) if t_max[a] - t <= tol + time_error[a]]
        for a in axes:
            prev = cell[a]
            cell[a] += step[a]
            if not 0 <= cell[a] < shape[a]:
                return
            contact[a] = (prev, cell[a]) if len(axes) > 1 else (cell[a],)
            crossings[a] += 1
            t_max[a] = first[a] + crossings[a] * t_delta[a]
        yield tuple(product(*contact))
        if len(axes) > 1:
            for a in axes:
                contact[a] = (cell[a],)


def _march_unknown(grid: Array, offset: Array, directions: Array, span: Array,
                   n_steps: int) -> Iterator[Cell]:
    """按固定步数均匀采样，只保留每条射线上首次采到障碍物之前的未知体素。"""
    # 使用盒内坐标，避免世界坐标下两端点相加溢出。极大距离下按同一比例缩放
    # 空间和起始步长，为对角线长度、相机偏移和盒外采样点留出浮点余量。
    start = 0.05
    if max(np.max(np.abs(offset)), np.max(span)) > np.finfo(float).max / 8:
        offset, span, start = offset / 8, span / 8, start / 8
        if (span == 0).any():
            raise VisibilityError("bounds 各轴跨度相差过大，无法采样")
    max_diag = math.hypot(*span) + math.hypot(*(offset - 0.5 * span))
    ts = np.linspace(start, max_diag, n_steps)
    last = np.array(grid.shape) - 1

    # 分批限制临时数组大小。只对盒内点做归一化和取整，避免盒外点溢出。
    batch_size = max(1, 65536 // n_steps)
    for i in range(0, len(directions), batch_size):
        pts = offset + directions[i:i + batch_size, None, :] * ts[None, :, None]
        inside = np.all((pts >= 0.0) & (pts <= span), axis=2)
        cells = np.rint(pts[inside] / span * last).astype(np.intp)
        states = grid[tuple(cells.T)]
        hits = np.zeros_like(inside)
        hits[inside] = states == OCCUPIED
        blocked = np.logical_or.accumulate(hits, axis=1)
        visible = (states == UNKNOWN) & ~blocked[inside]
        yield from map(tuple, cells[visible].tolist())


def _visible_unknown(grid: Array, pose: Tuple[Array, Array], bmin: Array, span: Array,
                     K: Array, size: Array, stride: int, n_steps: int,
                     traversal: str) -> Iterator[Cell]:
    """雕刻与 NBV 共用相机校验和遍历逻辑。"""
    R, origin = _validate_pose(pose)
    directions = _ray_directions_world(K, R, size, stride)
    with np.errstate(over="ignore"):
        offset = origin - bmin
    if not np.isfinite(offset).all():
        raise VisibilityError("相机中心相对 bounds 的偏移超出浮点范围")
    if traversal == "march":
        yield from _march_unknown(grid, offset, directions, span, n_steps)
        return
    local = offset.tolist()
    extent = span.tolist()
    for d in directions:
        for cells in _ray_contacts(local, d.tolist(), extent, grid.shape):
            if any(grid[cell] == OCCUPIED for cell in cells):
                break
            for cell in cells:
                if grid[cell] == UNKNOWN:
                    yield cell


def compute_visibility_grid(
    occupied: Array,
    bounds: Tuple[Sequence[float], Sequence[float]],
    K: Array,
    poses: Dict[int, Tuple[Array, Array]],
    image_size: Sequence[float],
    *,
    ray_stride: int = 12,
    n_steps: int = 40,
    traversal: str = "dda",
) -> Dict[str, Any]:
    """构建三态可见性网格。默认 "dda" 逐体素遍历，"march" 每条射线均匀采样 n_steps 点。"""
    occ = _array(occupied, "occupied", allow_bool=True)
    if occ.ndim != 3 or not occ.size or occ.dtype.kind not in "biuf" or not np.isfinite(occ).all():
        raise VisibilityError("occupied 必须是非空 3D 占据数组")
    if not isinstance(poses, Mapping):
        raise VisibilityError("poses 必须是视角到位姿的映射")
    inputs = _validate_inputs(bounds, K, image_size, ray_stride, n_steps, traversal)
    grid = np.full(occ.shape, UNKNOWN, dtype=np.int8)
    grid[occ.astype(bool, copy=False)] = OCCUPIED
    for pose in poses.values():
        for cell in _visible_unknown(grid, pose, *inputs):
            grid[cell] = FREE

    n_free = int(np.count_nonzero(grid == FREE))
    n_unknown = int(np.count_nonzero(grid == UNKNOWN))
    return {
        "ok": True,
        "grid": grid,
        "n_occupied": grid.size - n_free - n_unknown,
        "n_free": n_free,
        "n_unknown": n_unknown,
        "free_frac": round(n_free / grid.size, 4),
        "unknown_frac": round(n_unknown / grid.size, 4),
    }


def integrate_registered_depth(
    vis_grid: Array,
    bounds: Tuple[Sequence[float], Sequence[float]],
    K: Array,
    pose: Tuple[Array, Array],
    depth_m: Array,
    *,
    sensor_margin_m: float = 0.01,
) -> Array:
    """Fuse one aligned optical-axis depth image into a copy of a static metric grid.

    The camera uses +y up. Sample voxel centers in the rectified image. Nonpositive
    or missing returns and points behind the surface supply no free-space evidence.
    """
    grid = _array(vis_grid, "vis_grid")
    if grid.ndim != 3 or min(grid.shape) < 2 or grid.dtype.kind not in "iu":
        raise VisibilityError("三态栅格的每个轴至少需要两个整数采样点")
    if not np.isin(grid, (UNKNOWN, FREE, OCCUPIED)).all():
        raise VisibilityError("vis_grid 包含未定义的体素状态")
    if (not isinstance(depth_m, np.ndarray) or np.ma.isMaskedArray(depth_m)
            or depth_m.ndim != 2 or not depth_m.size or depth_m.dtype.kind != "f"):
        raise VisibilityError("depth_m 须为以米计的二维浮点深度图")
    height, width = depth_m.shape
    lower, span, intrinsics, *_ = _validate_inputs(bounds, K, (width, height), 1, 1, "march")
    if (intrinsics[0, 1] != 0 or intrinsics[1, 0] != 0
            or not np.array_equal(intrinsics[2], [0., 0., 1.])):
        raise VisibilityError("需已校正、无偏斜的相机内参")
    rotation, origin = _validate_pose(pose)
    slack = float(_numbers(sensor_margin_m, "sensor_margin_m", ()))
    if slack < 0:
        raise VisibilityError("sensor_margin_m 必须非负")
    spacing = span / (np.asarray(grid.shape) - 1)
    margin = math.hypot(*spacing) / 2 + slack
    if not math.isfinite(margin):
        raise VisibilityError("体素范围超出浮点表示")
    output = np.array(grid, dtype=np.int8, order="C", copy=True)
    flat = output.reshape(-1)
    # Bound projection scratch space independently of the map size.
    for start in range(0, grid.size, 32768):
        indices = np.arange(start, min(start + 32768, grid.size))
        cells = np.column_stack(np.unravel_index(indices, grid.shape))
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            x, y, z = ((lower + cells * spacing - origin) @ rotation.T).T
            u = np.rint(intrinsics[0, 0] * (x / z) + intrinsics[0, 2])
            v = np.rint(intrinsics[1, 2] - intrinsics[1, 1] * (y / z))
        inside = (z > slack) & np.isfinite(z) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        samples = depth_m[v[inside].astype(int), u[inside].astype(int)]
        valid = np.isfinite(samples) & (samples > 0)
        hits = indices[inside][valid]
        gap = samples[valid] - z[inside][valid]
        flat[hits[(gap > margin) & (flat[hits] == UNKNOWN)]] = FREE
        flat[hits[np.abs(gap) <= margin]] = OCCUPIED
    return output


def score_next_best_view(
    vis_grid: Array,
    bounds: Tuple[Sequence[float], Sequence[float]],
    K: Array,
    candidate_poses: Sequence[Tuple[Array, Array]],
    image_size: Sequence[float],
    *,
    ray_stride: int = 16,
    n_steps: int = 36,
    traversal: str = "march",
) -> Dict[str, Any]:
    """按可见未知体素去重评分。默认 "march" 每条射线采样 n_steps 点，"dda" 遍历全部相交体素。"""
    grid = _array(vis_grid, "vis_grid")
    if grid.ndim != 3 or not grid.size or grid.dtype.kind not in "iu":
        raise VisibilityError("vis_grid 必须是非空 3D 整数数组")
    if not np.isin(grid, (UNKNOWN, FREE, OCCUPIED)).all():
        raise VisibilityError("vis_grid 包含未定义的体素状态")
    inputs = _validate_inputs(bounds, K, image_size, ray_stride, n_steps, traversal)
    try:
        candidates = iter(candidate_poses)
    except TypeError as exc:
        raise VisibilityError("candidate_poses 必须是位姿序列") from exc
    scores = [len(set(_visible_unknown(grid, pose, *inputs))) for pose in candidates]
    if not scores:
        raise VisibilityError("candidate_poses 不能为空")

    best_idx = int(np.argmax(scores))
    return {
        "ok": True,
        "best_index": best_idx,
        "best_gain": scores[best_idx],
        "scores": scores,
    }
