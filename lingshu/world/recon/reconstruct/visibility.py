# -*- coding: utf-8 -*-
"""visibility · 三态空间可见性（Occupied/Free/Unknown）与 NBV 探索评分（纯 NumPy）

★ 为什么需要（v0.47 → v0.48）
  体素占据网格只给出「哪里有物体（occupied）」，没有区分「确认畅通的自由空间（free）」
  与「被遮挡/尚未观测的未知盲区（unknown）」。
  本模块通过向量化射线步进（Ray Marching）构建三态栅格（1=occupied, 0=free, -1=unknown），
  并计算候选视角的未知体素信息增益（Next-Best-View, NBV），支持主动探索。
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

Array = np.ndarray

UNKNOWN = -1
FREE = 0
OCCUPIED = 1


class VisibilityError(ValueError):
    """输入或参数非法。"""


def _ray_directions_world(
    K: Array,
    R: Array,
    image_size: Sequence[float],
    stride: int,
) -> Array:
    """生成相机稀疏采样像素在世界系下的单位射线方向 (N_rays, 3)（y-up 口径）。"""
    w, h = int(image_size[0]), int(image_size[1])
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    us = np.arange(stride // 2, w, stride, dtype=np.float64)
    vs = np.arange(stride // 2, h, stride, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    dx = (uu.ravel() - cx) / fx
    dy = (cy - vv.ravel()) / fy
    dirs_cam = np.column_stack([dx, dy, np.ones_like(dx)])
    dirs_cam /= np.linalg.norm(dirs_cam, axis=1, keepdims=True)
    return dirs_cam @ np.asarray(R, dtype=np.float64)  # cam->world is R^T => row @ R


def _march_rays(
    origin: Array,
    dirs: Array,
    bmin: Array,
    bmax: Array,
    shape: Tuple[int, int, int],
    n_steps: int,
) -> Tuple[Array, Array, Array]:
    """沿每条射线步进生成网格索引 (R, S, 3) 与界内掩码 (R, S)。"""
    nx, ny, nz = shape
    max_diag = float(np.linalg.norm(bmax - bmin)) + float(np.linalg.norm(origin - 0.5 * (bmin + bmax)))
    ts = np.linspace(0.05, max_diag, int(n_steps), dtype=np.float64)
    pts = origin[None, None, :] + dirs[:, None, :] * ts[None, :, None]  # (R, S, 3)
    span = np.maximum(bmax - bmin, 1e-9)
    norm_p = (pts - bmin[None, None, :]) / span[None, None, :]
    in_box = np.all((norm_p >= 0.0) & (norm_p <= 1.0), axis=2)
    ix = np.clip(np.round(norm_p[:, :, 0] * (nx - 1)).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.round(norm_p[:, :, 1] * (ny - 1)).astype(np.int64), 0, ny - 1)
    iz = np.clip(np.round(norm_p[:, :, 2] * (nz - 1)).astype(np.int64), 0, nz - 1)
    return ix, iy, iz, in_box


def compute_visibility_grid(
    occupied: Array,
    bounds: Tuple[Sequence[float], Sequence[float]],
    K: Array,
    poses: Dict[int, Tuple[Array, Array]],
    image_size: Sequence[float],
    *,
    ray_stride: int = 12,
    n_steps: int = 40,
) -> Dict[str, Any]:
    """构建三态可见性网格：1=occupied, 0=free, -1=unknown。"""
    occ = np.asarray(occupied, dtype=bool)
    if occ.ndim != 3:
        raise VisibilityError("occupied 必须是 3D 布尔数组")
    bmin = np.asarray(bounds[0], dtype=np.float64)
    bmax = np.asarray(bounds[1], dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)

    grid = np.full(occ.shape, UNKNOWN, dtype=np.int8)
    grid[occ] = OCCUPIED

    for _v, (R, t) in sorted(poses.items()):
        Rm = np.asarray(R, dtype=np.float64)
        tm = np.asarray(t, dtype=np.float64)
        origin = -Rm.T @ tm
        dirs = _ray_directions_world(K, Rm, image_size, int(ray_stride))
        ix, iy, iz, in_box = _march_rays(origin, dirs, bmin, bmax, occ.shape, int(n_steps))
        # 对每条射线，在首次命中 occupied 之前的所有界内体素标为 FREE
        hit_occ = in_box & occ[ix, iy, iz]
        has_hit = np.any(hit_occ, axis=1)
        first_hit = np.where(has_hit, np.argmax(hit_occ, axis=1), int(n_steps))
        step_idx = np.arange(int(n_steps))[None, :]
        clear_mask = in_box & (step_idx < first_hit[:, None])
        grid[ix[clear_mask], iy[clear_mask], iz[clear_mask]] = FREE

    total = max(int(grid.size), 1)
    return {
        "ok": True,
        "grid": grid,
        "n_occupied": int((grid == OCCUPIED).sum()),
        "n_free": int((grid == FREE).sum()),
        "n_unknown": int((grid == UNKNOWN).sum()),
        "free_frac": round(float((grid == FREE).sum()) / total, 4),
        "unknown_frac": round(float((grid == UNKNOWN).sum()) / total, 4),
    }


def score_next_best_view(
    vis_grid: Array,
    bounds: Tuple[Sequence[float], Sequence[float]],
    K: Array,
    candidate_poses: Sequence[Tuple[Array, Array]],
    image_size: Sequence[float],
    *,
    ray_stride: int = 16,
    n_steps: int = 36,
) -> Dict[str, Any]:
    """评估候选视角的信息增益（能看到多少新 unknown 体素），返回最优 NBV 索引与分数。"""
    grid = np.asarray(vis_grid, dtype=np.int8)
    if grid.ndim != 3:
        raise VisibilityError("vis_grid 必须是 3D 数组")
    if not candidate_poses:
        raise VisibilityError("candidate_poses 不能为空")
    bmin = np.asarray(bounds[0], dtype=np.float64)
    bmax = np.asarray(bounds[1], dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    occ = grid == OCCUPIED
    unk = grid == UNKNOWN

    scores: List[int] = []
    for R, t in candidate_poses:
        Rm = np.asarray(R, dtype=np.float64)
        tm = np.asarray(t, dtype=np.float64)
        origin = -Rm.T @ tm
        dirs = _ray_directions_world(K, Rm, image_size, int(ray_stride))
        ix, iy, iz, in_box = _march_rays(origin, dirs, bmin, bmax, grid.shape, int(n_steps))
        hit_occ = in_box & occ[ix, iy, iz]
        has_hit = np.any(hit_occ, axis=1)
        first_hit = np.where(has_hit, np.argmax(hit_occ, axis=1), int(n_steps))
        step_idx = np.arange(int(n_steps))[None, :]
        vis_unk = in_box & (step_idx < first_hit[:, None]) & unk[ix, iy, iz]
        # 按唯一体素计数
        flat_idx = (ix[vis_unk] * grid.shape[1] + iy[vis_unk]) * grid.shape[2] + iz[vis_unk]
        scores.append(int(len(np.unique(flat_idx))))

    best_idx = int(np.argmax(scores))
    return {
        "ok": True,
        "best_index": best_idx,
        "best_gain": scores[best_idx],
        "scores": scores,
    }
