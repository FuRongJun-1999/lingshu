# -*- coding: utf-8 -*-
"""surface_mesh · 体素占据 → 表面三角网格提取、Laplacian 平滑与 OBJ/PLY 导出（纯 NumPy）

★ 为什么需要（v0.44 → v0.45）
  `dense_voxel.py` 产出了 3D 布尔体素占据网格，但下游几何仿真、碰撞检测与可视化
  需要**封闭流形三角网格（vertices + faces + normals）**。
  本模块基于暴露面片提取（Exposed-Face Surface Extraction）+ 共享顶点去重 +
  Taubin/Laplacian 平滑，将体素网格转为水密三角网格并支持 OBJ/PLY 导出。
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

Array = np.ndarray


class SurfaceMeshError(ValueError):
    """输入或参数非法。"""


def _array(value: Any, name: str) -> Array:
    try:
        return np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SurfaceMeshError(f"{name} 必须是规则数组") from exc


def _triples(value: Any, name: str, *, indices: bool = False) -> Array:
    arr = _array(value, name)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise SurfaceMeshError(f"{name} 必须是 (N, 3) 数组")
    # 在混合序列的 bool 被转成整数索引或坐标前检查原始类型。
    if not isinstance(value, np.ndarray) and any(
            isinstance(x, (bool, np.bool_)) for x in np.asarray(value, dtype=object).flat):
        raise SurfaceMeshError(f"{name} 不接受布尔值")
    if indices:
        if arr.dtype.kind not in "iu":
            raise SurfaceMeshError("faces 必须是整数索引")
        return arr
    if arr.dtype.kind not in "iuf":
        raise SurfaceMeshError(f"{name} 必须是实数数组")
    arr = arr.astype(np.float64, copy=False)
    if not np.isfinite(arr).all():
        raise SurfaceMeshError(f"{name} 必须是有限实数")
    return arr


def _validate_mesh(vertices: Array, faces: Array) -> Tuple[Array, Array]:
    V = _triples(vertices, "vertices")
    F = _triples(faces, "faces", indices=True)
    if (F < 0).any() or (F >= len(V)).any():
        raise SurfaceMeshError("faces 顶点索引越界")
    return V, F


def _smoothing(iters: int, lam: float) -> Tuple[int, float]:
    if (isinstance(iters, (bool, np.bool_, np.timedelta64))
            or not isinstance(iters, (int, np.integer)) or iters < 0):
        raise SurfaceMeshError("iters / smooth_iters 必须是非负整数")
    if (isinstance(lam, (bool, np.bool_, np.timedelta64))
            or not isinstance(lam, (int, float, np.integer, np.floating))
            or not 0.0 <= lam <= 1.0):
        raise SurfaceMeshError("lam / smooth_lambda 必须是 [0, 1] 内的有限实数")
    return int(iters), float(lam)


# 6 个邻居方向及其对应的四边形面片（右手外法线顺序）
_FACE_SPECS = (
    ((+1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
    ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
    ((0, +1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
    ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
    ((0, 0, +1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
    ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
)


def extract_surface_mesh(
    occupied: Array,
    bounds: Tuple[Sequence[float], Sequence[float]],
    *,
    smooth_iters: int = 2,
    smooth_lambda: float = 0.35,
) -> Dict[str, Any]:
    """从 3D 布尔体素占据网格提取水密三角网格（共享顶点 + 可选 Laplacian 平滑）。"""
    occ = _array(occupied, "occupied")
    if occ.ndim != 3 or not occ.size or occ.dtype.kind not in "biuf" or not np.isfinite(occ).all():
        raise SurfaceMeshError("occupied 必须是非空 3D 占据数组")
    occ = occ.astype(bool, copy=False)
    nx, ny, nz = occ.shape
    limits = _triples(bounds, "bounds")
    if limits.shape != (2, 3):
        raise SurfaceMeshError("bounds 必须是两个 3 元向量")
    bmin, bmax = limits
    with np.errstate(over="ignore"):
        span = bmax - bmin
    if not np.isfinite(span).all() or (span <= 0.0).any():
        raise SurfaceMeshError("bounds 各轴跨度必须是有限正数")
    smooth_iters, smooth_lambda = _smoothing(smooth_iters, smooth_lambda)

    step = span / np.maximum(np.array([nx - 1, ny - 1, nz - 1], float), 1.0)
    origin = bmin - 0.5 * step

    vert_map: Dict[Tuple[int, int, int], int] = {}
    verts: List[List[float]] = []
    faces: List[Tuple[int, int, int]] = []

    def get_vid(vx: int, vy: int, vz: int) -> int:
        key = (vx, vy, vz)
        vid = vert_map.get(key)
        if vid is None:
            vid = len(verts)
            vert_map[key] = vid
            verts.append([
                float(origin[0] + vx * step[0]),
                float(origin[1] + vy * step[1]),
                float(origin[2] + vz * step[2]),
            ])
        return vid

    occ_idx = np.argwhere(occ)
    for ix, iy, iz in occ_idx:
        x, y, z = int(ix), int(iy), int(iz)
        for (dx, dy, dz), quad in _FACE_SPECS:
            nx_i, ny_i, nz_i = x + dx, y + dy, z + dz
            if 0 <= nx_i < nx and 0 <= ny_i < ny and 0 <= nz_i < nz and occ[nx_i, ny_i, nz_i]:
                continue
            v0 = get_vid(x + quad[0][0], y + quad[0][1], z + quad[0][2])
            v1 = get_vid(x + quad[1][0], y + quad[1][1], z + quad[1][2])
            v2 = get_vid(x + quad[2][0], y + quad[2][1], z + quad[2][2])
            v3 = get_vid(x + quad[3][0], y + quad[3][1], z + quad[3][2])
            faces.append((v0, v1, v2))
            faces.append((v0, v2, v3))

    V = np.asarray(verts, dtype=np.float64) if verts else np.zeros((0, 3), dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64) if faces else np.zeros((0, 3), dtype=np.int64)

    if len(F) and smooth_iters:
        V = laplacian_smooth(V, F, iters=smooth_iters, lam=smooth_lambda)

    area, volume = mesh_area_and_volume(V, F)
    return {
        "ok": len(F) > 0,
        "vertices": V,
        "faces": F,
        "n_vertices": int(len(V)),
        "n_faces": int(len(F)),
        "surface_area": round(area, 6),
        "volume": round(volume, 6),
    }


def laplacian_smooth(vertices: Array, faces: Array, *,
                     iters: int = 2, lam: float = 0.35) -> Array:
    """无收缩双步平滑（λ / -μ 交替近似 Taubin 平滑），保留整体体积。"""
    iters, lam = _smoothing(iters, lam)
    V, F = _validate_mesh(vertices, faces)
    V = V.copy()
    n = len(V)
    if not len(F) or iters == 0 or lam == 0.0:
        return V
    nbrs: List[set] = [set() for _ in range(n)]
    for a, b, c in F:
        ia, ib, ic = int(a), int(b), int(c)
        nbrs[ia].update((ib, ic))
        nbrs[ib].update((ia, ic))
        nbrs[ic].update((ia, ib))

    mu = -lam * 1.02
    for _ in range(iters):
        for weight in (lam, mu):
            V_next = V.copy()
            for i in range(n):
                nb = nbrs[i]
                if not nb:
                    continue
                avg = V[list(nb)].mean(axis=0)
                V_next[i] = V[i] + weight * (avg - V[i])
            V = V_next
    return V


def mesh_area_and_volume(vertices: Array, faces: Array) -> Tuple[float, float]:
    """计算封闭三角网格的总表面积与有向体积（散度定理）。"""
    V, F = _validate_mesh(vertices, faces)
    if not len(F):
        return 0.0, 0.0
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * float(np.sum(np.linalg.norm(cross, axis=1)))
    # 以网格自身的顶点为四面体扇的原点，避免大世界坐标下的相消误差。
    origin = V[F[0, 0]]
    a, b, c = v0 - origin, v1 - origin, v2 - origin
    vol = abs(float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c)))) / 6.0)
    return area, vol


def to_obj_string(vertices: Array, faces: Array) -> str:
    """导出为标准 Wavefront OBJ 文本（1-indexed）。"""
    V, F = _validate_mesh(vertices, faces)
    lines = ["# lingshu.world.recon surface_mesh"]
    for vx, vy, vz in V:
        lines.append("v %.6f %.6f %.6f" % (vx, vy, vz))
    for a, b, c in F:
        lines.append("f %d %d %d" % (int(a) + 1, int(b) + 1, int(c) + 1))
    return "\n".join(lines) + "\n"
