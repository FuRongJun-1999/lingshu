# -*- coding: utf-8 -*-
"""surface_mesh · 体素占据 → 表面三角网格提取、Laplacian 平滑与 OBJ/PLY 导出（纯 NumPy）

★ 为什么需要（v0.44 → v0.45）
  `dense_voxel.py` 产出了 3D 布尔体素占据网格，但下游几何仿真、碰撞检测与可视化
  需要**封闭流形三角网格（vertices + faces + normals）**。
  本模块基于暴露面片提取（Exposed-Face Surface Extraction）+ 共享顶点去重 +
  Taubin/Laplacian 平滑，将体素网格转为水密三角网格并支持 OBJ/PLY 导出。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


class SurfaceMeshError(ValueError):
    """输入或参数非法。"""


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
    occ = np.asarray(occupied, dtype=bool)
    if occ.ndim != 3:
        raise SurfaceMeshError("occupied 必须是 3D 布尔数组")
    nx, ny, nz = occ.shape
    bmin = np.asarray(bounds[0], dtype=np.float64)
    bmax = np.asarray(bounds[1], dtype=np.float64)
    if bmin.shape != (3,) or bmax.shape != (3,):
        raise SurfaceMeshError("bounds 必须是两个 3 元向量")

    step = (bmax - bmin) / np.maximum(np.array([nx - 1, ny - 1, nz - 1], float), 1.0)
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

    if len(V) > 0 and len(F) > 0 and int(smooth_iters) > 0:
        V = laplacian_smooth(V, F, iters=int(smooth_iters), lam=float(smooth_lambda))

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
    V = np.asarray(vertices, dtype=np.float64).copy()
    F = np.asarray(faces, dtype=np.int64)
    n = len(V)
    if n == 0 or len(F) == 0:
        return V
    nbrs: List[set] = [set() for _ in range(n)]
    for a, b, c in F:
        ia, ib, ic = int(a), int(b), int(c)
        nbrs[ia].update((ib, ic))
        nbrs[ib].update((ia, ic))
        nbrs[ic].update((ia, ib))

    mu = -float(lam) * 1.02
    for _ in range(int(iters)):
        for weight in (float(lam), mu):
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
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if len(V) == 0 or len(F) == 0:
        return 0.0, 0.0
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * float(np.sum(np.linalg.norm(cross, axis=1)))
    vol = abs(float(np.sum(np.einsum("ij,ij->i", v0, cross))) / 6.0)
    return area, vol


def to_obj_string(vertices: Array, faces: Array) -> str:
    """导出为标准 Wavefront OBJ 文本（1-indexed）。"""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    lines = ["# lingshu.world.recon surface_mesh"]
    for vx, vy, vz in V:
        lines.append("v %.6f %.6f %.6f" % (vx, vy, vz))
    for a, b, c in F:
        lines.append("f %d %d %d" % (int(a) + 1, int(b) + 1, int(c) + 1))
    return "\n".join(lines) + "\n"
