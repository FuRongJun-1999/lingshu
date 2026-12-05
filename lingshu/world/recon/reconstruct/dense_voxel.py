# -*- coding: utf-8 -*-
"""dense_voxel · 向量化多视角体素雕刻与光度一致性稠密重建（纯 NumPy）

★ 为什么需要（v0.43 → v0.44）
  稀疏 SfM 只在 Harris 角点处生成 3D 点，会遗漏平滑表面与物体内部体积。
  本模块利用 SfM 恢复的多视角相机位姿与图像，通过全向量化投影做：
    1. 剪影雕刻（Silhouette Carving，当提供前景掩码时）；
    2. 多视角光度一致性雕刻（Photo-Consistency，无需掩码也可按跨视角 RGB 方差判实体）；
  并将表面占据体素导出为 `WorldState` 实体。

★ 坐标系约定
  · 全包统一 y-up 相机系：u = fx * x / z + cx, v = cy - fy * y / z。
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


class DenseVoxelError(ValueError):
    """输入或参数非法。"""


def _auto_bounds(points_3d: Array, pad_ratio: float = 0.2, *,
                 camera_centers: Optional[Array] = None) -> Tuple[Array, Array]:
    pts = np.asarray(points_3d, dtype=np.float64)
    if len(pts) < 2:
        raise DenseVoxelError("points_3d 点数不足以自动估计包围盒")
    lo = np.percentile(pts, 5, axis=0)
    hi = np.percentile(pts, 95, axis=0)
    if camera_centers is not None:
        lo = np.minimum(lo, camera_centers.min(axis=0))
        hi = np.maximum(hi, camera_centers.max(axis=0))
    span = np.maximum(hi - lo, 0.2)
    return lo - pad_ratio * span, hi + pad_ratio * span


def _surface_mask(occ: Array) -> Array:
    """提取 6-邻域表面体素（内部全实心体素不导出，降低冗余）。"""
    if occ.ndim != 3:
        raise DenseVoxelError("occ 必须是 3D 布尔数组")
    padded = np.pad(occ, 1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1, 1:-1]
        & padded[:-2, 1:-1, 1:-1]
        & padded[2:, 1:-1, 1:-1]
        & padded[1:-1, :-2, 1:-1]
        & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, 1:-1, :-2]
        & padded[1:-1, 1:-1, 2:]
    )
    return occ & (~interior)


def carve_voxel_grid(
    images: Sequence[Array],
    K: Array,
    poses: Dict[int, Tuple[Array, Array]],
    *,
    bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
    points_3d: Optional[Array] = None,
    include_camera_centers: bool = False,
    resolution: int = 28,
    masks: Optional[Sequence[Array]] = None,
    min_views: int = 2,
    max_color_std: float = 28.0,
) -> Dict[str, Any]:
    """向量化多视角体素雕刻（剪影交集 + 跨视角色彩一致性）。"""
    if not poses:
        raise DenseVoxelError("poses 不能为空")
    K = np.asarray(K, dtype=np.float64)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    res = int(resolution)
    if res < 4:
        raise DenseVoxelError("resolution 必须 >= 4")

    if bounds is not None:
        bmin = np.asarray(bounds[0], dtype=np.float64)
        bmax = np.asarray(bounds[1], dtype=np.float64)
    elif points_3d is not None:
        camera_centers = None
        if include_camera_centers:
            camera_centers = np.array([-R.T @ t for R, t in poses.values()])
        bmin, bmax = _auto_bounds(points_3d, camera_centers=camera_centers)
    else:
        raise DenseVoxelError("必须提供 bounds 或 points_3d")

    xs = np.linspace(bmin[0], bmax[0], res)
    ys = np.linspace(bmin[1], bmax[1], res)
    zs = np.linspace(bmin[2], bmax[2], res)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    centers = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])  # (M, 3)
    M = len(centers)
    voxel_size = (bmax - bmin) / max(res - 1, 1)

    vis_count = np.zeros(M, dtype=np.int32)
    sil_hits = np.zeros(M, dtype=np.int32)
    sum_rgb = np.zeros((M, 3), dtype=np.float64)
    sum_rgb2 = np.zeros((M, 3), dtype=np.float64)
    has_masks = masks is not None

    for v, (R, t) in sorted(poses.items()):
        if v < 0 or v >= len(images):
            continue
        img = np.asarray(images[v])
        h, w = img.shape[:2]
        scale = 255.0 if img.dtype.kind == "f" and float(img.max()) <= 1.0 else 1.0
        img_rgb = (img[..., :3].astype(np.float64) * scale) if img.ndim == 3 else np.repeat(
            img[..., None].astype(np.float64) * scale, 3, axis=2
        )

        Xc = (np.asarray(R, float) @ centers.T + np.asarray(t, float)[:, None]).T
        z = Xc[:, 2]
        in_front = z > 0.05
        z_safe = np.where(in_front, z, 1.0)
        u = np.round(fx * Xc[:, 0] / z_safe + cx).astype(np.int64)
        py = np.round(cy - fy * Xc[:, 1] / z_safe).astype(np.int64)
        in_img = in_front & (u >= 0) & (u < w) & (py >= 0) & (py < h)
        if not in_img.any():
            continue

        idx = np.flatnonzero(in_img)
        ui, pyi = u[idx], py[idx]
        vis_count[idx] += 1

        if has_masks:
            msk = np.asarray(masks[v], dtype=bool)
            hit = msk[pyi, ui]
            sil_hits[idx[hit]] += 1

        rgb = img_rgb[pyi, ui]
        sum_rgb[idx] += rgb
        sum_rgb2[idx] += rgb * rgb

    valid = vis_count >= int(min_views)
    cnt_safe = np.maximum(vis_count, 1)[:, None]
    mean_rgb = sum_rgb / cnt_safe
    var_rgb = np.maximum(sum_rgb2 / cnt_safe - mean_rgb * mean_rgb, 0.0)
    color_std = np.sqrt(np.mean(var_rgb, axis=1))

    if has_masks:
        # 剪影雕刻：被至少 min_views 看见，且在所有看见它的视角里都落在前景掩码中
        occ_flat = valid & (sil_hits == vis_count)
    else:
        occ_flat = valid & (color_std <= float(max_color_std))

    occ = occ_flat.reshape(res, res, res)
    surf = _surface_mask(occ).ravel()

    return {
        "ok": True,
        "resolution": res,
        "bounds": (bmin, bmax),
        "voxel_size": voxel_size,
        "occupied": occ,
        "surface_mask": surf.reshape(res, res, res),
        "n_occupied": int(occ.sum()),
        "n_surface": int(surf.sum()),
        "centers": centers,
        "mean_rgb": mean_rgb,
        "color_std": color_std,
        "vis_count": vis_count,
    }


def voxel_iou(pred_occ: Array, gt_occ: Array) -> float:
    """计算两个布尔体素网格的 3D IoU。"""
    a = np.asarray(pred_occ, dtype=bool)
    b = np.asarray(gt_occ, dtype=bool)
    if a.shape != b.shape:
        raise DenseVoxelError("体素网格形状不一致：%r vs %r" % (a.shape, b.shape))
    union = int((a | b).sum())
    if union == 0:
        return 1.0
    return float((a & b).sum()) / float(union)


def voxel_surface_to_worldstate(
    carve_res: Dict[str, Any],
    ws: Any,
    *,
    tick: int = 0,
    max_voxels: int = 150,
) -> Any:
    """将表面占据体素导出到 WorldState（P5 契约）。"""
    if not carve_res.get("ok"):
        raise DenseVoxelError("voxel_surface_to_worldstate: 体素雕刻未成功")
    surf_idx = np.flatnonzero(np.asarray(carve_res["surface_mask"], bool).ravel())
    if len(surf_idx) == 0:
        return ws
    # 优先保留可见视角多且色彩一致性高的表面体素
    vis = carve_res["vis_count"][surf_idx]
    std = carve_res["color_std"][surf_idx]
    order = np.lexsort((std, -vis))
    chosen = surf_idx[order[: max(1, int(max_voxels))]]

    centers = carve_res["centers"]
    rgbs = carve_res["mean_rgb"]
    vsz = tuple(float(x) for x in carve_res["voxel_size"])
    for k, idx in enumerate(chosen):
        c = centers[idx]
        rgb = rgbs[idx]
        color = (
            int(np.clip(round(float(rgb[0])), 0, 255)),
            int(np.clip(round(float(rgb[1])), 0, 255)),
            int(np.clip(round(float(rgb[2])), 0, 255)),
        )
        conf = min(0.95, 0.5 + 0.08 * int(carve_res["vis_count"][idx]))
        ws.add(
            "voxel",
            (float(c[0]), float(c[1]), float(c[2])),
            vsz,
            eid="vox_%d" % k,
            kind="inferred",
            confidence=round(float(conf), 4),
            color=color,
            observed_tick=tick,
        )
    return ws
