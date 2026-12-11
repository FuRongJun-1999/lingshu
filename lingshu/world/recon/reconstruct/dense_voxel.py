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

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


class DenseVoxelError(ValueError):
    """输入或参数非法。"""


def _validate_int(value: Any, name: str, *, min_val: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise DenseVoxelError(f"{name} 必须是整数")
    iv = int(value)
    if iv < min_val:
        raise DenseVoxelError(f"{name} 必须 >= {min_val}")
    return iv


def _validate_nonneg_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise DenseVoxelError(f"{name} 必须是有限非负数")
    fv = float(value)
    if not math.isfinite(fv) or fv < 0.0:
        raise DenseVoxelError(f"{name} 必须是有限非负数")
    return fv


def _validate_K(K: Any) -> Array:
    try:
        K_arr = np.asarray(K, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DenseVoxelError("K 必须是有限的 (3, 3) 相机内参矩阵") from exc
    if K_arr.shape != (3, 3) or not np.isfinite(K_arr).all():
        raise DenseVoxelError("K 必须是有限的 (3, 3) 相机内参矩阵")
    if K_arr[0, 0] <= 0.0 or K_arr[1, 1] <= 0.0:
        raise DenseVoxelError("K[0,0] 与 K[1,1] 必须严格大于 0")
    return K_arr


def _validate_bounds(bounds: Any) -> Tuple[Array, Array]:
    try:
        arr = np.asarray(bounds, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DenseVoxelError("bounds 必须是两个有限三维向量或 (2, 3) 数组") from exc
    if arr.shape != (2, 3) or not np.isfinite(arr).all():
        raise DenseVoxelError("bounds 必须是有限的 (2, 3) 坐标")
    bmin, bmax = arr[0], arr[1]
    if np.any(bmax <= bmin):
        raise DenseVoxelError("bounds 每轴上界必须严格大于下界")
    return bmin, bmax


def _validate_pose(R: Any, t: Any, view_idx: Any) -> Tuple[Array, Array]:
    try:
        Rm = np.asarray(R, dtype=np.float64)
        tm = np.asarray(t, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DenseVoxelError(f"视角 {view_idx} 的位姿 (R, t) 无法转换为浮点数组") from exc
    if Rm.shape != (3, 3) or not np.isfinite(Rm).all():
        raise DenseVoxelError(f"视角 {view_idx} 的旋转矩阵 R 必须是有限 (3, 3) 矩阵")
    if tm.shape != (3,) or not np.isfinite(tm).all():
        raise DenseVoxelError(f"视角 {view_idx} 的平移向量 t 必须是有限 (3,) 向量")
    if not np.allclose(Rm @ Rm.T, np.eye(3), atol=1e-3, rtol=0.0):
        raise DenseVoxelError(f"视角 {view_idx} 的旋转矩阵 R 不满足正交性")
    if abs(float(np.linalg.det(Rm)) - 1.0) >= 1e-3:
        raise DenseVoxelError(f"视角 {view_idx} 的旋转矩阵 det(R) 必须接近 +1")
    return Rm, tm


def _auto_bounds(points_3d: Array, pad_ratio: float = 0.2, *,
                 camera_centers: Optional[Array] = None) -> Tuple[Array, Array]:
    pad = _validate_nonneg_float(pad_ratio, "pad_ratio")
    try:
        pts = np.asarray(points_3d, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DenseVoxelError("points_3d 必须是有限的 (N, 3) 数组") from exc
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2 or not np.isfinite(pts).all():
        raise DenseVoxelError("points_3d 点数不足或不是有限的 (N, 3) 数组")
    lo = np.percentile(pts, 5, axis=0)
    hi = np.percentile(pts, 95, axis=0)
    if camera_centers is not None:
        try:
            cc = np.asarray(camera_centers, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise DenseVoxelError("camera_centers 必须是有限的 (K, 3) 数组") from exc
        if cc.ndim != 2 or cc.shape[1] != 3 or cc.shape[0] < 1 or not np.isfinite(cc).all():
            raise DenseVoxelError("camera_centers 必须是有限的 (K, 3) 非空数组")
        lo = np.minimum(lo, cc.min(axis=0))
        hi = np.maximum(hi, cc.max(axis=0))
    span = np.maximum(hi - lo, 0.2)
    return lo - pad * span, hi + pad * span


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
    if not images:
        raise DenseVoxelError("images 不能为空")
    if not poses:
        raise DenseVoxelError("poses 不能为空")
    K = _validate_K(K)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    res = _validate_int(resolution, "resolution", min_val=4)
    min_v = _validate_int(min_views, "min_views", min_val=1)
    max_std = _validate_nonneg_float(max_color_std, "max_color_std")

    used_poses: List[Tuple[int, Array, Array]] = []
    for v, pose in sorted(poses.items()):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise DenseVoxelError(f"poses 键 {v!r} 必须是整数视角索引")
        if v < 0 or v >= len(images):
            continue
        try:
            R, t = pose
        except (TypeError, ValueError) as exc:
            raise DenseVoxelError(f"视角 {v} 的位姿必须是 (R, t) 二元组") from exc
        Rm, tm = _validate_pose(R, t, v)
        used_poses.append((int(v), Rm, tm))

    if bounds is not None:
        bmin, bmax = _validate_bounds(bounds)
    elif points_3d is not None:
        camera_centers = None
        if include_camera_centers and used_poses:
            camera_centers = np.array([-Rm.T @ tm for _, Rm, tm in used_poses], dtype=np.float64)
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

    for v, Rm, tm in used_poses:
        img = np.asarray(images[v])
        if img.ndim not in (2, 3) or img.shape[0] == 0 or img.shape[1] == 0:
            raise DenseVoxelError(f"视角 {v} 的图像形状非法: {img.shape!r}")
        if img.ndim == 3 and img.shape[2] < 3:
            raise DenseVoxelError(f"视角 {v} 的彩色图像通道数不足 3: {img.shape!r}")
        h, w = img.shape[:2]
        if has_masks:
            if v >= len(masks):
                raise DenseVoxelError(f"masks 长度不足：缺少视角 {v} 的掩码")
            msk = np.asarray(masks[v], dtype=bool)
            if msk.shape != (h, w):
                raise DenseVoxelError(
                    f"视角 {v} 的 mask 形状 {msk.shape!r} 与图像 {(h, w)!r} 不一致"
                )
        scale = 255.0 if img.dtype.kind == "f" and float(img.max()) <= 1.0 else 1.0
        img_rgb = (img[..., :3].astype(np.float64) * scale) if img.ndim == 3 else np.repeat(
            img[..., None].astype(np.float64) * scale, 3, axis=2
        )

        Xc = (Rm @ centers.T + tm[:, None]).T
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
            hit = msk[pyi, ui]
            sil_hits[idx[hit]] += 1

        rgb = img_rgb[pyi, ui]
        sum_rgb[idx] += rgb
        sum_rgb2[idx] += rgb * rgb

    valid = vis_count >= min_v
    cnt_safe = np.maximum(vis_count, 1)[:, None]
    mean_rgb = sum_rgb / cnt_safe
    var_rgb = np.maximum(sum_rgb2 / cnt_safe - mean_rgb * mean_rgb, 0.0)
    color_std = np.sqrt(np.mean(var_rgb, axis=1))

    if has_masks:
        # 剪影雕刻：被至少 min_views 看见，且在所有看见它的视角里都落在前景掩码中
        occ_flat = valid & (sil_hits == vis_count)
    else:
        occ_flat = valid & (color_std <= max_std)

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
    if not isinstance(carve_res, dict) or not carve_res.get("ok"):
        raise DenseVoxelError("voxel_surface_to_worldstate: 体素雕刻未成功")
    max_vox = _validate_int(max_voxels, "max_voxels", min_val=1)
    for req_key in ("surface_mask", "vis_count", "color_std", "centers", "mean_rgb", "voxel_size"):
        if req_key not in carve_res:
            raise DenseVoxelError(f"voxel_surface_to_worldstate: 缺少字段 {req_key}")
    try:
        centers = np.asarray(carve_res["centers"], dtype=np.float64)
        rgbs = np.asarray(carve_res["mean_rgb"], dtype=np.float64)
        voxel_size_arr = np.asarray(carve_res["voxel_size"], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DenseVoxelError("voxel_surface_to_worldstate: centers/mean_rgb/voxel_size 类型非法") from exc
    if centers.ndim != 2 or centers.shape[1] != 3 or not np.isfinite(centers).all():
        raise DenseVoxelError("carve_res['centers'] 必须是有限的 (M, 3) 数组")
    if rgbs.shape != centers.shape or not np.isfinite(rgbs).all():
        raise DenseVoxelError("carve_res['mean_rgb'] 必须是有限的 (M, 3) 数组")
    if voxel_size_arr.shape != (3,) or not np.isfinite(voxel_size_arr).all() or np.any(voxel_size_arr <= 0.0):
        raise DenseVoxelError("carve_res['voxel_size'] 必须是正的有限三维向量")

    surf_idx = np.flatnonzero(np.asarray(carve_res["surface_mask"], bool).ravel())
    if len(surf_idx) == 0:
        return ws
    # 优先保留可见视角多且色彩一致性高的表面体素
    vis = carve_res["vis_count"][surf_idx]
    std = carve_res["color_std"][surf_idx]
    order = np.lexsort((std, -vis))
    chosen = surf_idx[order[:max_vox]]

    vsz = tuple(float(x) for x in voxel_size_arr)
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
