# -*- coding: utf-8 -*-
"""entity_lift · 从稀疏 3D 点云与多视角图像提升出结构化 3D 实体（纯 NumPy）

★ 为什么需要（v0.42 → v0.43）
  SfM 输出的是数百个孤立 3D 地标点（`lm_0, lm_1, ...`），还不是世界模型可直接推理的
  「物理实体（center / size / color / evidence / relations）」。
  本模块通过尺度自适应的空间聚类 + 多视角重投影颜色采样 + 邻接关系建图，
  把稀疏点云提升为符合 P5 契约的 `WorldState` 实体与关系图。

★ 诚实边界
  · 纯几何密度聚类（DBSCAN）+ 外观采样，不做语义类别分类（category 统一标 `"object"`）；
  · 单目尺度下坐标处于 `ref_camera` 系（`|t1| ≡ 1`），尺寸为相对尺度，非绝对米制。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import PinholeCamera

Array = np.ndarray


class EntityLiftError(ValueError):
    """输入或参数非法。"""


def _auto_eps(pts: Array, k: int = 4) -> float:
    """根据第 k 近邻距离的中位数自适应估计聚类半径（尺度无关）。"""
    n = len(pts)
    if n <= k:
        return 0.5
    diff = pts[:, None, :] - pts[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    d2.sort(axis=1)
    kth = np.sqrt(np.maximum(d2[:, min(k, n - 1)], 0.0))
    med = float(np.median(kth))
    return max(med * 2.2, 1e-3)


def cluster_points_dbscan(
    points_3d: Array,
    *,
    eps: Optional[float] = None,
    min_samples: int = 5,
) -> Dict[str, Any]:
    """纯 NumPy DBSCAN 空间聚类；噪声点标签为 -1。"""
    pts = np.asarray(points_3d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise EntityLiftError("points_3d 必须是 (N, 3) 数组")
    n = len(pts)
    if n == 0:
        return {"labels": np.zeros(0, dtype=np.int64), "n_clusters": 0, "eps": 0.0}

    radius = float(eps) if eps is not None else _auto_eps(pts, k=min(4, max(1, n - 1)))
    r2 = radius * radius
    diff = pts[:, None, :] - pts[None, :, :]
    adj = np.sum(diff * diff, axis=2) <= r2

    labels = np.full(n, -1, dtype=np.int64)
    visited = np.zeros(n, dtype=bool)
    cid = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        nbrs = list(np.flatnonzero(adj[i]))
        if len(nbrs) < int(min_samples):
            continue
        labels[i] = cid
        idx = 0
        while idx < len(nbrs):
            q = int(nbrs[idx])
            idx += 1
            if not visited[q]:
                visited[q] = True
                qn = np.flatnonzero(adj[q])
                if len(qn) >= int(min_samples):
                    for m in qn:
                        if int(m) not in nbrs:
                            nbrs.append(int(m))
            if labels[q] == -1:
                labels[q] = cid
        cid += 1

    return {"labels": labels, "n_clusters": cid, "eps": radius}


def _sample_cluster_color(
    pts_cluster: Array,
    cams: Dict[int, PinholeCamera],
    images: Sequence[Array],
) -> Optional[Tuple[int, int, int]]:
    """把簇内 3D 点投影回各视角图像采样 RGB 中位数（0-255）。"""
    samples: List[Array] = []
    for v, cam in cams.items():
        if v < 0 or v >= len(images):
            continue
        img = np.asarray(images[v])
        if img.ndim != 3 or img.shape[2] < 3:
            continue
        h, w = img.shape[:2]
        scale = 255.0 if img.dtype.kind == "f" and float(img.max()) <= 1.0 else 1.0
        for X in pts_cluster:
            proj = cam.project(X)
            if proj is None or proj[2] <= 0.05:
                continue
            u, py = int(round(proj[0])), int(round(proj[1]))
            if 0 <= u < w and 0 <= py < h:
                samples.append(img[py, u, :3].astype(np.float64) * scale)
    if not samples:
        return None
    med = np.median(np.asarray(samples, dtype=np.float64), axis=0)
    return (
        int(np.clip(round(float(med[0])), 0, 255)),
        int(np.clip(round(float(med[1])), 0, 255)),
        int(np.clip(round(float(med[2])), 0, 255)),
    )


def lift_entities_from_sfm(
    sfm_res: Dict[str, Any],
    K: Array,
    image_size: Sequence[float],
    *,
    images: Optional[Sequence[Array]] = None,
    eps: Optional[float] = None,
    min_cluster_pts: int = 5,
    min_size: float = 0.05,
) -> Dict[str, Any]:
    """将 SfM 点云聚类并提升为结构化 3D 实体列表。"""
    if not sfm_res.get("ok"):
        raise EntityLiftError("lift_entities_from_sfm: SfM 未成功（%s）" % sfm_res.get("reason"))
    pts = np.asarray(sfm_res["points_3d"], dtype=np.float64)
    cl = cluster_points_dbscan(pts, eps=eps, min_samples=min_cluster_pts)
    labels = cl["labels"]

    K = np.asarray(K, dtype=np.float64)
    img_sz = (float(image_size[0]), float(image_size[1]))
    cams = {
        int(v): PinholeCamera(K=K, R=np.asarray(R, float), t=np.asarray(t, float), image_size=img_sz)
        for v, (R, t) in sfm_res["poses"].items()
    }

    entities: List[Dict[str, Any]] = []
    for cid in range(cl["n_clusters"]):
        mask = labels == cid
        c_pts = pts[mask]
        if len(c_pts) < int(min_cluster_pts):
            continue
        center = np.median(c_pts, axis=0)
        lo = np.percentile(c_pts, 10, axis=0)
        hi = np.percentile(c_pts, 90, axis=0)
        size = np.maximum(hi - lo, float(min_size))

        vis_views = []
        for v, cam in sorted(cams.items()):
            visible = sum(1 for X in c_pts if cam.project(X) is not None)
            if visible >= max(2, len(c_pts) // 3):
                vis_views.append(v)

        color = _sample_cluster_color(c_pts, cams, images) if images is not None else None
        conf = min(0.95, 0.45 + 0.08 * len(vis_views) + 0.005 * len(c_pts))
        entities.append({
            "eid": "obj_%d" % cid,
            "category": "object",
            "center": (float(center[0]), float(center[1]), float(center[2])),
            "size": (float(size[0]), float(size[1]), float(size[2])),
            "color": color,
            "n_points": int(len(c_pts)),
            "visible_views": vis_views,
            "confidence": round(float(conf), 4),
            "verification": "strong" if len(vis_views) >= 3 else "weak",
        })

    return {
        "ok": True,
        "n_entities": len(entities),
        "n_noise_points": int((labels == -1).sum()),
        "eps": cl["eps"],
        "entities": entities,
    }


def populate_worldstate_entities(
    ws: Any,
    lifted: Dict[str, Any],
    *,
    tick: int = 0,
    adjacent_factor: float = 2.5,
) -> Any:
    """将提升后的 3D 实体及空间邻接关系写入 WorldState。"""
    if not lifted.get("ok"):
        raise EntityLiftError("populate_worldstate_entities: lifted 状态未成功")
    ents = lifted["entities"]
    for ent in ents:
        ws.add(
            ent["category"],
            ent["center"],
            ent["size"],
            eid=ent["eid"],
            kind="inferred",
            confidence=ent["confidence"],
            color=ent["color"],
            verification=ent["verification"],
            provenance=[{"view_id": "cam_%d" % v, "method": "sfm_dbscan"}
                        for v in ent["visible_views"]],
            observed_tick=tick,
            attrs={"n_points": ent["n_points"]},
        )

    # 基于实体中心距与包络尺寸建立空间邻接关系
    for i in range(len(ents)):
        ci = np.asarray(ents[i]["center"], float)
        ri = 0.5 * float(np.linalg.norm(ents[i]["size"]))
        for j in range(i + 1, len(ents)):
            cj = np.asarray(ents[j]["center"], float)
            rj = 0.5 * float(np.linalg.norm(ents[j]["size"]))
            dist = float(np.linalg.norm(ci - cj))
            if dist <= float(adjacent_factor) * max(ri + rj, 0.2):
                ws.relate(ents[i]["eid"], ents[j]["eid"], kind="adjacent",
                          weight=0.7)
    return ws
