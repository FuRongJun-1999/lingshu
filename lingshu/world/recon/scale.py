# -*- coding: utf-8 -*-
"""scale · 单目尺度源（W1-2b / W3 辅助）。

为什么需要：单目多视图重建只能恢复**形状**，绝对尺度是自由的
（本质矩阵分解出的 t 是单位长度）。要让"重建"有米制含义，必须有一个
**外部尺度源**——这是几何的硬约束，不是实现缺陷。

本模块提供三类尺度源，全部**不使用被测系统的重建结果当输入**（反自证）：

  1. `from_baseline`   ：双目/多相机已知基线长度（最标准，精度最高）
  2. `from_object_size`：场景中一个已知真实尺寸的物体（语义先验，属 `prior`）
  3. `from_camera_height`：相机离地高度 + 地面平面（适合固定机位）

每个函数返回 `ScaleEstimate`（含 s、来源、置信度、是否 prior）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


class ScaleError(ValueError):
    """尺度源不可用（缺参数 / 数值退化 / 输入不自洽）。"""


@dataclass
class ScaleEstimate:
    """尺度估计结果。

    `s` 的含义：**真实 = s × 重建**。
    `kind` 对齐 P4 的 evidence.kind：known_baseline→observed、object_size→prior。
    """
    s: float
    source: str
    kind: str                     # observed | prior | inferred
    confidence: float
    detail: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {"s": round(self.s, 9), "source": self.source, "kind": self.kind,
                "confidence": round(self.confidence, 4), "detail": self.detail}


# --------------------------------------------------------------------------
# 1. 已知基线（双目 / 多相机）
# --------------------------------------------------------------------------


def from_baseline(est_t: Sequence[float], known_baseline_m: float, *,
                  confidence: float = 0.95) -> ScaleEstimate:
    """由"估计的相对平移（单位长度）"与"已知基线"求尺度。

    ```
    s = known_baseline_m / ‖est_t‖
    ```
    本质矩阵分解的 t 天然是单位向量，所以 s ≈ 已知基线（当 ‖t‖=1）。
    """
    t = np.asarray(est_t, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(t))
    if not math.isfinite(n) or n < 1e-12:
        raise ScaleError("from_baseline: 估计平移长度为 0（零基线，无法定尺度）")
    if not (math.isfinite(known_baseline_m) and known_baseline_m > 0):
        raise ScaleError("from_baseline: 已知基线必须 > 0，得到 %r" % (known_baseline_m,))
    s = known_baseline_m / n
    return ScaleEstimate(s=s, source="known_baseline", kind="observed",
                         confidence=confidence,
                         detail={"est_t_norm": round(n, 9),
                                 "known_baseline_m": float(known_baseline_m)})


def baseline_from_cameras(cam_a: Dict[str, Any], cam_b: Dict[str, Any]) -> float:
    """从两个 camera/1 的中心距得到基线（米）。"""
    def _eye(c: Dict[str, Any]) -> np.ndarray:
        ext = c.get("extrinsics") or {}
        eye = ext.get("eye")
        if eye is None:
            raise ScaleError("baseline_from_cameras: 相机缺 extrinsics.eye（basis 相机不支持）")
        return np.asarray(eye, dtype=np.float64).reshape(3)
    return float(np.linalg.norm(_eye(cam_a) - _eye(cam_b)))


# --------------------------------------------------------------------------
# 2. 已知物体尺寸（语义先验）
# --------------------------------------------------------------------------


def from_object_size(est_points: Sequence[Sequence[float]], known_size_m: float, *,
                     axis: int = 0, confidence: float = 0.6) -> ScaleEstimate:
    """由"重建点云中某物体的跨度"与"已知真实尺寸"求尺度。

    `est_points` 是该物体在**重建坐标系**里的点（如 8 个角点）。
    `axis` 指定用哪一维的跨度（0=x,1=y,2=z）。

    ⚠ 这是 **prior**：真实尺寸来自语义先验（"椅子约 0.5m"），不是观测。
    """
    pts = np.asarray(est_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2:
        raise ScaleError("from_object_size: est_points 必须是 (N>=2, 3)")
    span = float(pts[:, axis].max() - pts[:, axis].min())
    if span < 1e-12:
        raise ScaleError("from_object_size: 该轴跨度≈0（退化，换一个轴）")
    if not (math.isfinite(known_size_m) and known_size_m > 0):
        raise ScaleError("from_object_size: 已知尺寸必须 > 0")
    s = known_size_m / span
    return ScaleEstimate(s=s, source="object_size", kind="prior",
                         confidence=confidence,
                         detail={"est_span": round(span, 9), "axis": axis,
                                 "known_size_m": float(known_size_m)})


# --------------------------------------------------------------------------
# 3. 相机高度 + 地面平面
# --------------------------------------------------------------------------


def from_camera_height(cam: Dict[str, Any], ground_points: Sequence[Sequence[float]],
                       known_height_m: float, *, confidence: float = 0.8) -> ScaleEstimate:
    """由"相机离地高度"与重建点云中的地面点求尺度。

    `ground_points` 是**重建坐标系**里落在地面上的点（如物体底部）。
    真实高度 = s × (相机高度方向上的重建距离)。
    """
    ext = cam.get("extrinsics") or {}
    eye = ext.get("eye")
    if eye is None:
        raise ScaleError("from_camera_height: 需要 extrinsics.eye")
    pts = np.asarray(ground_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 1:
        raise ScaleError("from_camera_height: ground_points 必须是 (N>=1, 3)")
    # 世界 y 轴向上（本仓 coord 契约）；地面点 y 应≈常量
    y_ground = float(np.median(pts[:, 1]))
    est_height = float(eye[1]) - y_ground
    if abs(est_height) < 1e-9:
        raise ScaleError("from_camera_height: 相机与地面重建高度差≈0（无法定尺度）")
    if not (math.isfinite(known_height_m) and known_height_m > 0):
        raise ScaleError("from_camera_height: 已知高度必须 > 0")
    s = known_height_m / est_height
    if s <= 0:
        raise ScaleError("from_camera_height: 解出的尺度为负（相机与地面位置关系不自洽）")
    return ScaleEstimate(s=s, source="camera_height", kind="observed",
                         confidence=confidence,
                         detail={"est_height": round(est_height, 9),
                                 "known_height_m": float(known_height_m)})


# --------------------------------------------------------------------------
# 应用尺度
# --------------------------------------------------------------------------


def apply_to_points(points: Sequence[Sequence[float]], s: float) -> List[List[float]]:
    """点集乘尺度（原点保持）。"""
    return [[float(v) * s for v in p] for p in points]


def apply_to_entities(entities: Sequence[Dict[str, Any]],
                      est: ScaleEstimate) -> List[Dict[str, Any]]:
    """把尺度应用到 entity 列表（center 与 size 同时缩放，并记录来源）。

    ★ 缩放后 `evidence` 增加 `scale_source`，且 `kind` **不因此升级**：
    尺度来自 prior（如物体尺寸）时，实体仍是 prior/inferred，不得因为"有了米制数字"
    就标成 observed。
    """
    out = []
    for e in entities:
        e2 = {k: (dict(v) if isinstance(v, dict) else
                  (list(v) if isinstance(v, list) else v)) for k, v in e.items()}
        g = e2["geometry"]
        g["center"] = [float(v) * est.s for v in g["center"]]
        g["size"] = [float(v) * est.s for v in g["size"]]
        ev = e2["evidence"]
        ev["scale"] = est.to_dict()
        out.append(e2)
    return out
