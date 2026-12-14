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
from typing import Any, Dict, List, Sequence

import numpy as np


class ScaleError(ValueError):
    """尺度源不可用（缺参数 / 数值退化 / 输入不自洽）。"""


def _real(value: Any, name: str) -> float:
    if (isinstance(value, (bool, np.bool_, np.timedelta64))
            or not isinstance(value, (int, float, np.integer, np.floating))):
        raise ScaleError(f"{name} 必须是有限实数")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ScaleError(f"{name} 超出浮点范围") from exc
    if not math.isfinite(number):
        raise ScaleError(f"{name} 必须是有限实数")
    return number


def _positive(value: Any, name: str) -> float:
    number = _real(value, name)
    if number <= 0.0:
        raise ScaleError(f"{name} 必须 > 0")
    return number


def _confidence(value: float) -> float:
    number = _real(value, "confidence")
    if not 0.0 <= number <= 1.0:
        raise ScaleError("confidence 必须在 [0, 1] 内")
    return number


def _coordinates(value: Any, name: str, *, vector: bool = False) -> np.ndarray:
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ScaleError(f"{name} 必须是规则坐标数组") from exc
    if vector and raw.shape != (3,):
        raise ScaleError(f"{name} 必须是三维向量")
    if not vector and (raw.ndim != 2 or raw.shape[1] != 3):
        raise ScaleError(f"{name} 必须是 (N, 3) 点集")
    if raw.dtype.kind not in "iuf" or (not isinstance(value, np.ndarray) and any(
            isinstance(x, (bool, np.bool_)) for x in np.asarray(value, dtype=object).flat)):
        raise ScaleError(f"{name} 必须是非布尔实数数组")
    arr = raw.astype(np.float64, copy=False)
    if not np.isfinite(arr).all():
        raise ScaleError(f"{name} 坐标必须有限")
    return arr


def _eye(camera: Dict[str, Any]) -> np.ndarray:
    ext = camera.get("extrinsics") if isinstance(camera, dict) else None
    if not isinstance(ext, dict) or ext.get("eye") is None:
        raise ScaleError("相机缺 extrinsics.eye")
    return _coordinates(ext["eye"], "extrinsics.eye", vector=True)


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
        return {"s": round(_positive(self.s, "s"), 9), "source": self.source, "kind": self.kind,
                "confidence": round(_confidence(self.confidence), 4), "detail": self.detail}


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
    t = _coordinates(est_t, "est_t", vector=True)
    n = math.hypot(*t)
    if not math.isfinite(n) or n < 1e-12:
        raise ScaleError("from_baseline: 估计平移长度为 0（零基线，无法定尺度）")
    known_baseline_m = _positive(known_baseline_m, "known_baseline_m")
    s = _positive(known_baseline_m / n, "s")
    return ScaleEstimate(s=s, source="known_baseline", kind="observed",
                         confidence=_confidence(confidence),
                         detail={"est_t_norm": round(n, 9),
                                 "known_baseline_m": float(known_baseline_m)})


def baseline_from_cameras(cam_a: Dict[str, Any], cam_b: Dict[str, Any]) -> float:
    """从两个 camera/1 的中心距得到基线（米）。"""
    return _real(math.dist(_eye(cam_a), _eye(cam_b)), "baseline")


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
    if (isinstance(axis, (bool, np.bool_, np.timedelta64)) or not isinstance(axis, (int, np.integer))
            or axis not in (0, 1, 2)):
        raise ScaleError("axis 必须是 0、1 或 2 的整数")
    axis = int(axis)
    pts = _coordinates(est_points, "est_points")
    if len(pts) < 2:
        raise ScaleError("from_object_size: est_points 必须是 (N>=2, 3)")
    span = _real(float(pts[:, axis].max()) - float(pts[:, axis].min()), "span")
    if span < 1e-12:
        raise ScaleError("from_object_size: 该轴跨度≈0（退化，换一个轴）")
    known_size_m = _positive(known_size_m, "known_size_m")
    s = _positive(known_size_m / span, "s")
    return ScaleEstimate(s=s, source="object_size", kind="prior",
                         confidence=_confidence(confidence),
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
    eye = _eye(cam)
    pts = _coordinates(ground_points, "ground_points")
    if len(pts) < 1:
        raise ScaleError("from_camera_height: ground_points 必须是 (N>=1, 3)")
    # 世界 y 轴向上（本仓 coord 契约）；地面点 y 应≈常量
    with np.errstate(over="ignore", invalid="ignore"):
        y_ground = _real(np.median(pts[:, 1]), "y_ground")
    est_height = _real(float(eye[1]) - y_ground, "est_height")
    if abs(est_height) < 1e-9:
        raise ScaleError("from_camera_height: 相机与地面重建高度差≈0（无法定尺度）")
    known_height_m = _positive(known_height_m, "known_height_m")
    s = _positive(known_height_m / est_height, "s")
    return ScaleEstimate(s=s, source="camera_height", kind="observed",
                         confidence=_confidence(confidence),
                         detail={"est_height": round(est_height, 9),
                                 "known_height_m": float(known_height_m)})


# --------------------------------------------------------------------------
# 应用尺度
# --------------------------------------------------------------------------


def _scaled(coords: np.ndarray, s: float) -> np.ndarray:
    with np.errstate(over="ignore"):
        result = coords * s
    if not np.isfinite(result).all():
        raise ScaleError("缩放后坐标超出浮点范围")
    return result


def apply_to_points(points: Sequence[Sequence[float]], s: float) -> List[List[float]]:
    """点集乘尺度（原点保持）。"""
    return _scaled(_coordinates(points, "points"), _positive(s, "s")).tolist()


def apply_to_entities(entities: Sequence[Dict[str, Any]],
                      est: ScaleEstimate) -> List[Dict[str, Any]]:
    """把尺度应用到 entity 列表（center 与 size 同时缩放，并记录来源）。

    ★ 缩放后 `evidence` 增加 `scale_source`，且 `kind` **不因此升级**：
    尺度来自 prior（如物体尺寸）时，实体仍是 prior/inferred，不得因为"有了米制数字"
    就标成 observed。
    """
    s = _positive(est.s, "est.s")
    evidence = est.to_dict()
    out = []
    for e in entities:
        e2 = {k: (dict(v) if isinstance(v, dict) else
                  (list(v) if isinstance(v, list) else v)) for k, v in e.items()}
        g = e2["geometry"]
        for name in ("center", "size"):
            g[name] = _scaled(_coordinates(g[name], name, vector=True), s).tolist()
        ev = e2["evidence"]
        ev["scale"] = evidence.copy()
        out.append(e2)
    return out
