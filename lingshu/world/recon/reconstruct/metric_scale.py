# -*- coding: utf-8 -*-
"""metric_scale · 多源绝对米制尺度恢复与 WorldState 对齐（纯 NumPy）

★ 为什么需要（v0.45 → v0.46）
  单目 SfM 恢复的 `WorldState` 处于归一化 gauge（|t1| ≡ 1），坐标与尺寸均为相对尺度。
  本模块支持从多个独立物理先验源恢复绝对米制尺度因子 s，并将整个 `WorldState`
  （相机位置 + 实体中心 + 实体尺寸 + 可选点云/网格）统一变换到真实米制世界系。

★ 支持的尺度源
  1. `baseline_priors`：任意两台相机间的已知物理基线距离（如轮距/IMU/GPS 里程）；
  2. `entity_size_priors`：已知参考实体的真实物理尺寸（如门高、标准物体）；
  3. `ground_height_priors`：相机相对地平面（点云最低支撑面）的已知高度。
"""
from __future__ import annotations

import math
import numbers
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..worldstate import WorldState

Array = np.ndarray


class MetricScaleError(ValueError):
    """输入或参数非法。"""


def _try_pos_finite(value: Any) -> Optional[float]:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


def _pos_finite(value: Any, name: str) -> float:
    val = _try_pos_finite(value)
    if val is None:
        raise MetricScaleError(f"{name} 必须是正有限数")
    return val


def _is_pos_finite(value: Any) -> bool:
    return _try_pos_finite(value) is not None


def scale_from_baseline(
    ws: WorldState,
    cam_a: str,
    cam_b: str,
    baseline_m: float,
) -> float:
    """由两台已注册相机之间的真实物理距离估计尺度因子 s。"""
    baseline = _pos_finite(baseline_m, "baseline_m")
    cams = ws.cameras
    if cam_a not in cams or cam_b not in cams:
        raise MetricScaleError("相机不存在：%r / %r" % (cam_a, cam_b))
    pa = np.asarray(cams[cam_a]["extrinsics"]["eye"], dtype=np.float64)
    pb = np.asarray(cams[cam_b]["extrinsics"]["eye"], dtype=np.float64)
    dist = float(np.linalg.norm(pb - pa))
    if dist < 1e-9:
        raise MetricScaleError("两相机中心重合，无法估计尺度")
    return baseline / dist


def scale_from_entity_size(
    ws: WorldState,
    eid: str,
    known_max_dim_m: float,
) -> float:
    """由已知物理实体的最大包围盒维度估计尺度因子 s。"""
    known_dim = _pos_finite(known_max_dim_m, "known_max_dim_m")
    ent = ws.entity(eid)
    est_max = float(max(ent["geometry"]["size"]))
    if est_max < 1e-9:
        raise MetricScaleError("实体 %r 估计尺寸退化" % eid)
    return known_dim / est_max


def fuse_scale_estimates(
    estimates: Sequence[Tuple[str, float, float]],
    *,
    max_spread_ratio: float = 2.0,
) -> Dict[str, Any]:
    """加权中位数融合多个独立尺度源；`estimates` 每项为 (source_name, scale, weight)。"""
    max_ratio = _pos_finite(max_spread_ratio, "max_spread_ratio")
    valid = [
        (nm, float(s), float(w))
        for nm, s, w in estimates
        if _is_pos_finite(s) and _is_pos_finite(w)
    ]
    if not valid:
        return {"ok": False, "reason": "无有效尺度先验源"}
    scales = np.asarray([x[1] for x in valid], dtype=np.float64)
    weights = np.asarray([x[2] for x in valid], dtype=np.float64)
    # 加权中位数
    order = np.argsort(scales)
    s_sorted = scales[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    med_idx = int(np.searchsorted(cum_w, 0.5 * float(cum_w[-1])))
    s_fused = float(s_sorted[min(med_idx, len(s_sorted) - 1)])

    spread = float(scales.max() / max(scales.min(), 1e-12))
    consistent = spread <= max_ratio
    return {
        "ok": True,
        "scale": s_fused,
        "spread_ratio": round(spread, 4),
        "consistent": consistent,
        "sources": [{"name": nm, "scale": round(s, 6), "weight": w} for nm, s, w in valid],
    }


def apply_metric_scale(
    ws: WorldState,
    scale: float,
    *,
    coordinate_frame: str = "world_metric",
) -> WorldState:
    """将尺度因子 s 应用到新 WorldState 副本的所有相机与实体（不破坏原对象）。"""
    s = _pos_finite(scale, "scale")
    out = WorldState(tick=ws.tick, tick_hz=ws.tick_hz, t=ws.t)
    for vid, cam in ws.cameras.items():
        c_new = {
            **cam,
            "intrinsics": dict(cam["intrinsics"]),
            "extrinsics": {
                **cam["extrinsics"],
                "eye": [float(v) * s for v in cam["extrinsics"]["eye"]],
            },
            "coordinate_frame": coordinate_frame,
        }
        out.add_camera(vid, c_new)

    for ent in ws.entities:
        g = ent["geometry"]
        ev = ent["evidence"]
        app = ent.get("appearance") or {}
        t_info = ent.get("time") or {}
        out.add(
            ent["category"],
            tuple(float(v) * s for v in g["center"]),
            tuple(float(v) * s for v in g["size"]),
            kind=ev["kind"],
            provenance=ev.get("provenance"),
            prior_source=ev.get("prior_source"),
            confidence=float(ev.get("confidence", 0.5)),
            shape=g.get("shape", "box"),
            color=tuple(app["color"]) if app.get("color") else None,
            eid=ent["eid"],
            verification=ev.get("verification"),
            credibility=ev.get("credibility"),
            attrs={**(ent.get("attrs") or {}), "metric_scale": s},
            observed_tick=t_info.get("observed_tick"),
        )

    for rel in ws.relations:
        out.relate(rel["src"], rel["dst"], kind=rel["kind"],
                   weight=rel["weight"], provenance=rel.get("provenance"),
                   ts=rel.get("ts"))
    return out
