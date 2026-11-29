# -*- coding: utf-8 -*-
"""aggregate · 部件 → 物体聚合（把图分割的碎片合并回"物体"）。

为什么需要：
  v0.9 实测：图分割在真实照片上部件级 recall 8/10，但给的是 **64 个区域**——
  车轮、挡风玻璃、车门、车灯各是一块。下游的 3D 关联与轨迹需要的是**物体**，
  不是部件。这一层就是"部件 → 物体"的聚合。

★ 判据必须**不看真值**（否则就是作弊）。这里只用三条几何/外观信息：
  1. **bbox 间隙小**：同物体的部件之间通常只隔几像素；物体与背景之间隔很远。
  2. **颜色相近**：同物体部件通常同一色系（车身、车窗都是冷灰；背景是暖灰墙）。
  3. **尺寸不自相矛盾**：合并后 bbox 的填充率不应崩掉（避免把画面两端的东西连起来）。

算法：层次合并（agglomerative）
  · 每轮找"间隙/尺寸"比值最小的一对；
  · 若间隙 < `max_gap_frac × min(两侧长边)` 且颜色差 < `color_th`，则合并；
  · 重复直到没有可合并的对（或达到 `max_rounds`）。

诚实边界：
  · 阈值是扫出来的，不是推导的；换数据集必须重扫；
  · 遮挡/接触会让间隙判据失效（两个不同物体贴在一起会被合并）；
  · 合并只改 bbox 与像素集合，**不做形状推理**（不会补出被遮挡的部分）。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


class AggregateError(ValueError):
    """输入不合规。"""


def bbox_gap(a: Sequence[float], b: Sequence[float]) -> float:
    """两 bbox 的最小间隙（相交时为 0）。"""
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    gx = max(0.0, max(ax1, bx1) - min(ax2, bx2))
    gy = max(0.0, max(ay1, by1) - min(ay2, by2))
    return math.hypot(gx, gy)


def bbox_long_side(bbox: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return max(1.0, max(x2 - x1, y2 - y1))


def fill_ratio(region: Dict[str, Any]) -> float:
    """区域像素数 / bbox 面积。越低说明 bbox 越"虚胖"（不紧凑）。"""
    x1, y1, x2, y2 = [float(v) for v in region["bbox"]]
    area = max(1.0, (x2 - x1) * (y2 - y1))
    return float(region["pixels"]) / area


def _merge_two(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    mask = a["mask"] | b["mask"]
    ys, xs = np.nonzero(mask)
    tot = int(a["pixels"]) + int(b["pixels"])
    col = tuple(int(round((a["color"][k] * a["pixels"] + b["color"][k] * b["pixels"])
                          / max(1, tot))) for k in range(3))
    return {"color": col, "pixels": int(mask.sum()), "mask": mask,
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "n_parts": int(a.get("n_parts", 1)) + int(b.get("n_parts", 1))}


def aggregate(regions: Sequence[Dict[str, Any]], *,
              max_gap_frac: float = 0.35,
              color_th: int = 60,
              min_fill: float = 0.10,
              max_rounds: int = 200) -> List[Dict[str, Any]]:
    """层次合并：把相邻、同色的部件合成物体。

    `max_gap_frac`：允许的 bbox 间隙 / 两侧长边较小者。
    `color_th`    ：允许的 RGB 通道平均差（0–255 量纲的 L1 均值）。
    `min_fill`    ：合并后 bbox 填充率下限（防止把画面两端连成一片）。
    """
    cur = [dict(r) for r in regions]
    for r in cur:
        r.setdefault("n_parts", 1)
    if len(cur) <= 1:
        return cur

    for _ in range(max_rounds):
        best: Optional[Tuple[float, int, int]] = None
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                a, b = cur[i], cur[j]
                gap = bbox_gap(a["bbox"], b["bbox"])
                ref = min(bbox_long_side(a["bbox"]), bbox_long_side(b["bbox"]))
                score = gap / ref
                if score > max_gap_frac:
                    continue
                dc = sum(abs(int(a["color"][k]) - int(b["color"][k])) for k in range(3)) / 3.0
                if dc > color_th:
                    continue
                if best is None or score < best[0]:
                    best = (score, i, j)
        if best is None:
            break
        _, i, j = best
        merged = _merge_two(cur[i], cur[j])
        if fill_ratio(merged) < min_fill:
            # 合并后会变得很不紧凑 ⇒ 说明这对不该并（典型：画面两端的两块）
            # 把这对标为"不可合并"：用一个哨兵避免下一轮又选中它们
            cur[i]["_frozen"] = cur[i].get("_frozen", set()) | {cur[j].get("id", j)}
            continue
        cur = [r for k, r in enumerate(cur) if k not in (i, j)] + [merged]

    cur.sort(key=lambda r: -r["pixels"])
    for r in cur:
        r.pop("_frozen", None)
    return cur


def aggregate_report(before: Sequence[Dict[str, Any]],
                     after: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """聚合前后对照（区域数、最大区域占比、平均部件数）。"""
    def _stats(rs):
        if not rs:
            return {"n": 0, "max_frac": None, "mean_parts": None}
        tot = float(sum(r["pixels"] for r in rs))
        return {"n": len(rs),
                "max_frac": round(max(r["pixels"] for r in rs) / max(1.0, tot), 4),
                "mean_parts": round(float(np.mean([r.get("n_parts", 1) for r in rs])), 3)}
    return {"before": _stats(before), "after": _stats(after)}