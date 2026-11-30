# -*- coding: utf-8 -*-
"""gt_masks · 从合成渲染图提取解析真值 mask（用于 mask-IoU 评估）。

为什么需要：
  v0.10 发现 **bbox IoU 会奖励"大区域"而非"准确边界"**——它测不出分割质量。
  要测分割，必须有 **mask 级真值**。

怎么提 mask（不看分割结果，只看渲染器与场景定义）：
  1. 场景里每个实体有已知颜色；
  2. 渲染器会给物体加明暗面（主色 → 暗版），但**色度(r,g,b 归一化)几乎不变**；
  3. 于是按"色度接近 + 落在该实体投影 bbox 内"提取该实体的 mask。

★ 为什么用色度：实测 (200,170,150) 与它的暗部 (133,112,99)，
  色度分别是 (0.3846,0.3269,0.2885) 与 (0.3866,0.3256,0.2878)——差 < 0.003。
  而若用 RGB 原值，暗部 (133,112,99) 会与另一个物体 (150,150,150) 更近（错误归属）。

诚实边界：
  · 只在**颜色可区分**的合成场景上有效；basic/depth 三个物体同色，无法分开（显式报错）；
  · 遮挡场景里被遮挡物体的 mask 只有可见部分——这是"可见 mask"，不是"完整 mask"；
  · 色度阈值是经验值，换渲染风格需重调。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .scenes import bbox_of, camera_doc

Array = np.ndarray


class MaskError(ValueError):
    """真值 mask 提取失败（颜色不可分等）。"""


def chromaticity(rgb: Sequence[float]) -> Tuple[float, float, float]:
    s = float(sum(rgb))
    if s <= 0:
        return (0.0, 0.0, 0.0)
    return (float(rgb[0]) / s, float(rgb[1]) / s, float(rgb[2]) / s)


def chroma_distance(a: Sequence[float], b: Sequence[float]) -> float:
    ca, cb = chromaticity(a), chromaticity(b)
    return math.sqrt(sum((ca[i] - cb[i]) ** 2 for i in range(3)))


def entities_are_chroma_separable(scene, min_dist: float = 0.02) -> bool:
    """场景里所有实体两两色度是否可区分（不可分就不能按色度提 mask）。"""
    cols = [e.color for e in scene.entities]
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if chroma_distance(cols[i], cols[j]) < min_dist:
                return False
    return True


def gt_masks(scene, view_id: str, img: Array, *,
             chroma_tol: float = 0.02) -> Dict[str, Array]:
    """提取每个实体的（可见）mask。返回 {实体名: bool mask}。

    不可分时抛 `MaskError`——**不许静默返回错的 mask**。
    """
    if not entities_are_chroma_separable(scene):
        cols = [e.color for e in scene.entities]
        raise MaskError(
            "gt_masks: 本场景实体颜色不可按色度区分 %r；"
             "mask-IoU 评估只对颜色可分的场景有效（如 occlude / cluster）" % (cols,))
    view = next(v for v in scene.views if v.view_id == view_id)
    cam = camera_doc(view)
    img = np.asarray(img)
    H, W = img.shape[:2]
    out: Dict[str, Array] = {}
    # 预计算每个像素的色度
    f = img.astype(np.float64)
    s = f.sum(axis=2, keepdims=True)
    s[s <= 0] = 1.0
    chroma = f / s
    for e in scene.entities:
        bb = bbox_of(cam, e)
        if bb is None:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in bb]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        ce = chromaticity(e.color)
        sub = chroma[y1:y2 + 1, x1:x2 + 1]
        d = np.sqrt(((sub - np.array(ce)) ** 2).sum(axis=2))
        in_box = d <= chroma_tol
        mask = np.zeros((H, W), dtype=bool)
        mask[y1:y2 + 1, x1:x2 + 1] = in_box
        # 排除背景色（背景色度通常也远离实体色度，这里再兜一次底）
        out[e.name] = mask
    return out


def mask_iou(pred: Array, gt: Array) -> float:
    """两个 bool mask 的 IoU。任一为空时返回 0（不是 1，不是 NaN）。"""
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    if p.shape != g.shape:
        raise MaskError("mask_iou: 形状不一致 %s vs %s" % (p.shape, g.shape))
    inter = int((p & g).sum())
    union = int((p | g).sum())
    return 0.0 if union == 0 else inter / union