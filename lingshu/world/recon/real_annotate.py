# -*- coding: utf-8 -*-
"""real_annotate · 真实照片上的 recall/precision（用最小人工标注做真值）。

★ 这个模块存在的理由：
  v0.7/v0.8 里"真实照片上的 recall/precision"一直算不出来——因为没有标注。
  只能报"主体点与背景点是否分开"这种单点判据。
  有了 `bench/annotations/real_images.json`（AI 目视估计，误差约 ±20 px）后，
  终于可以算 IoU 匹配的 recall/precision 了。

诚实边界：
  · 标注是**目视估计**，不是专业标注；误差约 ±20 px；
  · 只在 2 张图上标了 2 个物体 + 10 个部件 ⇒ 样本极小，读数只能看量级；
  · 物体级与部件级必须**分开报**：图分割给的是部件，拿部件去比整车 bbox 必然低。
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def load(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return 0.0 if ua <= 0 else inter / ua


def match(regions: Sequence[Dict[str, Any]], gts: Sequence[Dict[str, Any]],
          *, iou_th: float = 0.3) -> Dict[str, Any]:
    """贪心 IoU 匹配：返回 recall / precision / 匹配对 / 未匹配项。"""
    cands: List[Tuple[float, int, int]] = []
    for ri, r in enumerate(regions):
        for gi, g in enumerate(gts):
            v = iou(r["bbox"], g["bbox"])
            if v >= iou_th:
                cands.append((v, ri, gi))
    cands.sort(reverse=True)
    used_r, used_g, pairs = set(), set(), []
    for v, ri, gi in cands:
        if ri in used_r or gi in used_g:
            continue
        used_r.add(ri)
        used_g.add(gi)
        pairs.append({"region": ri, "gt": gts[gi]["name"], "iou": round(v, 4)})
    ng, nr = len(gts), len(regions)
    return {
        "n_regions": nr, "n_gt": ng, "matched": len(pairs),
        "recall": round(len(pairs) / ng, 4) if ng else None,
        "precision": round(len(pairs) / nr, 4) if nr else None,
        "pairs": pairs,
        "missed": [g["name"] for i, g in enumerate(gts) if i not in used_g],
    }


def evaluate_image(img: np.ndarray, entry: Dict[str, Any],
                   regions_by_method: Dict[str, List[Dict[str, Any]]],
                   *, iou_th: float = 0.3) -> Dict[str, Any]:
    """对一张图，逐方法、逐层级（object / part）算 recall/precision。"""
    objs = entry.get("objects") or []
    parts = entry.get("parts") or []
    out: Dict[str, Any] = {"tag": entry["tag"], "size": entry["size"],
                           "n_objects": len(objs), "n_parts": len(parts),
                           "methods": {}}
    for mname, regions in regions_by_method.items():
        out["methods"][mname] = {
            "object": match(regions, objs, iou_th=iou_th) if objs else None,
            "part": match(regions, parts, iou_th=iou_th) if parts else None,
            "n_regions": len(regions),
        }
    return out