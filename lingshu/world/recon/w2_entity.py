# -*- coding: utf-8 -*-
"""w2_entity · 二维表征 = 直接存"实体与关系"，而不是"像素复原描述"。

★ 立论（v0.30/v0.32 两组对照实验）：
  · v0.30：颜色量化把像素保真提高 **+93%**，下游实体召回只 **+7%**（跨度重叠）；
  · v0.32：改成存 graph 分割器的区域掩码，像素保真 **−90%**，下游召回 **+64%**。

  两个方向相反、结论相同：**像素保真不是"有没有用"的指标。**
  真正决定下游可用性的是：**表征里存的区域边界，和下游要用的区域边界是否同源。**

  v2.1 把 W2 定义成"像素级表征"（RLE 形状 + 单色 + 复原图像），
  而下游（W4）根本不消费像素，它消费**区域**。所以本模块把 W2 的输出改成
  区域实体 + 关系，复原像素只作为可选的调试能力保留。

★ 诚实边界：
  · 本模块的分区直接来自 W4 的同一个分割器 ⇒ 召回高是**结构性保证**，不是独立验证；
    真正的独立验收仍需人工标注或下游任务指标；
  · 描述体积未必小（掩码 RLE + 关系），"压缩"不是本模块的目标；
  · 关系图目前只有 adjacent / contains 两种，且由 bbox 邻近与掩码包含推导，
    不是语义遮挡推断。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .recon2d import MAP_SCHEMA, encode_rle

Array = np.ndarray


class EntityMapError(ValueError):
    """输入或参数非法。"""


def _region_from_bbox(img: Array, bbox: Sequence[float],
                      mask: Optional[Array] = None) -> Optional[Dict[str, Any]]:
    h, w = img.shape[:2]
    if mask is None:
        x0, y0, x1, y1 = [int(round(float(t))) for t in bbox[:4]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1 + 1), min(h, y1 + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        m = np.zeros((h, w), dtype=bool)
        m[y0:y1, x0:x1] = True
    else:
        m = np.asarray(mask, dtype=bool)
        if m.shape != (h, w):
            raise EntityMapError("mask 形状 %r 与图像 %r 不一致" % (m.shape, (h, w)))
    px = img[m]
    if px.size == 0:
        return None
    return {"mask": m, "bbox": bbox, "color": [int(c) for c in px.mean(axis=0)],
            "pixels": int(m.sum())}


def build_entity_map(img: Array, *, segmenter: str = "graph",
                     min_pixels: int = 40, color_th: int = 30,
                     graph_k: float = 200.0,
                     with_relations: bool = True) -> Dict[str, Any]:
    """图像 → `scene2d/1` 描述，区域来自**下游同一个分割器**。

    与 `recon2d.build_scene_map` 的唯一区别：分区用 `vprim_producer.produce`
    （默认 graph 后端），而不是颜色洪泛。这样表征里存的边界与下游要的边界**同源**。
    """
    from . import vprim_producer as VP
    vps = VP.produce(img, view_id="v", segmenter=segmenter, color_th=color_th,
                     min_pixels=min_pixels, drop_background=False, graph_k=graph_k)
    h, w = img.shape[:2]
    regs: List[Dict[str, Any]] = []
    for v in vps:
        b = v.get("bbox")
        if not b:
            continue
        r = _region_from_bbox(img, b)
        if r is not None:
            regs.append(r)
    if not regs:
        raise EntityMapError("build_entity_map: 分割器没有产出任何区域")
    regs.sort(key=lambda r: -r["pixels"])          # 画家算法：先大后小
    items = [{"id": i, "color": r["color"], "pixels": r["pixels"],
              "bbox": r["bbox"], "rle": encode_rle(r["mask"])}
             for i, r in enumerate(regs)]
    relations: List[Dict[str, Any]] = []
    if with_relations and len(regs) > 1:
        masks = [r["mask"] for r in regs]
        for i in range(len(regs)):
            for j in range(i + 1, len(regs)):
                if bool((masks[i] & masks[j]).any()):
                    relations.append({"src": j, "dst": i, "kind": "adjacent"})
                small, big = (i, j) if regs[i]["pixels"] <= regs[j]["pixels"] else (j, i)
                # 小区域完全落在大的里面 ⇒ contains
                if not bool((masks[small] & ~masks[big]).any()):
                    relations.append({"src": big, "dst": small, "kind": "contains"})
    return {"schema": MAP_SCHEMA, "image_size": [int(w), int(h)],
            "n_regions": len(items), "draw_order": [it["id"] for it in items],
            "regions": items, "relations": relations,
            "segmenter": segmenter}


def consume_entities(desc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """下游消费：直接读表征里的区域，**不再分割**。

    返回值与 `vprim_producer.produce` 的 bbox 列表同构，便于用同一套验收。
    """
    if desc.get("schema") != MAP_SCHEMA:
        raise EntityMapError("consume_entities: schema 必须是 %r" % MAP_SCHEMA)
    w, h = int(desc["image_size"][0]), int(desc["image_size"][1])
    out = []
    for it in desc["regions"]:
        out.append({"bbox": [float(t) for t in it["bbox"]],
                    "color": list(it["color"]), "pixels": int(it["pixels"])})
    return out
