# -*- coding: utf-8 -*-
"""w2_utility · 二维表征的**下游可用性**指标（替代像素保真）。

★ 动机（v0.27 提出的问题）：
  v2.1 把「像素保真 ≥0.95、PSNR ≥25dB」写成 W2 的 DoD。真实照片实测只有
  0.193–0.327 / 18.9–20.8dB ⇒ 0/10 达标。
  但**这个目标与世界模型的用途并不强相关**：世界模型需要的是实体与关系，
  不是像素级复原。

  所以真正该问的是：**W2 的紧凑表征，能不能保住下游（W4 语义重建）要用的结构？**

★ 指标设计：
  1. 对同一张图，分别在**原图**与**W2 重构图**上跑同一个分割器（graph 后端）；
  2. 用 IoU 把两批区域配对；
  3. 报：
     · `structure_recall`：原图区域中有多少能在重构图里找到对应（IoU≥th）；
     · `structure_precision`：重构图区域中有多少对应得上原图；
     · `matched_iou_median`：配对上的区域 IoU 中位；
     · `count_ratio`：重构图区域数 / 原图区域数。

★ 反自证：
  · 基准是**原图自己的分割结果**，不是被测系统产出的"真值"；
  · 同时给**对照**：把重构图换成"纯色占位图"（信息几乎为零），
    其结构召回必须显著更低 —— 否则说明本指标没有判别力。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .recon2d import build_scene_map, reconstruct

Array = np.ndarray


class UtilityError(ValueError):
    """输入或参数非法。"""


def masks_from_regions(map_doc: Dict[str, Any]) -> List[Array]:
    """从 scene2d 描述里取出各区域的布尔掩码。"""
    out = []
    for r in (map_doc.get("regions") or []):
        m = r.get("mask")
        if m is None:
            continue
        out.append(np.asarray(m, dtype=bool))
    return out


def region_masks(img: Array, *, segmenter: str = "graph",
                 color_th: int = 30, min_pixels: int = 40,
                 graph_k: float = 200.0) -> List[Array]:
    """对一张图跑分割，返回区域掩码列表（按像素数降序）。

    注意：`vprim_producer.produce` 不接受 `max_side`（分割器内部自己降采样），
    所以调用方要控制耗时就先自己把图缩小。
    """
    from . import vprim_producer as VP
    vps = VP.produce(img, view_id="v", segmenter=segmenter, color_th=color_th,
                     min_pixels=min_pixels, drop_background=False,
                     graph_k=graph_k)
    out = []
    for v in vps:
        bbox = v.get("bbox")
        if not bbox:
            continue
        x0, y0, x1, y1 = [int(round(float(t))) for t in bbox[:4]]
        h, w = img.shape[:2]
        m = np.zeros((h, w), dtype=bool)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1 + 1), min(h, y1 + 1)
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = True
        out.append(m)
    out.sort(key=lambda mm: -int(mm.sum()))
    return out


def iou(a: Array, b: Array) -> float:
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return inter / union if union else 0.0


def match_masks(ref: Sequence[Array], test: Sequence[Array],
                iou_th: float = 0.3) -> Dict[str, Any]:
    """贪心 IoU 配对（每个 test 至多配一个 ref）。"""
    if not ref or not test:
        return {"recall": 0.0, "precision": 0.0, "matched": 0,
                "iou_median": None, "n_ref": len(ref), "n_test": len(test)}
    used = set()
    ious: List[float] = []
    for t in test:
        best, best_i = 0.0, -1
        for i, r in enumerate(ref):
            if i in used:
                continue
            v = iou(r, t)
            if v > best:
                best, best_i = v, i
        if best_i >= 0 and best >= iou_th:
            used.add(best_i)
            ious.append(best)
    matched = len(ious)
    return {"recall": round(matched / len(ref), 4),
            "precision": round(matched / len(test), 4),
            "matched": matched, "n_ref": len(ref), "n_test": len(test),
            "iou_median": round(float(np.median(ious)), 4) if ious else None}


def preservation(img: Array, recon: Array, *, iou_th: float = 0.3,
                 **seg_kw) -> Dict[str, Any]:
    """在原图与重构图之间比结构（同一分割器、同一参数）。"""
    ref = region_masks(img, **seg_kw)
    test = region_masks(recon, **seg_kw)
    m = match_masks(ref, test, iou_th=iou_th)
    return {"ok": bool(ref), **m, "count_ratio": round(
        len(test) / max(len(ref), 1), 4)}


def utility_report(img: Array, *, color_ths: Sequence[int] = (10, 30, 60),
                   iou_th: float = 0.3, **seg_kw) -> Dict[str, Any]:
    """同一张图上，对比 RLE 重构 与 **纯色占位对照**。"""
    from .recon2d import pixel_accuracy
    rows = []
    for th in color_ths:
        m = build_scene_map(img, color_th=int(th))
        rec = reconstruct(m)
        r = preservation(img, rec, iou_th=iou_th, **seg_kw)
        r["color_th"] = int(th)
        r["pixel_acc"] = round(pixel_accuracy(img, rec), 4)
        rows.append(r)
    # 对照：纯色占位图（把整图填成均值色）—— 信息几乎为零
    flat = np.zeros_like(img)
    flat[:, :] = img.reshape(-1, img.shape[2]).mean(axis=0).astype(img.dtype)
    ctrl = preservation(img, flat, iou_th=iou_th, **seg_kw)
    ctrl["kind"] = "flat_control"
    return {"rows": rows, "control": ctrl}


def entity_boxes(img: Array, *, segmenter: str = "graph", color_th: int = 30,
                 min_pixels: int = 40, graph_k: float = 200.0
                 ) -> List[List[float]]:
    """用 W4 的生产者取实体 bbox 列表（这才是 W2 的**真实下游**）。"""
    from . import vprim_producer as VP
    vps = VP.produce(img, view_id="v", segmenter=segmenter, color_th=color_th,
                     min_pixels=min_pixels, drop_background=False,
                     graph_k=graph_k)
    return [[float(v) for v in v["bbox"][:4]] for v in vps if v.get("bbox")]


def downstream_preservation(img: Array, recon: Array, *, iou_th: float = 0.3,
                            **kw) -> Dict[str, Any]:
    """★ 下游验收：W2 往返后，W4 能提取到的实体还剩多少。

    这是给「够用」下定义的正确方式 —— 不在 W2 内部自比，
    而是看**真正的消费者**（W4 语义重建）受多大影响。

    返回 {ok, n_orig, n_recon, recall, precision, matched}。
    """
    from .real_annotate import match
    b_orig = entity_boxes(img, **kw)
    b_recon = entity_boxes(recon, **kw)
    if not b_orig:
        return {"ok": False, "reason": "原图上没有实体", "n_orig": 0,
                "n_recon": len(b_recon)}
    # real_annotate.match 需要 dict（含 bbox / name）
    regions = [{"bbox": b, "name": "r%d" % i} for i, b in enumerate(b_recon)]
    gts = [{"bbox": b, "name": "g%d" % i} for i, b in enumerate(b_orig)]
    m = match(regions, gts, iou_th=iou_th)      # (regions, gts) 顺序
    return {"ok": True, "n_orig": len(b_orig), "n_recon": len(b_recon),
            "recall": m.get("recall"), "precision": m.get("precision"),
            "matched": m.get("matched")}


def downstream_report(img: Array, *, color_ths: Sequence[int] = (10, 30, 60),
                      iou_th: float = 0.3, **kw) -> Dict[str, Any]:
    """跨 color_th 的下游验收 + 纯色对照。"""
    from .recon2d import build_scene_map, reconstruct, pixel_accuracy
    rows = []
    for th in color_ths:
        rec = reconstruct(build_scene_map(img, color_th=int(th)))
        r = downstream_preservation(img, rec, iou_th=iou_th, **kw)
        r["color_th"] = int(th)
        r["pixel_acc"] = round(pixel_accuracy(img, rec), 4)
        rows.append(r)
    flat = np.zeros_like(img)
    flat[:, :] = img.reshape(-1, img.shape[2]).mean(axis=0).astype(img.dtype)
    ctrl = downstream_preservation(img, flat, iou_th=iou_th, **kw)
    ctrl["kind"] = "flat_control"
    return {"rows": rows, "control": ctrl}
