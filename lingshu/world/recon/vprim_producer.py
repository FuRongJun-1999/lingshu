# -*- coding: utf-8 -*-
"""vprim_producer · 确定性 2D 生产者（W4-1）。

背景：本仓 `vprim.py` 只有**数据结构**，没有任何「图像 → VPrim」的生产者
（issue 层面的证据：`grep VPrim(` 在 world/ 内 0 处构造、全仓 0 张真实图）。
本模块补这一环：**确定性**（零 LLM、零训练）地把图像变成 P3 `vprim/1` 列表。

方法（白箱）：
  1. 连通域（复用 `recon2d.extract_regions`：颜色相似度洪泛）
  2. 每区域派生四段词：**颜色-形状-位置-大小**（对齐 hex_recon 的「四段全词」口径）
  3. 置信度 = 面积权重 × 形状规整度 × 边界对比度（三因子，可解释）

诚实边界（★ 2026-10-30 用真实照片实测后大幅收紧）：
  · 这不是目标检测：没有语义类别（"人/车"），只有**外观类别**（"浅红-圆点"）
  · 不做 NMS：重叠区域会各自成 VPrim（重叠在 3D 关联阶段处理）

  · ★★ **真实照片上不可用**（E2 实测，见 experiments/exp_w7_real_images.py）：
      合成渲染图（纯色 + 硬边）上 recall 0.97 / precision 0.93；
      两张真实照片上：
        - 银色跑车（单一主体、灰白棚拍）：15 个连通域，产出 2 个 VPrim，
          两个框都框住整车但语义错误（框的是"灰色均匀区"，不是车）；
        - 科幻机械（暖灰金属 + 暖黄天空渐变）：16 个连通域，
          机械本体（占 30.2%）被判为"背景"丢弃；保留全部后提取到的仍是
          "全画面天空块"（1572×569）与"右半块"（800×561），**主体彻底不可分**。
      根因不是参数：真实照片的颜色是**连续渐变**，颜色空间里主体与背景距离很近，
      洪泛没有可用的边界判据。要跨过去必须换分割方法（边缘/超像素/学习式），
      不是调 color_th。

  · ★ **`drop_background` 的面积启发式在真实照片上是有害的**：
      合成场景里背景铺满画面（>60%），真实照片里**主体常占 30–60%**。
      "占比最大的 = 背景"不成立 —— 实测科幻机械正好卡在 30.2% 被丢掉。
      默认值保留 True 只是为维持既有合成读数不变；真实数据上应显式关掉，
      或用位置/上下文（天空在上、地面在下）判断，而不是面积。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import contracts as C
from .recon2d import extract_regions as _extract_colour
from .segment_graph import segment_regions as _extract_graph

#: 可选分割后端：color = 颜色洪泛（合成图专用）；graph = Felzenszwalb 图分割（真实照片可用）

Array = np.ndarray


# --------------------------------------------------------------------------
# 四段词（颜色-形状-位置-大小）
# --------------------------------------------------------------------------

#: 低饱和 → 按亮度档命名；高饱和 → 按色相命名
def color_word(rgb: Sequence[int]) -> str:
    r, g, b = [float(v) for v in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    sat = 0.0 if mx <= 0 else (mx - mn) / mx
    if sat < 0.18:
        if mx > 200:
            return "白"
        if mx < 70:
            return "黑"
        return "灰"
    if r >= g and r >= b:
        if g > 0.75 * r:
            return "浅黄"
        if b > 0.6 * r:
            return "浅红" if r > 180 else "紫"
        return "红" if r > 170 else "暗红"
    if g >= r and g >= b:
        if b > 0.75 * g:
            return "青"
        return "绿"
    return "蓝" if b > 150 else "深蓝"


def shape_word(mask: Array) -> str:
    """按宽高比 + 填充率给形状词。"""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return "空"
    w = int(xs.max() - xs.min()) + 1
    h = int(ys.max() - ys.min()) + 1
    area = int(mask.sum())
    fill = area / float(max(1, w * h))
    ar = w / float(max(1, h))
    if fill > 0.92:
        if 0.85 <= ar <= 1.18:
            return "方块"
        return "横条" if ar > 1 else "竖条"
    if fill > 0.72:
        if 0.85 <= ar <= 1.18:
            return "圆点" if area < 2000 else "圆块"
        return "横椭圆" if ar > 1 else "竖椭圆"
    if ar > 3.0:
        return "细横条"
    if ar < 1.0 / 3.0:
        return "细竖条"
    return "散状"


def position_word(bbox: Sequence[float], shape: Tuple[int, int]) -> str:
    """位置词：上/中/下 × 左/中/右。"""
    w, h = shape[1], shape[0]
    cu = (float(bbox[0]) + float(bbox[2])) / 2.0
    cv = (float(bbox[1]) + float(bbox[3])) / 2.0
    fy = cv / max(1.0, h)
    fx = cu / max(1.0, w)
    vy = "上" if fy < 1 / 3 else ("下" if fy > 2 / 3 else "中")
    vx = "左" if fx < 1 / 3 else ("右" if fx > 2 / 3 else "中")
    return vy + vx


def size_word(pixels: int, shape: Tuple[int, int]) -> str:
    frac = pixels / float(max(1, shape[0] * shape[1]))
    if frac < 0.01:
        return "小"
    if frac < 0.08:
        return "中"
    return "大"


def appearance_category(color: Sequence[int], mask: Array,
                        bbox: Sequence[float], shape: Tuple[int, int]) -> str:
    """外观类别 = 颜色-形状-位置-大小（四段全词）。"""
    return "%s-%s-%s-%s" % (color_word(color), shape_word(mask),
                            position_word(bbox, shape),
                            size_word(int(mask.sum()), shape))


# --------------------------------------------------------------------------
# 碎片合并（解决过分割）
# --------------------------------------------------------------------------


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(x) for x in a]
    bx1, by1, bx2, by2 = [float(x) for x in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return 0.0 if ua <= 0 else inter / ua


def _bbox_gap(a: Sequence[float], b: Sequence[float]) -> float:
    """两 bbox 的最小间隙（像素）。相交或包含时为 0。"""
    ax1, ay1, ax2, ay2 = [float(x) for x in a]
    bx1, by1, bx2, by2 = [float(x) for x in b]
    gx = max(0.0, max(ax1, bx1) - min(ax2, bx2))
    gy = max(0.0, max(ay1, by1) - min(ay2, by2))
    return math.hypot(gx, gy)


def _edge_aligned(a: Sequence[float], b: Sequence[float],
                  tol: float = 4.0) -> bool:
    """两 bbox 是否"沿一条直边切开"（左右并排且上下对齐，或上下排列且左右对齐）。

    ★ 这是区分"同一物体被切成两半"与"两个相邻的不同物体"的唯一可靠 2D 信号：
      · 切成两半：**共享完整的对边**（上下边界完全一致，只在中间断开）；
      · 两个相邻物体：边界只在局部相接，另一维多半错位。
    实测 depth 场景两个同色方块，y1 差 45 px ⇒ 不是切开 ⇒ 不该合并。
    """
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    # 左右并排：上下边界对齐
    if abs(ay1 - by1) <= tol and abs(ay2 - by2) <= tol:
        return True
    # 上下排列：左右边界对齐
    if abs(ax1 - bx1) <= tol and abs(ax2 - bx2) <= tol:
        return True
    return False


def merge_fragments(regions: List[Dict[str, Any]], *,
                    color_th: int = 45,
                    iou_th: float = 0.45,
                    min_area_ratio: float = 0.18,
                    gap_tol: float = 3.0,
                    fragment_ratio: float = 0.20,
                    max_rounds: int = 8) -> List[Dict[str, Any]]:
    """把过分割的碎片合并回物体。

    合并判据（同时满足）：
      1. **颜色相近**：两区域平均色差 ≤ `color_th`
      2. **几何粘连**（任一成立）：
         · bbox IoU ≥ `iou_th`（重叠）
         · bbox 间隙 ≤ `gap_tol` 像素（**相邻**——渲染边缘会把一块切成两半，
           两半的 bbox 恰好相接，IoU 却是 0；漏掉这条会导致"永远合不上"）
         · 小区域面积 < `min_area_ratio` × 大区域且 bbox 相交（碎屑贴大块）

    为什么需要：渲染图的渐变/阴影/抗锯齿会把一个物体切成多块连通域
    （实测 basic 场景：3 个物体 → 6–8 个区域，precision 仅 0.53）。
    """
    cur = [dict(r) for r in regions]
    for _ in range(max_rounds):
        changed = False
        merged_flags = [False] * len(cur)
        out: List[Dict[str, Any]] = []
        for i in range(len(cur)):
            if merged_flags[i]:
                continue
            a = cur[i]
            for j in range(i + 1, len(cur)):
                if merged_flags[j]:
                    continue
                b = cur[j]
                dc = sum(abs(int(a["color"][k]) - int(b["color"][k])) for k in range(3))
                if dc > color_th * 3:
                    continue
                iou = _bbox_iou(a["bbox"], b["bbox"])
                gap = _bbox_gap(a["bbox"], b["bbox"])
                inter = iou > 0
                small, big = (a, b) if a["pixels"] <= b["pixels"] else (b, a)
                tiny_on_big = inter and (small["pixels"] <= min_area_ratio * big["pixels"])
                # ★ 判据收紧（v0.12）：单纯"相邻"不足以合并——
                #   两个**大小相近**的同类物体常常也相邻（depth 场景三个同色方块
                #   就有两个 bbox 相接），只按 gap 合并会把它们并成一个，
                #   实测 recall 从 1.000 掉到 0.667。
                #   相邻判据只在"小区域确实是碎屑"时才生效。
                frag_like = small["pixels"] <= fragment_ratio * big["pixels"]
                aligned = _edge_aligned(a["bbox"], b["bbox"])
                if not (iou >= iou_th
                        or (gap <= gap_tol and (frag_like or aligned))
                        or tiny_on_big):
                    continue
                # 合并 b 进 a
                mask = a["mask"] | b["mask"]
                ys, xs = np.nonzero(mask)
                tot = int(a["pixels"]) + int(b["pixels"])
                col = tuple(int(round((a["color"][k] * a["pixels"] + b["color"][k] * b["pixels"])
                                      / max(1, tot))) for k in range(3))
                a = {"color": col, "pixels": int(mask.sum()), "mask": mask,
                     "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]}
                cur[i] = a
                merged_flags[j] = True
                changed = True
            out.append(cur[i])
        cur = out
        if not changed:
            break
    cur.sort(key=lambda r: -r["pixels"])
    return cur


# --------------------------------------------------------------------------
# 置信度（三因子）
# --------------------------------------------------------------------------


def _boundary_contrast(img: Array, mask: Array) -> float:
    """区域边界两侧的 RGB 差异（0..1）。边界越清楚，越可信。"""
    pad = np.pad(mask, 1, mode="constant", constant_values=False)
    ring = (pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]) & ~mask
    if not mask.any() or not ring.any():
        return 0.0
    inside = img[mask].astype(np.float64).mean(axis=0)
    outside = img[ring].astype(np.float64).mean(axis=0)
    return float(np.abs(inside - outside).mean() / 255.0)


def _compactness(mask: Array) -> float:
    """4π·A / P²（圆=1，细长→0）。用来给"形状规则性"打分。"""
    area = int(mask.sum())
    if area == 0:
        return 0.0
    pad = np.pad(mask, 1, mode="constant", constant_values=False)
    boundary = mask & ~(pad[:-2, 1:-1] & pad[2:, 1:-1]
                         & pad[1:-1, :-2] & pad[1:-1, 2:])
    perim = int(boundary.sum())
    if perim == 0:
        return 0.0
    return float(min(1.0, 4.0 * math.pi * area / (perim * perim)))


# --------------------------------------------------------------------------
# 主入口
# --------------------------------------------------------------------------


def _segment_regions(img: Array, *, segmenter: str, color_th: int,
                     min_pixels: int, graph_k: float, max_regions: int,
                     merge_similar: bool = True, merge_color_th: int = 45):
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("produce: 需要 (H,W,3) RGB 图像，得到 %r" % (img.shape,))
    if segmenter == "graph":
        regions = _extract_graph(img, k=graph_k, min_size=max(60, min_pixels // 4),
                                 min_pixels=min_pixels, max_regions=max_regions)
    elif segmenter == "color":
        regions = _extract_colour(img, color_th=color_th, min_pixels=min_pixels)
    else:
        raise ValueError("produce: segmenter 只支持 color/graph，得到 %r" % (segmenter,))
    if merge_similar:
        regions = merge_fragments(regions, color_th=merge_color_th)
    return regions


def produce(img: Array, *, view_id: str, frame_id: int = 0, tick: int = 0,
            ts: float = 0.0, color_th: int = 60, min_pixels: int = 24,
            max_regions: int = 64, source: str = "vprim_producer",
            drop_background: bool = False,
            background_frac: float = 0.30,
            merge_similar: bool = True,
            merge_color_th: int = 45,
            segmenter: str = "graph",
            graph_k: float = 200.0,
            ) -> List[Dict[str, Any]]:
    """图像 → P3 `vprim/1` 列表（已通过契约校验）。

    `drop_background` **默认 False**（v0.11 改，此前 True）：
      两条背景判据实测都不可靠——面积判据会被 30–60% 的主体触发（机械 30.2% 被误丢），
      "接触画面边缘"判据也被跑车那张图否掉（最大区域边缘接触率仅 0.045）。
      **2D 阶段不做背景判定，交给 3D**（那里有深度/视差，背景视差为 0 可区分）。
      仍保留该开关，供已知"背景铺满画面"的合成场景显式启用。
    ★ 这会**丢掉"画面里最大的那个东西"**——如果一个真实物体占画面 30% 以上，
      也会被当成背景丢掉。这是**明确的取舍**，不是 bug：
      没有深度/语义时，"背景"与"大物体"不可区分。

    segmenter 选后端（★ 默认 "graph"：两个域共用一个后端）：
      实测两个域都可用（合成 F1：basic 0.857 / occlude 1.000 / cluster 1.000 / depth 0.667；
      真实照片部件级 recall 8/10），所以**默认统一用 graph**，不必按域切后端。
      · "color"：颜色洪泛。合成图专用（F1 0.857~1.0），真实照片不可用。
      · "graph"：Felzenszwalb 图分割（segment_graph）。按「内部差异 vs 边界差异」
        合并，**不要求边缘闭合**，对光照渐变友好。实测能分出跑车的挡风玻璃/车门/车轮
        与机械的左右部件；graph_k 越大合并越激进（区域越少越大）。

    ★★ **真实照片上 color 后端不可用**（E2 实测）：
      颜色洪泛要求"同物体同色 + 硬边界"，而真实照片是**连续渐变**——
      银色跑车在灰白棚拍下出 2 个语义错误的整框；科幻机械（占 30.2%）
      被 `drop_background` 当背景丢掉，保留全部后提取到的仍是天空大块。
      跨过去要换分割方法（边缘/超像素/学习式），不是调 `color_th`。
    """
    img = np.asarray(img)
    regions = _segment_regions(
        img, segmenter=segmenter, color_th=color_th, min_pixels=min_pixels,
        graph_k=graph_k, max_regions=max_regions, merge_similar=merge_similar,
        merge_color_th=merge_color_th)
    h, w = img.shape[:2]
    total = float(h * w)
    n_dropped_bg = 0
    if drop_background:
        kept = []
        for r in regions:
            if r["pixels"] / total > background_frac:
                n_dropped_bg += 1
                continue
            kept.append(r)
        regions = kept
    regions = regions[:max_regions]

    out: List[Dict[str, Any]] = []
    for i, r in enumerate(regions):
        mask = r["mask"]
        area_frac = r["pixels"] / float(h * w)
        size_score = min(1.0, area_frac / 0.05)          # 面积到 5% 即满分
        conf = float(0.45 * size_score
                     + 0.30 * _compactness(mask)
                     + 0.25 * _boundary_contrast(img, mask))
        conf = max(0.05, min(0.99, conf))
        cat = appearance_category(r["color"], mask, r["bbox"], (h, w))
        out.append(C.validate_vprim({
            "schema": C.SCHEMA_VPR,
            "category": cat,
            "bbox": [float(v) for v in r["bbox"]],
            "confidence": round(conf, 4),
            "ts": float(ts),
            "source": source,
            "eid": "vp_%s_%d_%d" % (view_id, frame_id, i),
            "view_id": view_id,
            "frame_id": int(frame_id),
            "tick": int(tick),
        }))
    return out


def produce_all_views(scene_doc: Dict[str, Any], images: Dict[str, Array],
                       **kw) -> Dict[str, List[Dict[str, Any]]]:
    """多视角一起跑生产者：`images[view_id] = HxWx3 数组`。

    `images` 必须覆盖场景里的全部 view_id——**缺视角要显式报错**，
    不能静默当"该视角没有物体"（那会让下游把缺失当稀疏）。
    """
    missing = [v["view_id"] for v in scene_doc["views"]
               if v["view_id"] not in images]
    if missing:
        raise KeyError("produce_all_views: 缺视角图像 %r" % (missing,))
    out: Dict[str, List[Dict[str, Any]]] = {}
    for v in scene_doc["views"]:
        vid = v["view_id"]
        out[vid] = produce(images[vid], view_id=vid, **kw)
    return out


# --------------------------------------------------------------------------
# 与真值的对应性评估（W4 的核心诊断：VPrim 与物体是不是一一对应）
# --------------------------------------------------------------------------


def match_to_gt(vprims: Sequence[Dict[str, Any]],
                gt_boxes: Sequence[Sequence[float]],
                *, iou_th: float = 0.3) -> Dict[str, Any]:
    """按 bbox IoU 贪心匹配 VPrim ↔ GT 物体。

    返回：
      · `matched`     ：匹配对数
      · `recall`      ：GT 被找到的比例
      · `precision`   ：VPrim 是真实体的比例
      · `n_vprim` / `n_gt`
      · `pairs`       ：[(vprim_idx, gt_idx, iou)]

    ★ 这是 W4 的**关键诚实指标**：生产者产出多少个 VPrim 不等于找到多少个物体。
      一对一才是理想；过分割（一个物体多个 VPrim）与欠分割（多个物体一个 VPrim）
      都体现在 recall/precision 的分裂上。
    """
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = [float(v) for v in a]
        bx1, by1, bx2, by2 = [float(v) for v in b]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        ua = (max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
              + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter)
        return 0.0 if ua <= 0 else inter / ua

    cands = []
    for vi, vp in enumerate(vprims):
        for gi, gb in enumerate(gt_boxes):
            iou = _iou(vp["bbox"], gb)
            if iou >= iou_th:
                cands.append((iou, vi, gi))
    cands.sort(reverse=True)
    used_v, used_g, pairs = set(), set(), []
    for iou, vi, gi in cands:
        if vi in used_v or gi in used_g:
            continue
        used_v.add(vi)
        used_g.add(gi)
        pairs.append((vi, gi, round(iou, 4)))
    n_v = len(vprims)
    n_g = len(gt_boxes)
    return {
        "n_vprim": n_v, "n_gt": n_g,
        "matched": len(pairs),
        "recall": round(len(pairs) / n_g, 4) if n_g else None,
        "precision": round(len(pairs) / n_v, 4) if n_v else None,
        "pairs": pairs,
    }
