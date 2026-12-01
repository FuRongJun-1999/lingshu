# -*- coding: utf-8 -*-
"""recon2d · 二维表征重建（W2-1 / W2-2）。

背景：`repo/lingshu/nn/hex_recon.py` 的路线是「图像 = 像素排布规律 = 连接关系网络」，
但它只序列化 **bbox + 颜色 + 像素数**，复原时只能画轴对齐矩形 ⇒
非矩形区域的**包围盒四角像素必然丢失**（该模块自陈：圆 r=8..18 保真实测 0.9609–0.9900）。

本模块不修改仓库代码（repo/ 只读），而是在工作包里实现**增强版**：
  · `encode_rle` / `decode_rle`：区域形状以行程编码保存（存形状本身，不存包围盒）
  · `build_scene_map`：区域 + 形状 + 颜色 + **分层顺序** + **关系图**
  · `reconstruct`：按画家算法顺序铺 RLE ⇒ 可无损复原
  · 指标：像素保真 / PSNR / 描述体积 / 压缩比

对照口径：同一张图分别走 `hex_recon`（bbox）与本模块（RLE），读数并列。

诚实边界：
  · 本模块是**无损形状编码**，不是"理解图像"——层级顺序由面积启发式给出，不是语义遮挡推断
  · RLE 体积随形状复杂度上升（细长/多孔区域可能比 bbox 大很多倍）
  · 真实照片的抗锯齿/渐变会让连通域碎裂 ⇒ 区域数暴涨（需先降噪，未做）
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray

MAP_SCHEMA = "scene2d/1"


# --------------------------------------------------------------------------
# 连通域（复用 hex_recon 的洪泛，但保留完整 mask）
# --------------------------------------------------------------------------


def extract_regions(img: Array, color_th: int = 30,
                    min_pixels: int = 4) -> List[Dict[str, Any]]:
    """按颜色相似度提取连通域，**保留完整 mask**（不只 bbox）。

    返回 [{color, pixels, mask(bool HxW), bbox}]，按面积降序（画家算法：大在后）。
    """
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("extract_regions: 需要 (H,W,3) RGB 图像")
    h, w = img.shape[:2]
    visited = np.zeros((h, w), dtype=bool)
    regions = []
    work = img.astype(np.int16)

    for yy in range(h):
        row = visited[yy]
        for xx in range(w):
            if row[xx]:
                continue
            seed = work[yy, xx]
            mask = np.zeros((h, w), dtype=bool)
            stack = [(yy, xx)]
            while stack:
                y, x = stack.pop()
                if y < 0 or y >= h or x < 0 or x >= w:
                    continue
                if visited[y, x] or mask[y, x]:
                    continue
                if int(np.abs(work[y, x] - seed).sum()) > color_th * 3:
                    continue
                visited[y, x] = True
                mask[y, x] = True
                stack.extend(((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)))
            n = int(mask.sum())
            if n < min_pixels:
                continue
            ys, xs = np.nonzero(mask)
            color = tuple(int(v) for v in work[mask].mean(axis=0))
            regions.append({
                "color": color,
                "pixels": n,
                "mask": mask,
                "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            })
    # 画家算法：大面积先画（在后），小面积后画（在前）
    regions.sort(key=lambda r: -r["pixels"])
    return regions


# --------------------------------------------------------------------------
# RLE 编解码（按行，存形状本身）
# --------------------------------------------------------------------------


def encode_rle(mask: Array) -> List[List[int]]:
    """二值 mask → RLE：[[row, start, length], ...]（只存 True 段）。

    比"整行 bool 展开"省体积；比"只存 bbox"保形状。
    """
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    out: List[List[int]] = []
    for y in range(h):
        row = mask[y]
        if not row.any():
            continue
        x = 0
        while x < w:
            if not row[x]:
                x += 1
                continue
            x0 = x
            while x < w and row[x]:
                x += 1
            out.append([y, int(x0), int(x - x0)])
    return out


def decode_rle(rle: Sequence[Sequence[int]], shape: Tuple[int, int]) -> Array:
    """RLE → 二值 mask。越界段直接裁（不静默扩张）。"""
    h, w = int(shape[0]), int(shape[1])
    mask = np.zeros((h, w), dtype=bool)
    for item in rle:
        if len(item) != 3:
            raise ValueError("decode_rle: 每项必须是 [row, start, length]，得到 %r" % (item,))
        y, x0, ln = int(item[0]), int(item[1]), int(item[2])
        if y < 0 or y >= h:
            continue
        a = max(0, x0)
        b = min(w, x0 + ln)
        if a < b:
            mask[y, a:b] = True
    return mask


# --------------------------------------------------------------------------
# 场景图（区域 + 形状 + 分层 + 关系）
# --------------------------------------------------------------------------


def _touching(m1: Array, m2: Array) -> bool:
    """两 mask 4-邻接相接（膨胀一像素后相交）。"""
    pad = np.pad(m2, 1, mode="constant", constant_values=False)
    nb = (pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:])
    return bool((m1 & nb).any())


def build_scene_map(img: Array, color_th: int = 30,
                    min_pixels: int = 4,
                    with_relations: bool = True) -> Dict[str, Any]:
    """图像 → `scene2d/1` 描述（形状用 RLE、含分层顺序与关系图）。"""
    img = np.asarray(img)
    h, w = img.shape[:2]
    regions = extract_regions(img, color_th=color_th, min_pixels=min_pixels)

    items = []
    for i, r in enumerate(regions):
        items.append({
            "id": i,
            "color": list(r["color"]),
            "pixels": r["pixels"],
            "bbox": r["bbox"],
            "rle": encode_rle(r["mask"]),
        })

    relations = []
    if with_relations and len(regions) > 1:
        masks = [r["mask"] for r in regions]
        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                # 分层顺序：regions 已按面积降序 ⇒ j 在后（更靠前）
                if _touching(masks[i], masks[j]):
                    relations.append({"src": j, "dst": i, "kind": "adjacent"})
                # 包含：小区域完全落在大区域内
                small, big = (i, j) if regions[i]["pixels"] <= regions[j]["pixels"] else (j, i)
                if regions[small]["pixels"] < regions[big]["pixels"]:
                    if not (masks[small] & ~masks[big]).any():
                        relations.append({"src": big, "dst": small, "kind": "contains"})

    return {
        "schema": MAP_SCHEMA,
        "image_size": [int(w), int(h)],
        "n_regions": len(items),
        "draw_order": [it["id"] for it in items],   # 画家算法顺序（先大后小）
        "regions": items,
        "relations": relations,
    }


def reconstruct(desc: Dict[str, Any]) -> Array:
    """从 `scene2d/1` 复原图像（按 draw_order 铺 RLE）。

    背景（未被任何区域覆盖的像素）填 0 —— 与原图若有背景区域则会覆盖到。
    """
    if desc.get("schema") != MAP_SCHEMA:
        raise ValueError("reconstruct: schema 必须是 %r" % MAP_SCHEMA)
    w, h = int(desc["image_size"][0]), int(desc["image_size"][1])
    out = np.zeros((h, w, 3), dtype=np.uint8)
    by_id = {it["id"]: it for it in desc["regions"]}
    for rid in desc["draw_order"]:
        it = by_id[rid]
        mask = decode_rle(it["rle"], (h, w))
        out[mask] = np.array(it["color"], dtype=np.uint8)
    return out


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------


def pixel_accuracy(orig: Array, recon: Array, per_channel: int = 8) -> float:
    """逐像素匹配率：三通道差都 ≤ per_channel 记对（与 hex_recon 同口径）。"""
    a = np.asarray(orig, dtype=np.int16)
    b = np.asarray(recon, dtype=np.int16)
    if a.shape != b.shape:
        raise ValueError("pixel_accuracy: 形状不一致 %s vs %s" % (a.shape, b.shape))
    ok = (np.abs(a - b) <= per_channel).all(axis=2)
    return float(ok.mean())


def psnr(orig: Array, recon: Array) -> float:
    a = np.asarray(orig, dtype=np.float64)
    b = np.asarray(recon, dtype=np.float64)
    mse = float(((a - b) ** 2).mean())
    if mse <= 0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def describe_size(desc: Dict[str, Any], as_json: bool = True) -> int:
    """描述体积（字节）。"""
    import json
    if as_json:
        return len(json.dumps(desc, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return sum(len(str(v)) for v in desc.get("regions", []))


def compression_ratio(desc: Dict[str, Any]) -> float:
    """原始 RGB 体积 / 描述体积。"""
    w, h = desc["image_size"]
    raw = int(w) * int(h) * 3
    return raw / max(1, describe_size(desc))


def bbox_only_map(img: Array, color_th: int = 30, min_pixels: int = 4) -> Dict[str, Any]:
    """对照组：只存 bbox（复刻 hex_recon 的口径），用于并列读数。"""
    img = np.asarray(img)
    h, w = img.shape[:2]
    regions = extract_regions(img, color_th=color_th, min_pixels=min_pixels)
    items = []
    for i, r in enumerate(regions):
        items.append({"id": i, "color": list(r["color"]), "pixels": r["pixels"],
                      "bbox": r["bbox"]})
    return {"schema": "scene2d/bbox", "image_size": [int(w), int(h)],
            "n_regions": len(items), "draw_order": [it["id"] for it in items],
            "regions": items}


def reconstruct_bbox(desc: Dict[str, Any]) -> Array:
    """按 bbox 铺矩形（= hex_recon 的复原方式）。"""
    w, h = int(desc["image_size"][0]), int(desc["image_size"][1])
    out = np.zeros((h, w, 3), dtype=np.uint8)
    by_id = {it["id"]: it for it in desc["regions"]}
    for rid in desc["draw_order"]:
        it = by_id[rid]
        x0, y0, x1, y1 = it["bbox"]
        out[y0:y1 + 1, x0:x1 + 1] = np.array(it["color"], dtype=np.uint8)
    return out


# --------------------------------------------------------------------------
# 紧凑编码（扁平 RLE + 行/列自适应）
# --------------------------------------------------------------------------


def encode_rle_runs(mask: Array, axis: int = 0) -> List[int]:
    """扁平 RLE：`[line, start, length, line, start, length, ...]`。

    `axis=0` 按行扫描（水平连续段）；`axis=1` 按列扫描（垂直连续段）。
    扁平数组比嵌套数组省掉每段的方括号与逗号（JSON 体积可降 ~30%）。
    """
    mask = np.asarray(mask, dtype=bool)
    if axis == 1:
        mask = mask.T
    h, w = mask.shape
    out: List[int] = []
    for y in range(h):
        row = mask[y]
        if not row.any():
            continue
        x = 0
        while x < w:
            if not row[x]:
                x += 1
                continue
            x0 = x
            while x < w and row[x]:
                x += 1
            out.extend((y, int(x0), int(x - x0)))
    return out


def decode_rle_runs(runs: Sequence[int], shape: Tuple[int, int],
                    axis: int = 0) -> Array:
    """扁平 RLE → mask（`axis` 与编码端一致）。"""
    h, w = int(shape[0]), int(shape[1])
    if axis == 1:
        mask = np.zeros((w, h), dtype=bool)
        th, tw = w, h
    else:
        mask = np.zeros((h, w), dtype=bool)
        th, tw = h, w
    if len(runs) % 3 != 0:
        raise ValueError("decode_rle_runs: 长度必须是 3 的倍数，得到 %d" % len(runs))
    for i in range(0, len(runs), 3):
        y, x0, ln = int(runs[i]), int(runs[i + 1]), int(runs[i + 2])
        if y < 0 or y >= th:
            continue
        a = max(0, x0)
        b = min(tw, x0 + ln)
        if a < b:
            mask[y, a:b] = True
    return mask.T if axis == 1 else mask


def _runs_size(runs: Sequence[int]) -> int:
    """扁平 RLE 的 JSON 体积估计（不含外层括号的近似）。"""
    return sum(len(str(v)) + 1 for v in runs)


def encode_mask_compact(mask: Array) -> Dict[str, Any]:
    """形状 → 紧凑描述 {axis, runs}（自动选行/列中更省的）。"""
    r_row = encode_rle_runs(mask, axis=0)
    r_col = encode_rle_runs(mask, axis=1)
    if _runs_size(r_col) < _runs_size(r_row):
        return {"axis": 1, "runs": r_col}
    return {"axis": 0, "runs": r_row}


def decode_mask_compact(enc: Dict[str, Any], shape: Tuple[int, int]) -> Array:
    return decode_rle_runs(enc["runs"], shape, axis=int(enc.get("axis", 0)))


def build_scene_map_compact(img: Array, color_th: int = 30,
                            min_pixels: int = 4) -> Dict[str, Any]:
    """`scene2d/1` 的紧凑版：形状用扁平自适应 RLE，不存冗余 bbox。"""
    img = np.asarray(img)
    h, w = img.shape[:2]
    regions = extract_regions(img, color_th=color_th, min_pixels=min_pixels)
    items = []
    for i, r in enumerate(regions):
        enc = encode_mask_compact(r["mask"])
        items.append({"id": i, "color": list(r["color"]), **enc})
    return {
        "schema": MAP_SCHEMA,
        "image_size": [int(w), int(h)],
        "n_regions": len(items),
        "draw_order": [it["id"] for it in items],
        "regions": items,
        "relations": [],
    }


def reconstruct_compact(desc: Dict[str, Any]) -> Array:
    """紧凑描述 → 图像。"""
    w, h = int(desc["image_size"][0]), int(desc["image_size"][1])
    out = np.zeros((h, w, 3), dtype=np.uint8)
    by_id = {it["id"]: it for it in desc["regions"]}
    for rid in desc["draw_order"]:
        it = by_id[rid]
        mask = decode_mask_compact(it, (h, w))
        out[mask] = np.array(it["color"], dtype=np.uint8)
    return out


# ---- 颜色量化路径（v0.30）：让抗锯齿被量化吸收 ----

def quantize_colors(img: Array, n_colors: int = 32, *, iters: int = 12,
                    sample: int = 6000, seed: int = 0) -> Dict[str, Any]:
    """把图像量化到 n_colors 种颜色（纯 numpy k-means）。

    ★ 为什么需要（v0.29 的诊断）：真实照片的像素保真只有 0.23，根因不是"形状编码错了"，
      而是**同一条视觉连续区域里像素值连续变化**（抗锯齿/渐变），
      而 RLE 每个区域只存**一个颜色**。
      量化把这条连续变化压成有限的几级，于是"一区一色"重新成立。

    返回 {img, palette, assign, inertia}。
    """
    a = np.asarray(img)
    if a.ndim != 3:
        raise ValueError("quantize_colors: 需要 (H,W,C)，得到 %r" % (a.shape,))
    h, w, c = a.shape
    px = a.reshape(-1, c).astype(np.float64)
    n = px.shape[0]
    if n_colors < 1:
        raise ValueError("quantize_colors: n_colors 必须 ≥1")
    rng = np.random.default_rng(seed)
    k = min(int(n_colors), n)
    sub = px if n <= sample else px[rng.choice(n, size=int(sample), replace=False)]
    # k-means++ 式初始化：先随机取一个，再按距离平方加权取其余
    cent = [sub[int(rng.integers(len(sub)))]]
    d2 = ((sub - cent[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        tot = float(d2.sum())
        if tot <= 0:
            cent.append(sub[int(rng.integers(len(sub)))])
        else:
            idx = int(rng.choice(len(sub), p=d2 / tot))
            cent.append(sub[idx])
            d2 = np.minimum(d2, ((sub - cent[-1]) ** 2).sum(axis=1))
    C = np.asarray(cent, dtype=np.float64)
    for _ in range(int(iters)):
        # 分块分配，避免 (N×k×C) 峰值内存
        assign = np.empty(n, dtype=np.int32)
        step = max(1, 200000 // max(k, 1))
        for s in range(0, n, step):
            blk = px[s:s + step]
            dd = ((blk[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            assign[s:s + step] = np.argmin(dd, axis=1)
        newC = np.empty_like(C)
        for j in range(k):
            m = assign == j
            newC[j] = px[m].mean(axis=0) if m.any() else C[j]
        if np.allclose(newC, C, atol=1e-9):
            C = newC
            break
        C = newC
    out = C.astype(a.dtype).reshape(1, k, c)[0][assign].reshape(h, w, c)
    inertia = float(((px - C[assign]) ** 2).sum(axis=1).mean())
    return {"img": out, "palette": C.tolist(), "assign": assign,
            "inertia": inertia}


def build_scene_map_quantized(img: Array, *, n_colors: int = 32,
                              color_th: int = 1, min_pixels: int = 4,
                              seed: int = 0) -> Dict[str, Any]:
    """先颜色量化再建 RLE 场景图（量化后区域天然一区一色）。"""
    q = quantize_colors(img, n_colors=n_colors, seed=seed)
    desc = build_scene_map(q["img"], color_th=color_th, min_pixels=min_pixels)
    desc = dict(desc)
    desc["quantization"] = {"n_colors": int(n_colors),
                            "inertia": round(float(q["inertia"]), 4)}
    return desc


def reconstruct_quantized(desc: Dict[str, Any]) -> Array:
    """量化路径的复原（与 reconstruct 同语义，量化色已是区域单色）。"""
    return reconstruct(desc)
