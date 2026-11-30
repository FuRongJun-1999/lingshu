# -*- coding: utf-8 -*-
"""segment_graph · Felzenszwalb 图分割（降采样版，不要求边缘闭合）。

为什么换到这个：
  · 颜色洪泛（`recon2d.extract_regions`）：要求"同物体同色 + 硬边界"，真实照片不满足；
  · 边缘分割（`segment_edges`）：要求**边缘闭合**。实测"雾中机械"主体与背景渐变融合，
    30 组参数全失败（机械与天空始终同区）；
  · 本模块（Felzenszwalb & Huttenlocher 2004）：从像素开始按**"内部差异 vs 边界差异"**
    合并相邻区域，**不需要边缘闭合**，对渐变友好。

算法（原文 §3）：
  1. 每像素一区域，Int(C)=0，size(C)=1；
  2. 所有 4-邻接边按颜色 L1 差升序；
  3. 依次取边 (a,b)：若 w ≤ min(Int(A)+k/size(A), Int(B)+k/size(B)) 则合并；
  4. 合并后 Int = max(Int_A, Int_B, w)，size 相加。

★ 工程约束（实测踩过）：
  · 直接对 1573×570（90 万像素 / 180 万边）跑纯 Python 并查集**超时**（>120 s）；
    因此默认先降采样到 `max_side`，分割完再把标签**最近邻放大**回原尺寸。
    这不是精度妥协——区域边界本来就在像素级不确定；放大只影响边界 1–2 px。
  · `k` 没有"正确值"，只能按目标（区域数 / 主体能否单独分出来）扫。
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

Array = np.ndarray


class GraphSegmentError(ValueError):
    """输入或参数非法。"""


def downsample(img: Array, max_side: int = 512) -> Tuple[Array, float]:
    """最近邻降采样到长边 <= max_side。返回 (小图, 缩放比)。"""
    h, w = img.shape[:2]
    s = min(1.0, float(max_side) / float(max(h, w)))
    if s >= 1.0:
        return img, 1.0
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    ys = (np.arange(nh) / s).astype(np.int32).clip(0, h - 1)
    xs = (np.arange(nw) / s).astype(np.int32).clip(0, w - 1)
    return img[ys][:, xs], s


def upsample_labels(labels: Array, shape: Tuple[int, int]) -> Array:
    """最近邻放大标签到目标尺寸。"""
    h, w = shape
    lh, lw = labels.shape
    ys = (np.arange(h) * lh / float(h)).astype(np.int32).clip(0, lh - 1)
    xs = (np.arange(w) * lw / float(w)).astype(np.int32).clip(0, lw - 1)
    return labels[ys][:, xs]


def _edges(img: Array) -> Tuple[Array, Array, Array]:
    """4-邻接边 (idx_a, idx_b, weight)。权重 = RGB 的 L1 差。"""
    h, w = img.shape[:2]
    f = img.astype(np.int16)
    idx = np.arange(h * w, dtype=np.int32).reshape(h, w)
    wh = np.abs(f[:, 1:, :] - f[:, :-1, :]).sum(axis=2).ravel()
    a1 = idx[:, :-1].ravel()
    b1 = idx[:, 1:].ravel()
    wv = np.abs(f[1:, :, :] - f[:-1, :, :]).sum(axis=2).ravel()
    a2 = idx[:-1, :].ravel()
    b2 = idx[1:, :].ravel()
    return (np.concatenate([a1, a2]),
            np.concatenate([b1, b2]),
            np.concatenate([wh, wv]).astype(np.int32))


def segment(img: Array, *, k: float = 200.0, min_size: int = 100,
            max_side: int = 512) -> Tuple[Array, int, Dict[str, Any]]:
    """图分割。返回 (labels 原尺寸, n_labels, info)。

    `k`：合并阈值系数（颜色 L1 差量纲，越大合并越激进）。
    `min_size`：小于此像素数的区域并入邻域。
    """
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise GraphSegmentError("segment: 需要 (H,W,3) RGB，得到 %r" % (img.shape,))
    H, W = img.shape[:2]
    small, s = downsample(img, max_side=max_side)
    h, w = small.shape[:2]
    n = h * w

    a, b, wt = _edges(small)
    order = np.argsort(wt, kind="stable")

    parent = np.arange(n, dtype=np.int32)
    size = np.ones(n, dtype=np.int32)
    internal = np.zeros(n, dtype=np.float64)

    # 路径压缩用 Python 列表更快（numpy 标量索引有开销）
    par = parent.tolist()
    sz = size.tolist()
    itl = internal.tolist()
    kk = float(k)

    def find(x: int) -> int:
        root = x
        while par[root] != root:
            root = par[root]
        while par[x] != root:
            par[x], x = root, par[x]
        return root

    for e in order.tolist():
        ra = find(a[e])
        rb = find(b[e])
        if ra == rb:
            continue
        wv = wt[e]
        if wv <= itl[ra] + kk / sz[ra] and wv <= itl[rb] + kk / sz[rb]:
            if sz[ra] < sz[rb]:
                ra, rb = rb, ra
            par[rb] = ra
            sz[ra] += sz[rb]
            if wv > itl[ra]:
                itl[ra] = float(wv)
    roots = np.array([find(i) for i in range(n)], dtype=np.int32).reshape(h, w)

    # 小区域并入邻域（向量化：对每个根取首个不同邻根，迭代至稳定）
    uniq, counts = np.unique(roots, return_counts=True)
    n_small = int((counts < min_size).sum())
    if n_small > 0:
        small_roots = set(uniq[counts < min_size].tolist())
        r = roots.copy()
        for _ in range(6):
            moved = 0
            # 四个方向的邻接根
            for sy, sx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                shifted = np.roll(np.roll(r, -sy, axis=0), -sx, axis=1)
                sel = np.isin(r, list(small_roots)) & (shifted != r)
                if sel.any():
                    r[sel] = shifted[sel]
                    moved += int(sel.sum())
            if not moved:
                break
            # 更新 small_roots：只剩仍小的
            u2, c2 = np.unique(r, return_counts=True)
            small_roots = set(u2[c2 < min_size].tolist())
            if not small_roots:
                break
        roots = r

    uniq2, inv = np.unique(roots, return_inverse=True)
    labels_small = (inv.reshape(h, w) + 1).astype(np.int32)
    labels = upsample_labels(labels_small, (H, W)) if s < 1.0 else labels_small
    # 放大可能引入空标签（小图上相邻不同标签在放大后仍不同，不产生空洞）
    n_lab = int(labels.max())
    return labels, n_lab, {"scale": round(s, 4),
                           "work_size": [int(w), int(h)],
                           "n_before_min_size": int(len(uniq)),
                           "n_small_merged": n_small}


def segment_regions(img: Array, *, k: float = 200.0, min_size: int = 100,
                    min_pixels: int = 500, max_regions: int = 64,
                    max_side: int = 512
                    ) -> List[Dict[str, Any]]:
    """图分割 → region 列表（与 `recon2d.extract_regions` 同构）。"""
    img = np.asarray(img)
    H, W = img.shape[:2]
    labels, n, _info = segment(img, k=k, min_size=min_size, max_side=max_side)
    out: List[Dict[str, Any]] = []
    if n == 0:
        return out
    flat = labels.ravel()
    counts = np.bincount(flat, minlength=n + 1)
    fimg = img.reshape(-1, 3).astype(np.float64)
    for lab in range(1, n + 1):
        cnt = int(counts[lab])
        if cnt < min_pixels:
            continue
        sel = flat == lab
        mask = sel.reshape(H, W)
        ys, xs = np.nonzero(mask)
        color = tuple(int(round(v)) for v in fimg[sel].mean(axis=0))
        out.append({"color": color, "pixels": cnt, "mask": mask,
                    "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
    out.sort(key=lambda r: -r["pixels"])
    return out[:max_regions]