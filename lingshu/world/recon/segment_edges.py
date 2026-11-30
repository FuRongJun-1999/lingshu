# -*- coding: utf-8 -*-
"""segment_edges · 基于边缘的分割（替代颜色洪泛，目标：在真实照片上可用）。

为什么必须换：
  `recon2d.extract_regions` 用"颜色相似度洪泛"。它假设"同物体同色 + 硬边界"。
  合成渲染图满足（纯色填充），真实照片不满足——颜色是**连续渐变**，
  暖灰金属与暖黄天空在颜色空间里距离很近。实测两张真实照片全部失败
  （见 experiments/exp_w7_real_images.py 与 v0.7 记录）。

本模块换一个判据：**看梯度，不看绝对颜色**。
  物体内部光照渐变 ⇒ 梯度小 ⇒ 不会被切开；
  物体与背景的交界 ⇒ 梯度大 ⇒ 被边缘挡住。
  这正是"边缘 + 区域"经典思路，与颜色无关。

流程：
  1. 亮度梯度（Sobel 式前向差分，取 RGB 最大通道响应）；
  2. 自适应用百分位取阈值 ⇒ 边界 mask；
  3. 边界**膨胀**（4-邻接，迭代 k 次）让断口闭合；
  4. 非边界区域做连通域（行程 + 并查集，纯 numpy 向量化求行程）；
  5. 过滤小区域、输出与 `recon2d.extract_regions` 同构的 region 字典。

诚实边界：
  · 阈值靠百分位，**弱纹理照片**（大面积同色）会把物体内部也判成边界；
  · 边缘不闭合时光靠膨胀救不回来（膨胀太多会吃掉细长物体）；
  · 仍不做语义：分出来的是"区域"，不是"车/人"。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


class SegmentError(ValueError):
    """分割参数非法或输入不合规。"""


def _gauss_kernel(sigma: float) -> Array:
    r = max(1, int(3.0 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum()


def gaussian_blur(img: Array, sigma: float = 2.0) -> Array:
    """可分离高斯模糊（纯 numpy，无 scipy）。

    ★ 为什么必须先平滑：真实照片里**物体内部纹理的梯度**往往比**物体轮廓**更大
      （科幻机械的桁架结构 vs 机械与天空的交界）。不平滑时，纹理会被判成边界，
      整个物体被切碎——实测机械中心点 (800,300) 直接落在"边界"上，不属于任何区域。
      Canny 也是先高斯再求梯度，这里沿用同一道理。
    """
    if sigma <= 0:
        return np.asarray(img, dtype=np.float64)
    k = _gauss_kernel(float(sigma))
    r = len(k) // 2
    f = np.asarray(img, dtype=np.float64)
    pad = np.pad(f, ((0, 0), (r, r), (0, 0)), mode="edge")
    out = np.zeros_like(f)
    for i, wv in enumerate(k):
        out += wv * pad[:, i:i + f.shape[1], :]
    pad2 = np.pad(out, ((r, r), (0, 0), (0, 0)), mode="edge")
    out2 = np.zeros_like(f)
    for i, wv in enumerate(k):
        out2 += wv * pad2[i:i + f.shape[0], :, :]
    return out2


def gradient_magnitude(img: Array) -> Array:
    """亮度梯度幅值（取 RGB 各通道前向差分绝对值的最大值）。

    用"最大通道"而非"平均"：真实照片里常有只在某通道可见的边界
    但亮度接近（如暖灰 vs 暖黄，蓝通道差得多）。
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise SegmentError("gradient_magnitude: 需要 (H,W,3) RGB，得到 %r" % (img.shape,))
    f = img.astype(np.float64)
    g = np.zeros(f.shape[:2], dtype=np.float64)
    for c in range(3):
        ch = f[:, :, c]
        gx = np.zeros_like(ch)
        gy = np.zeros_like(ch)
        gx[:, :-1] = np.abs(np.diff(ch, axis=1))
        gy[:-1, :] = np.abs(np.diff(ch, axis=0))
        g = np.maximum(g, np.maximum(gx, gy))
    return g


def edge_mask(img: Array, *, percent: float = 88.0,
              min_grad: float = 8.0, sigma: float = 0.0) -> Array:
    """梯度大于分位数阈值的位置标为边界。

    `min_grad` 是绝对下限：平坦照片（如纯色棚拍）整幅梯度都很小，
    此时若只看百分位会把噪声也当边界，加绝对下限可避免。
    """
    src = gaussian_blur(img, sigma) if sigma and sigma > 0 else img
    g = gradient_magnitude(src.astype(np.uint8) if sigma and sigma > 0 else src)
    thr = max(float(np.percentile(g, percent)), float(min_grad))
    return g > thr


def dilate(mask: Array, iterations: int = 1) -> Array:
    """4-邻接二值膨胀（迭代 k 次 ≈ 半径 k 的菱形）。纯 numpy，无 scipy。"""
    m = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(iterations))):
        out = m.copy()
        out[1:, :] |= m[:-1, :]
        out[:-1, :] |= m[1:, :]
        out[:, 1:] |= m[:, :-1]
        out[:, :-1] |= m[:, 1:]
        m = out
    return m


def find_runs(mask: Array) -> Tuple[Array, Array, Array]:
    """向量化求每行连续段：返回 (ys, starts, ends)。

    一次 diff 就能拿到全部段的起止，避免逐像素 Python 循环
    （90 万像素逐点循环在纯 Python 里要几十秒）。
    """
    m = np.asarray(mask, dtype=np.int8)
    d = np.diff(m, axis=1, prepend=0, append=0)
    sy, sx = np.nonzero(d == 1)
    ey, ex = np.nonzero(d == -1)
    # 两者按行、按列顺序天然对应（同一行的起点先于终点）
    return sy.astype(np.int32), sx.astype(np.int32), ex.astype(np.int32)


def label_components(mask: Array) -> Tuple[Array, int]:
    """连通域标号（4-邻接）：基于行程 + 并查集。返回 (labels, n_labels)。

    label 0 表示背景（mask=False）。
    """
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    ys, xs, xe = find_runs(m)
    n = len(ys)
    if n == 0:
        return np.zeros((h, w), dtype=np.int32), 0
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # 按行分组
    row_start = np.searchsorted(ys, np.arange(h + 1))
    for y in range(h - 1):
        a0, a1 = row_start[y], row_start[y + 1]
        b0, b1 = row_start[y + 1], row_start[y + 2]
        i, j = a0, b0
        while i < a1 and j < b1:
            # 区间重叠即连通（4-邻接）
            if xs[i] < xe[j] and xs[j] < xe[i]:
                union(i, j)
            if xe[i] < xe[j]:
                i += 1
            else:
                j += 1

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    uniq, inv = np.unique(roots, return_inverse=True)
    labels_run = (inv + 1).astype(np.int32)
    labels = np.zeros((h, w), dtype=np.int32)
    for k in range(n):
        labels[ys[k], xs[k]:xe[k]] = labels_run[k]
    return labels, len(uniq)


def segment_by_edges(img: Array, *, percent: float = 88.0,
                     min_grad: float = 8.0, dilate_iter: int = 2,
                     sigma: float = 2.0,
                     min_pixels: int = 200,
                     max_regions: int = 64) -> List[Dict[str, Any]]:
    """边缘分割 → region 列表（与 `recon2d.extract_regions` 同构）。

    region = {color, pixels, mask, bbox}，按面积降序。
    """
    img = np.asarray(img)
    h, w = img.shape[:2]
    edges = dilate(edge_mask(img, percent=percent, min_grad=min_grad, sigma=sigma),
                   iterations=dilate_iter)
    interior = ~edges
    labels, n = label_components(interior)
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
        mask = sel.reshape(h, w)
        ys, xs = np.nonzero(mask)
        color = tuple(int(round(v)) for v in fimg[sel].mean(axis=0))
        out.append({
            "color": color, "pixels": cnt, "mask": mask,
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        })
    out.sort(key=lambda r: -r["pixels"])
    return out[:max_regions]