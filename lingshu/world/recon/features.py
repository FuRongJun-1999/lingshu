# -*- coding: utf-8 -*-
"""features · 真实图像的角点检测与匹配（纯 numpy，无 OpenCV/scipy）。

为什么需要：本包此前所有"对应点"都来自合成场景的已知角点编号
（pipelines._corner_correspondences）。真实照片没有这种礼物，
必须自己找点、自己匹配，才能谈"从真实图像重建"。

实现（全部白箱、可审计）：
  1. 灰度化（Rec.601 亮度）
  2. Harris 角点响应 R = det(M) - k·trace(M)^2，M 为窗口内的结构张量
  3. 3x3 非极大值抑制 + 相对阈值 + 强度排序取前 N 个
  4. 7x7 归一化 patch 作为描述子（减均值、除标准差 ⇒ 抗亮度变化）
  5. 互最近邻 + Lowe ratio test 匹配

诚实边界：
  · **没有尺度不变性**（不是 SIFT）：两视图尺度差大时会漏匹配；
  · 没有旋转不变性：大角度旋转会失配；
  · 纯灰度：光照差异大时会失效；
  · 平坦区域（棚拍背景墙）会出一堆弱角点，靠 ratio test 过滤。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


class FeatureError(ValueError):
    """输入或参数非法。"""


def to_gray(img: Array) -> Array:
    """RGB(A) → 灰度 float64（0–255）。"""
    a = np.asarray(img)
    if a.ndim == 2:
        return a.astype(np.float64)
    if a.ndim != 3 or a.shape[2] < 3:
        raise FeatureError("to_gray: 需要 (H,W) 或 (H,W,>=3)，得到 %r" % (a.shape,))
    return (0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]).astype(np.float64)


def _window_sum(x: Array, r: int) -> Array:
    """(2r+1)x(2r+1) 窗口求和（积分图；边缘 edge padding）。"""
    # 只复用新分配的积分图，保持先列后行与四角相减的顺序。
    ii = np.pad(x, r, mode="edge").cumsum(axis=0)
    ii.cumsum(axis=1, out=ii)
    ii = np.pad(ii, ((1, 0), (1, 0)))
    k = 2 * r + 1
    h, w = x.shape
    result = ii[k:, k:] - ii[:h, k:]
    result -= ii[k:, :w]
    result += ii[:h, :w]
    return result


def harris_response(gray: Array, *, k: float = 0.04, window_r: int = 2) -> Array:
    """Harris 角点响应（与原图同尺寸）。"""
    g = np.asarray(gray, dtype=np.float64)
    ix = np.zeros_like(g)
    iy = np.zeros_like(g)
    ix[:, 1:-1] = (g[:, 2:] - g[:, :-2]) / 2.0
    iy[1:-1, :] = (g[2:, :] - g[:-2, :]) / 2.0
    sxx = _window_sum(ix * ix, window_r)
    syy = _window_sum(iy * iy, window_r)
    # 两个平方项已算完。交叉项占用本地梯度缓冲，进入积分前释放另一个。
    np.multiply(ix, iy, out=ix)
    del iy
    sxy = _window_sum(ix, window_r)
    del ix
    det = sxx * syy - sxy * sxy
    tr = sxx + syy
    return det - k * tr * tr


def _nms(resp: Array, radius: int = 1, *, tie_break: bool = True) -> Array:
    """r-radius 非极大值抑制：只有局部最大者保留。

    ★ `tie_break` 不可省：严格 `>` 会**杀掉所有等值平台**。
      人工图（棋盘格）与平坦区常出现成片完全相等的响应，
      此时"不比邻居大"⇒ 一个极大值都不剩（实测棋盘格检出 0 个角点）。
      做法：给响应加一个按像素线性序号递减的极小量 ε（相对量级 1e-9），
      让等值平台上"序号最小者"胜出，结果确定、可复现。
    """
    r = max(1, int(radius))
    if tie_break:
        finite = resp[np.isfinite(resp)]
        scale = float(np.abs(finite).max()) if finite.size else 1.0
        eps = max(scale, 1.0) * 1e-9
        idx = np.arange(resp.size, dtype=np.float64).reshape(resp.shape)
        resp = resp - idx * eps
        del idx, finite
    # 越界邻居等价于 -inf。先排除无效中心，再只比较两幅移位切片的交集。
    out = resp > -np.inf
    h, w = resp.shape
    ry, rx = min(r, h - 1), min(r, w - 1)
    for dy in range(-ry, ry + 1):
        for dx in range(-rx, rx + 1):
            if dy == 0 and dx == 0:
                continue
            ys0, ys1 = max(0, dy), min(h, h + dy)
            xs0, xs1 = max(0, dx), min(w, w + dx)
            center = np.s_[ys0:ys1, xs0:xs1]
            out[center] &= resp[center] > resp[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def refine_subpixel(resp: Array, pts: Array, *, max_offset: float = 0.75,
                    min_curvature: float = 1e-12) -> Tuple[Array, Array]:
    """角点亚像素精化：在响应图上做**二次曲面拟合**，取曲面顶点。

    为什么需要：`detect_corners` 只返回**整数**像素位置。整数化引入的定位误差
    均匀分布在 ±0.5 px 内（RMS ≈ 0.29 px），这个误差会直接进极几何求解。
    实测（`exp_subpixel_pose.py`）：整数角点让两视图旋转误差停在 ~1° 量级，
    亚像素精化后可降到 ~0.1°。

    做法（3×3 邻域上的二次拟合，无需图像梯度）：
        设 R(x,y) ≈ a·x² + b·y² + c·xy + d·x + e·y + f
        用中心差分得系数，解 [2a c; c 2b]·[dx; dy] = [−d; −e]
        ⇒ 顶点偏移 (dx, dy)，即亚像素修正量。

    拒绝条件（**不猜**）：
      · 顶点偏移超过 `max_offset`（说明不是局部极大，拟合不可信）⇒ 保留整数位置；
        ★ `max_offset` 默认 0.75 而非 0.5：角点**恰好落在半像素**时（棋盘格常见），
          整数检测可能落在任一侧，修正量正好是 ±0.5。取 0.5 会把这类点全部拒掉
          —— 实测曾因此让"亚像素改善"恒为 1.0 倍（其实是全被拒）。
      · 二次型不定/退化（行列式 ≈ 0 或曲率为正）⇒ 保留整数位置。
    返回 `(refined_pts, refined_mask)`，mask 标记哪些点真的被精化了。
    """
    resp = np.asarray(resp, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    out = pts.copy()
    ok = np.zeros(len(pts), dtype=bool)
    h, w = resp.shape
    for i, (u, v) in enumerate(pts):
        x, y = int(round(u)), int(round(v))
        if x < 1 or y < 1 or x >= w - 1 or y >= h - 1:
            continue
        r00 = resp[y, x]
        if not np.isfinite(r00):
            continue
        rxm, rxp = resp[y, x - 1], resp[y, x + 1]
        rym, ryp = resp[y - 1, x], resp[y + 1, x]
        rmm = resp[y - 1, x - 1]
        rmp = resp[y - 1, x + 1]
        rpm = resp[y + 1, x - 1]
        rpp = resp[y + 1, x + 1]
        if not all(np.isfinite([rxm, rxp, rym, ryp, rmm, rmp, rpm, rpp])):
            continue
        # 系数（中心差分）
        d = (rxp - rxm) / 2.0
        e = (ryp - rym) / 2.0
        a = (rxp + rxm - 2.0 * r00) / 2.0
        b = (ryp + rym - 2.0 * r00) / 2.0
        c = (rpp - rmp - rpm + rmm) / 4.0
        # 解 2×2：[2a c; c 2b][dx;dy] = [-d;-e]
        det = 4.0 * a * b - c * c
        if abs(det) < min_curvature:
            continue
        # 必须是**极大值**（a<0 且 b<0 且 det>0），否则不是峰
        if not (a < 0.0 and b < 0.0 and det > 0.0):
            continue
        dx = (-2.0 * b * d + c * e) / det
        dy = (c * d - 2.0 * a * e) / det
        if abs(dx) > max_offset or abs(dy) > max_offset:
            continue
        out[i, 0] = x + dx
        out[i, 1] = y + dy
        ok[i] = True
    return out, ok


def detect_corners(img: Array, *, max_n: int = 2000, rel_thresh: float = 0.005,
                   border: int = 8, nms_radius: int = 1,
                   subpixel: bool = False) -> Array:
    """返回 Nx2 的 (u, v) 角点，按响应强度降序。

    `subpixel=False`（**默认**）：整数像素位置。默认不开的理由见下。
    `subpixel=True`：在响应图上做二次曲面拟合（`refine_subpixel`），精化到亚像素。

    ★ 为什么默认**不开**（实测结论，`exp_subpixel_pose.py`）：
      · **有效**：对称角点（棋盘格）上的 ±0.5 px 量化偏置被消除
        —— 实测偏差从 (−0.49, −0.58) px 降到 (+0.02, −0.07) px；
      · **但真实图像上没有收益**：6 对真实图 × 留出集极几何命中率，
        整数中位 +0.6314、亚像素 +0.6201（**略差**，且跨度更宽）。
      · **原因**：`refine_subpixel` 精化的是 **Harris 响应峰**，不是"真实角点"。
        当检测器本身有偏置时（实测：单个象限角点的响应峰偏进亮区约 2 px），
        精化只会把**错误的点**定得更精确。
      · 真实图像的误差主要来自**匹配错误/纹理重复**，不是定位精度。

      ⇒ 需要棋盘格级别的定位精度时显式传 `subpixel=True`；
        想要"提升真实图像位姿精度"的话，这条不是答案（见 v0.34 记录）。
    """
    g = to_gray(img) if np.asarray(img).ndim == 3 else np.asarray(img, dtype=np.float64)
    resp = harris_response(g)
    h, w = resp.shape
    if border > 0:
        resp = resp.copy()
        resp[:border, :] = -np.inf
        resp[-border:, :] = -np.inf
        resp[:, :border] = -np.inf
        resp[:, -border:] = -np.inf
    if not np.isfinite(resp).any():
        raise FeatureError("detect_corners: 图像太小或全为常数")
    thr = float(resp[np.isfinite(resp)].max()) * float(rel_thresh)
    mask = _nms(resp, nms_radius) & (resp > thr)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    vals = resp[ys, xs]
    order = np.argsort(-vals)[:max_n]
    pts = np.column_stack([xs[order], ys[order]]).astype(np.float64)
    if subpixel and len(pts):
        pts, _ok = refine_subpixel(resp, pts)
    return pts


def patch_descriptors(img: Array, pts: Array, *, half: int = 3) -> Array:
    """Nx((2h+1)^2) 描述子：patch 减均值、除标准差（抗亮度/对比度变化）。"""
    g = to_gray(img) if np.asarray(img).ndim == 3 else np.asarray(img, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    h, w = g.shape
    r = int(half)
    size = 2 * r + 1
    desc = np.zeros((len(pts), size * size), dtype=np.float64)
    for i, (u, v) in enumerate(pts):
        x0, y0 = int(round(u)) - r, int(round(v)) - r
        x1, y1 = x0 + size, y0 + size
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(w, x1), min(h, y1)
        if x1c <= x0c or y1c <= y0c:
            continue
        patch = np.full((size, size), 0.0)
        patch[y0c - y0:y1c - y0, x0c - x0:x1c - x0] = g[y0c:y1c, x0c:x1c]
        pv = patch.ravel()
        sd = float(pv.std())
        z = (pv - pv.mean()) / (sd if sd > 1e-9 else 1.0)
        # ★ 再做 L2 归一化：这样 a·b 直接等于余弦相似度 ∈[-1,1]，
        #   距离 sqrt(2-2·cos) ∈[0,2] 才有物理意义。
        #   （少了这一步，点积可达维度数 49，"距离 = 1-sim" 会变成负数——
        #    实测中位距离出现过 -41.4。）
        nrm = float(np.linalg.norm(z))
        desc[i] = z / (nrm if nrm > 1e-9 else 1.0)
    return desc


def _gaussian_weights(offsets: Array, sigma: float) -> Array:
    """Return normalized spatial weights for the requested pixel offsets."""
    weights = np.exp(-(offsets * offsets) / (2.0 * sigma * sigma))
    return weights / weights.sum()


def smooth_gray(img: Array, sigma: float = 0.0) -> Array:
    """可分离高斯平滑（纯 numpy）。sigma<=0 时原样返回副本。

    为什么匹配前要平滑：两视图之间**亚像素错位**会让 7x7 patch 的相关性骤降
    （patch 里每个像素都在变），而平滑后描述子对 ±1 px 位移更宽容。
    """
    g = to_gray(img) if np.asarray(img).ndim == 3 else np.asarray(img, dtype=np.float64)
    s = float(sigma)
    if s <= 0.0 or min(g.shape) < 3:
        return g.copy()
    r = max(1, int(round(3.0 * s)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = _gaussian_weights(x, s)
    out = g
    for axis in (0, 1):
        n = out.shape[axis]
        pads = [(0, 0), (0, 0)]
        pads[axis] = (r, r)
        a = np.pad(out, pads, mode="edge")
        acc = np.zeros_like(out)
        for i, wgt in enumerate(k):
            if wgt == 0.0:
                continue
            sl = [slice(None), slice(None)]
            sl[axis] = slice(i, i + n)
            acc += wgt * a[tuple(sl)]
        out = acc
    return out


def _gradients(gray: Array) -> Tuple[Array, Array]:
    """中心差分梯度（与原图同尺寸；边界置 0）。"""
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) / 2.0
    gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) / 2.0
    return gx, gy


def gradient_hist_descriptors(img: Array, pts: Array, *, cells: int = 4,
                              bins: int = 8, radius: int = 8,
                              blur_sigma: float = 1.0,
                              clip: float = 0.2) -> Array:
    """Nx(cells*cells*bins) 梯度方向直方图描述子（SIFT 式，纯 numpy）。

    为什么换掉 7x7 原始 patch（v0.34 §7 第 1 条）：
      · 原始 patch 直接比像素值 ⇒ 对**光照方向/曝光/视角引起的明暗变化**极敏感；
      · 梯度方向直方图只保留"边缘朝向的分布"，同样结构在不同曝光下仍相似；
      · 4x4 单元格 × 8 方向 = 128 维，区分度高于 49 维 patch。

    实现要点（每处都有理由）：
      · **空间双线性插值**：像素按连续 cell 坐标摊到相邻 4 个 cell，
        朝向按线性摊到相邻 2 个 bin。**不能**硬指派——硬指派会让关键点
        在两视图间错 1 px 时整个直方图跳变（实测退化）。
      · **高斯窗口** σ = radius/2：压低窗口角落（最容易因视角变化而变）。
      · **L2 → 截断 clip → 再 L2**：抑制镜面高光等单个大梯度支配。
        注意 clip 是**软上限**：截断后重归一化会让单维略超 clip（实测 0.29），
        这是 SIFT 的标准行为，不是 bug。
      · 窗口越界用**边缘复制**补齐（不是补 0：补 0 会造出虚假强边缘）。

    诚实边界：
      · **无旋转不变性**（空间格子不随主方向旋转）——实测主方向估计不稳，
        强行归一化反而降低匹配率（见 v0.35 记录）；
      · **无尺度不变性**——检测器仍是单尺度 Harris，金字塔留给下一轮。
    """
    g = to_gray(img) if np.asarray(img).ndim == 3 else np.asarray(img, dtype=np.float64)
    if blur_sigma and blur_sigma > 0.0:
        g = smooth_gray(g, blur_sigma)
    gx, gy = _gradients(g)
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)
    pts = np.asarray(pts, dtype=np.float64)
    h, w = g.shape
    C, B, R = int(cells), int(bins), int(radius)
    size = 2 * R
    cell = max(1, size / float(C))
    dim = C * C * B

    def _axis_w(n_pix: int):
        idx = np.arange(n_pix, dtype=np.float64)
        cont = (idx + 0.5) / cell - 0.5
        c0 = np.floor(cont).astype(int)
        frac = cont - c0
        return np.clip(c0, 0, C - 1), np.clip(c0 + 1, 0, C - 1), 1.0 - frac, frac

    cy0, cy1, wy0, wy1 = _axis_w(size)
    cx0, cx1, wx0, wx1 = _axis_w(size)
    yy = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    sig = max(0.5 * R, 1e-6)
    gk = _gaussian_weights(yy, sig)
    gw = np.outer(gk, gk)
    b_cont = (ang + np.pi) / (2.0 * np.pi) * B
    b0 = np.floor(b_cont).astype(int)
    bf = b_cont - b0
    b0m = np.mod(b0, B)
    b1m = np.mod(b0 + 1, B)
    desc = np.zeros((len(pts), dim), dtype=np.float64)
    for i, (u, v) in enumerate(pts):
        x0 = int(round(u)) - R
        y0 = int(round(v)) - R
        xi = np.clip(np.arange(x0, x0 + size), 0, w - 1)
        yi = np.clip(np.arange(y0, y0 + size), 0, h - 1)
        sel = np.ix_(yi, xi)
        bb0, bb1 = b0m[sel], b1m[sel]
        mm = mag[sel] * gw
        frac = bf[sel]
        vv0, vv1 = mm * (1.0 - frac), mm * frac
        acc = np.zeros(dim, dtype=np.float64)
        for rc, wrc in (((cy0, cx0), np.outer(wy0, wx0)),
                        ((cy0, cx1), np.outer(wy0, wx1)),
                        ((cy1, cx0), np.outer(wy1, wx0)),
                        ((cy1, cx1), np.outer(wy1, wx1))):
            base = (rc[0][:, None] * C + rc[1][None, :]) * B
            acc += np.bincount((base + bb0).ravel(),
                               weights=(wrc * vv0).ravel(), minlength=dim)
            acc += np.bincount((base + bb1).ravel(),
                               weights=(wrc * vv1).ravel(), minlength=dim)
        desc[i] = acc
    nrm = np.linalg.norm(desc, axis=1)
    nz = nrm > 1e-12
    if nz.any():
        desc[nz] /= nrm[nz, None]
    if clip and float(clip) > 0.0:
        np.clip(desc, 0.0, float(clip), out=desc)
        nrm = np.linalg.norm(desc, axis=1)
        nz = nrm > 1e-12
        if nz.any():
            desc[nz] /= nrm[nz, None]
    return desc


def describe(img: Array, pts: Array, *, kind: str = "patch", half: int = 3,
             blur_sigma: float = 0.0, cells: int = 4, bins: int = 8,
             radius: int = 8, clip: float = 0.2) -> Array:
    """描述子调度：kind="patch"（原始 patch）/ "hog"（梯度方向直方图）。"""
    k = str(kind).lower()
    if k in ("patch", "raw", "p"):
        g = smooth_gray(img, blur_sigma) if (blur_sigma and blur_sigma > 0) else img
        return patch_descriptors(g, pts, half=half)
    if k in ("hog", "grad", "gradient", "h"):
        return gradient_hist_descriptors(img, pts, cells=cells, bins=bins,
                                         radius=radius, blur_sigma=blur_sigma,
                                         clip=clip)
    raise FeatureError("describe: 未知描述子 kind=%r（可选 patch / hog）" % (kind,))


def match_descriptors(d1: Array, d2: Array, *, ratio: float = 0.85,
                      max_matches: int = 500) -> Dict[str, Any]:
    """互最近邻 + ratio test 匹配。"""
    a = np.asarray(d1, dtype=np.float64)
    b = np.asarray(d2, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise FeatureError("match_descriptors: 描述子必须是 2 维矩阵")
    if a.shape[1] != b.shape[1]:
        raise FeatureError("match_descriptors: 描述子维度不一致 %d vs %d"
                           % (a.shape[1], b.shape[1]))
    if len(a) == 0 or len(b) == 0:
        return {"idx1": np.zeros(0, dtype=np.int64),
                "idx2": np.zeros(0, dtype=np.int64),
                "dist": np.zeros(0), "n1": len(a), "n2": len(b)}
    # ★ 零范数描述子（窗口落在平坦/越界区域）彼此**完全相等**，
    #   若不排除，它们会以相似度 1.0 互相"完美匹配"——这是实测出来的假匹配源。
    #   这里把它们标为无效：不允许成为任何一方的最近邻。
    valid_a = np.linalg.norm(a, axis=1) > 1e-9
    valid_b = np.linalg.norm(b, axis=1) > 1e-9
    # 归一化后欧氏距离的平方 = 2 - 2·cos ⇒ 用矩阵乘加速
    sim = a @ b.T
    if not valid_a.all():
        sim[~valid_a, :] = -np.inf
    if not valid_b.all():
        sim[:, ~valid_b] = -np.inf
    order = np.argsort(-sim, axis=1)
    best = order[:, 0]
    second = order[:, 1] if sim.shape[1] > 1 else order[:, 0]
    sim_best = sim[np.arange(len(a)), best]
    sim_second = sim[np.arange(len(a)), second]
    # 余弦相似度 → 欧氏距离：d = sqrt(2 - 2·cos)
    d_best = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * sim_best))
    d_second = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * sim_second))
    pass_ratio = d_best < ratio * np.maximum(d_second, 1e-9)
    # 互相最近
    best_rev = np.argmax(sim, axis=0)
    mutual = best_rev[best] == np.arange(len(a))
    keep = np.nonzero(pass_ratio & mutual & valid_a)[0]
    # 距离无穷大 = 该行没有可行的候选（零描述子/全部无效），必须剔除
    keep = keep[np.isfinite(d_best[keep])]
    # 按距离排序取前 max_matches
    keep = keep[np.argsort(d_best[keep])][:max_matches]
    return {"idx1": keep, "idx2": best[keep],
            "dist": d_best[keep], "n1": len(a), "n2": len(b)}


def match_three_views(img1: Array, img2: Array, img3: Array, *,
                      max_features: int = 2000, ratio: float = 0.85,
                      half: int = 3, descriptor: str = "patch",
                      blur_sigma: float = 0.0, cells: int = 4, bins: int = 8,
                      radius: int = 8, nms_radius: int = 1,
                      rel_thresh: float = 0.005) -> Dict[str, Any]:
    """三视图联合匹配：**视图 1 的特征只检一次**，分别匹配到视图 2 / 3。

    ★ 为什么不能"先各自两两匹配再取交集"（v0.23 的教训）：
      两对匹配是**独立**做的，ratio test 在每对里筛掉不同的点，
      于是两对的视图 1 点集**不一样**，按坐标近邻取交集只剩 63 个三视图三元组
      （而 1-2 有 122 组、1-3 有 161 组匹配）。

      本函数让视图 1 的点集**天然相同**：同一批角点、同一批描述子，
      分别与视图 2、视图 3 做匹配，再按**视图 1 的下标**取交集。
      三元组数量上限因此由「视图 1 的角点数」决定，而不是由两对的交集决定。

    返回 {pts1, pts2, pts3, idx1, idx12, idx13, n_triplets, n1, n2, n3, diag}。
    """
    p1 = detect_corners(img1, max_n=max_features, nms_radius=nms_radius,
                        rel_thresh=rel_thresh)
    p2 = detect_corners(img2, max_n=max_features, nms_radius=nms_radius,
                        rel_thresh=rel_thresh)
    p3 = detect_corners(img3, max_n=max_features, nms_radius=nms_radius,
                        rel_thresh=rel_thresh)
    diag = {"n1": len(p1), "n2": len(p2), "n3": len(p3)}
    if min(len(p1), len(p2), len(p3)) < 8:
        return {"pts1": np.zeros((0, 2)), "pts2": np.zeros((0, 2)),
                "pts3": np.zeros((0, 2)), "idx12": np.zeros(0, int),
                "idx13": np.zeros(0, int), "n_triplets": 0, **diag,
                "reason": "角点太少"}
    d1 = describe(img1, p1, kind=descriptor, half=half, blur_sigma=blur_sigma,
                  cells=cells, bins=bins, radius=radius)
    d2 = describe(img2, p2, kind=descriptor, half=half, blur_sigma=blur_sigma,
                  cells=cells, bins=bins, radius=radius)
    d3 = describe(img3, p3, kind=descriptor, half=half, blur_sigma=blur_sigma,
                  cells=cells, bins=bins, radius=radius)
    m12 = match_descriptors(d1, d2, ratio=ratio)
    m13 = match_descriptors(d1, d3, ratio=ratio)
    # m12["idx1"] 与 m13["idx1"] 都是**视图 1 的下标** ⇒ 直接取交集
    # ★ 用 "视图1下标 → 视图2/3下标" 的字典；不要用 searchsorted ——
    #   idx1 是按匹配距离排序的，**不是升序**（实测 idx 109 越界）。
    map12 = {int(a): int(b) for a, b in zip(m12["idx1"], m12["idx2"])}
    map13 = {int(a): int(b) for a, b in zip(m13["idx1"], m13["idx2"])}
    common = sorted(set(map12) & set(map13))
    if not common:
        return {"pts1": np.zeros((0, 2)), "pts2": np.zeros((0, 2)),
                "pts3": np.zeros((0, 2)), "idx12": np.zeros(0, int),
                "idx13": np.zeros(0, int), "n_triplets": 0, **diag,
                "reason": "两对匹配在视图 1 上没有公共点",
                "n_m12": int(m12["idx1"].size), "n_m13": int(m13["idx1"].size)}
    c = np.asarray(common, dtype=int)
    return {"pts1": p1[c], "pts2": p2[[map12[i] for i in c]],
            "pts3": p3[[map13[i] for i in c]],
            "idx12": np.asarray([map12[i] for i in c], dtype=int),
            "idx13": np.asarray([map13[i] for i in c], dtype=int),
            "n_triplets": int(len(c)), **diag,
            "n_m12": int(m12["idx1"].size), "n_m13": int(m13["idx1"].size)}


def match_images(img1: Array, img2: Array, *, max_features: int = 2000,
                 ratio: float = 0.85, half: int = 3, descriptor: str = "patch",
                 blur_sigma: float = 0.0, cells: int = 4, bins: int = 8,
                 radius: int = 8, nms_radius: int = 1,
                 rel_thresh: float = 0.005) -> Dict[str, Any]:
    """两张真实图像的端到端匹配。返回 pts1 / pts2 / 诊断信息。

    `descriptor="patch"` 是 v0.34 基线（7x7 原始 patch，缺省行为不变）；
    `descriptor="hog"` 是 v0.35 的梯度方向直方图（128 维）。
    其余参数只影响检测/描述，**不引入任何几何信息** —— 这是留出集指标
    保持可比的前提（匹配阶段不能看 F）。
    """
    p1 = detect_corners(img1, max_n=max_features, nms_radius=nms_radius,
                        rel_thresh=rel_thresh)
    p2 = detect_corners(img2, max_n=max_features, nms_radius=nms_radius,
                        rel_thresh=rel_thresh)
    if len(p1) < 8 or len(p2) < 8:
        return {"pts1": np.zeros((0, 2)), "pts2": np.zeros((0, 2)),
                "n1": len(p1), "n2": len(p2), "n_matches": 0,
                "reason": "角点太少"}
    d1 = describe(img1, p1, kind=descriptor, half=half, blur_sigma=blur_sigma,
                  cells=cells, bins=bins, radius=radius)
    d2 = describe(img2, p2, kind=descriptor, half=half, blur_sigma=blur_sigma,
                  cells=cells, bins=bins, radius=radius)
    m = match_descriptors(d1, d2, ratio=ratio)
    return {"pts1": p1[m["idx1"]], "pts2": p2[m["idx2"]],
            "n1": len(p1), "n2": len(p2), "n_matches": len(m["idx1"]),
            "median_dist": float(np.median(m["dist"])) if len(m["dist"]) else None}
