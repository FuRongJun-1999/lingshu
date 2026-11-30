# -*- coding: utf-8 -*-
"""pose_select · 用几何判据取代约定与阈值（v0.38 两个坑的正解）

★ 为什么有这个模块
  v0.38 实测到两件会让「算法在跑、结果全错」的事：
    A. `ransac_essential` 返回的 t **符号**相对下游三角化并不恒定
       （25° 无噪声场景：用 t 正深度 0%、用 −t 100%），
       且在核心层强制取负会把 `test_pose_recovery_is_accurate` 弄红；
    B. `σ8/σ9` **不是尺度不变量**（3.9e13 → 噪声 0.5px → 1.4 → 加 30% 外点 → 1.75），
       固定阈值 1.5 同时误拒健康数据、误放脏数据。

  所以本模块只做一件事：**把这两个判断都落在几何上** ——
    · 符号：两个候选各三角化一遍，取「正深度点更多」的那个；
    · 退化：正深度率 / 重投影中位 / 像素视差（三者都不需要未知尺度）。

★ 为什么这些量不依赖约定
  它们的定义里没有「R 是 world→cam 还是 cam→world」、也没有「t 加还是减」。
  只有「点是不是落在两台相机前面」「投回去对不对得上」两件事。

★ 诚实边界
  · 需要 K；没有内参时不可用；
  · 只用成对几何，不做 BA；
  · 视差阈值是像素量级的启发式（默认 2 px），要按数据集声明。
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


class PoseSelectError(ValueError):
    """输入或参数非法。"""


def _cams(K: Array, R: Array, t: Array, image_size: Sequence[float]):
    from .geometry import PinholeCamera
    W, H = float(image_size[0]), float(image_size[1])
    return (PinholeCamera(K=np.asarray(K, float), R=np.eye(3),
                         t=np.zeros(3), image_size=(W, H)),
            PinholeCamera(K=np.asarray(K, float), R=np.asarray(R, float),
                         t=np.asarray(t, float), image_size=(W, H)))


def triangulate_quality(pts1: Array, pts2: Array, K: Array, R: Array, t: Array,
                        image_size: Sequence[float],
                        probe: Optional[int] = None) -> Dict[str, Any]:
    """三角化一批点，返回「正深度比例 / 重投影中位」等**不含约定**的量。"""
    from .bundle import triangulate_dlt
    p1 = np.asarray(pts1, float)
    p2 = np.asarray(pts2, float)
    if len(p1) != len(p2):
        raise PoseSelectError("点数不等：%d vs %d" % (len(p1), len(p2)))
    n = len(p1) if probe is None else min(int(probe), len(p1))
    if n == 0:
        return {"ok": False, "reason": "没有点"}
    c1, c2 = _cams(K, R, t, image_size)
    R = np.asarray(R, float)
    t = np.asarray(t, float)
    pos = 0
    errs = []
    zs = []
    for i in range(n):
        X = triangulate_dlt([c1, c2], [p1[i], p2[i]])
        if X is None:
            continue
        z1 = float(X[2])
        z2 = float((R @ X + t)[2])
        zs.append(z1)
        if z1 > 0 and z2 > 0:
            pos += 1
        q1, q2 = c1.project(X), c2.project(X)
        if q1 is not None and q2 is not None:
            errs.append(max(float(np.hypot(q1[0] - p1[i][0], q1[1] - p1[i][1])),
                            float(np.hypot(q2[0] - p2[i][0], q2[1] - p2[i][1]))))
    e = np.asarray(errs, float)
    return {"ok": True, "n": n, "n_triangulated": len(zs),
            "pos_frac": round(pos / max(n, 1), 4),
            "median_reproj_px": (round(float(np.median(e)), 3) if e.size else None),
            "p90_reproj_px": (round(float(np.percentile(e, 90)), 3) if e.size else None),
            "median_depth": (round(float(np.median(zs)), 4) if zs else None)}


def select_translation_sign(pts1: Array, pts2: Array, K: Array, R: Array,
                            t: Array, image_size: Sequence[float], *,
                            probe: int = 40) -> Dict[str, Any]:
    """在 ±t 两个候选里，按**正深度比例**选一个。

    ★ 为什么不看 R：R 在两侧都对（实测旋转误差 0.000°），错的只是平移方向。
    """
    t = np.asarray(t, float)
    a = triangulate_quality(pts1, pts2, K, R, t, image_size, probe=probe)
    b = triangulate_quality(pts1, pts2, K, R, -t, image_size, probe=probe)
    if not a.get("ok") and not b.get("ok"):
        return {"ok": False, "reason": "两候选都无法三角化"}
    pa = a.get("pos_frac", 0.0)
    pb = b.get("pos_frac", 0.0)
    flipped = pb > pa
    return {"ok": True, "t": (-t if flipped else t), "flipped": bool(flipped),
            "pos_frac": max(pa, pb), "pos_frac_plus": pa, "pos_frac_minus": pb,
            "quality": (b if flipped else a)}


def degeneracy_by_geometry(pts1: Array, pts2: Array, K: Array, R: Array,
                           t: Array, image_size: Sequence[float], *,
                           min_pos_frac: float = 0.6,
                           max_reproj_px: float = 3.0,
                           min_disparity_px: float = 2.0,
                           probe: Optional[int] = None) -> Dict[str, Any]:
    """用几何可行性判退化（代替 σ8/σ9）。三条都要满足：正深度、重投影、视差。"""
    q = triangulate_quality(pts1, pts2, K, R, t, image_size, probe=probe)
    if not q.get("ok"):
        return {"ok": False, "degenerate": True, "reasons": [q.get("reason", "?")]}
    p1 = np.asarray(pts1, float)
    p2 = np.asarray(pts2, float)
    n = len(p1) if probe is None else min(int(probe), len(p1))
    disp = float(np.median(np.linalg.norm(p2[:n] - p1[:n], axis=1)))
    reasons = []
    if q["pos_frac"] < min_pos_frac:
        reasons.append("正深度率 %.2f < %.2f ⇒ 位姿方向不自洽（纯旋转/符号错）"
                       % (q["pos_frac"], min_pos_frac))
    if q["median_reproj_px"] is not None and q["median_reproj_px"] > max_reproj_px:
        reasons.append("重投影中位 %.2f px > %.2f px ⇒ 这组位姿解释不了对应点"
                       % (q["median_reproj_px"], max_reproj_px))
    if disp < min_disparity_px:
        reasons.append("中位视差 %.2f px < %.2f px ⇒ 零基线，无立体视差"
                       % (disp, min_disparity_px))
    return {"ok": True, "degenerate": bool(reasons), "reasons": reasons,
            "median_disparity_px": round(disp, 3), "quality": q}
