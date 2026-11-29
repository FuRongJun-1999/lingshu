# -*- coding: utf-8 -*-
"""calibrate · 平面标定 → 内参（W1-2）。

为什么要这一块：本仓最大的观测入口缺口是「相机从哪来」。本模块实现**从图像反解内参**
（Zhang 平面标定法），使 "已知相机参数" 这句话第一次有了真实来源，而不是调用方手工填。

算法（白箱，纯 numpy）：
  1. 每个平面视图：棋盘世界坐标（Z=0）↔ 像素 → 归一化 DLT 求单应 H
  2. 由 H 的列构造 Zhang 约束 h1ᵀBh1 = h2ᵀBh2、h1ᵀBh2 = 0（B = K⁻ᵀK⁻¹）
  3. ≥3 个不同朝向视图 → 线性最小二乘解 B → Cholesky 分解得 K
  4. 用全部角点算重投影残差（`residual_px`），作为标定质量的**唯一判据**

诚实边界：
  · 只解 **fx/fy/skew(≈0)/cx/cy**；畸变（k1,k2）不解（需要非线性优化，留 W1-2b）
  · 需要 ≥3 个**不同朝向**的平面视图；全平行（同一朝向）会零空间退化，显式报错
  · 输入是**角点像素 + 世界坐标**（真实系统里由棋盘检测给出）；本模块不做角点检测
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import contracts as C

Array = np.ndarray


class CalibrationError(ValueError):
    """标定失败（视图不足 / 朝向退化 / 解出的内参不合法）。"""


# --------------------------------------------------------------------------
# 单应（归一化 DLT）
# --------------------------------------------------------------------------


def homography_dlt(src: Array, dst: Array) -> Array:
    """点对应 → 单应 H（dst ≈ H·src，齐次）。

    做 Hartley 归一化再反归一化（`H = Tdst⁻¹·Ĥ·Tsrc`）；不归一化在坐标数值大时
    条件数会爆（像素坐标 ~10²–10³）。
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape[0] < 4:
        raise CalibrationError("homography_dlt: 至少需要 4 组点（得到 %d）" % src.shape[0])
    s_n, Ts = _hartley(src)
    d_n, Td = _hartley(dst)
    A = []
    for (x, y), (u, v) in zip(s_n, d_n):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    A = np.asarray(A)
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    n = np.linalg.norm(H)
    return H / n if n > 0 else H


def _hartley(pts: Array) -> Tuple[Array, Array]:
    """Hartley 归一化：重心到原点、平均距离 √2。"""
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    if d < 1e-12:
        raise CalibrationError("_hartley: 点集退化（平均距离为 0）")
    s = math.sqrt(2.0) / d
    T = np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
    h = np.hstack([pts, np.ones((pts.shape[0], 1))]) @ T.T
    return h[:, :2], T


# --------------------------------------------------------------------------
# Zhang 内参解算
# --------------------------------------------------------------------------


def _v_ij(H: Array, i: int, j: int) -> Array:
    """Zhang 约束向量 v_ij（6 维，对应 B 的上三角）。"""
    h = H
    return np.array([
        h[0, i] * h[0, j],
        h[0, i] * h[1, j] + h[1, i] * h[0, j],
        h[1, i] * h[1, j],
        h[2, i] * h[0, j] + h[0, i] * h[2, j],
        h[2, i] * h[1, j] + h[1, i] * h[2, j],
        h[2, i] * h[2, j],
    ], dtype=np.float64)


def intrinsics_from_homographies(Hs: Sequence[Array]) -> Dict[str, float]:
    """≥3 个单应 → 内参 {fx, fy, cx, cy}（假设 skew=0）。

    约束：h1ᵀBh1 − h2ᵀBh2 = 0、h1ᵀBh2 = 0（每个视图 2 条）。
    """
    Hs = [np.asarray(H, dtype=np.float64) for H in Hs]
    if len(Hs) < 3:
        raise CalibrationError(
            "intrinsics_from_homographies: 至少需要 3 个视图（得到 %d）——"
            "2 个视图欠约束，无法唯一确定内参" % len(Hs))
    A = []
    for H in Hs:
        v12 = _v_ij(H, 0, 1)
        v11 = _v_ij(H, 0, 0)
        v22 = _v_ij(H, 1, 1)
        A.append(v12)
        A.append(v11 - v22)
    A = np.asarray(A)

    # 朝向退化检测：A 的零空间不唯一 ⇒ 视图朝向太接近
    sv = np.linalg.svd(A, compute_uv=False)
    if sv[-1] <= 0 or (sv[-2] / max(sv[0], 1e-30)) < 1e-8:
        raise CalibrationError(
            "intrinsics_from_homographies: 视图朝向退化（σ 比 %.2e）——"
            "需要不同朝向的平面视图（如棋盘倾斜摆放）" % (sv[-2] / max(sv[0], 1e-30)))

    _, _, Vt = np.linalg.svd(A)
    b = Vt[-1]
    B11, B12, B22, B13, B23, B33 = b

    # B 可整体取负（同一约束集），统一到 B11 > 0 的符号
    if B11 < 0:
        B11, B12, B22, B13, B23, B33 = -B11, -B12, -B22, -B13, -B23, -B33

    # ---- Zhang (2000) 闭式解（skew γ=0）----
    # B = K⁻ᵀK⁻¹，K = [[α,0,u0],[0,β,v0],[0,0,1]]
    #   B11=1/α², B12=0, B22=1/β², B13=−u0/α², B23=−v0/β²,
    #   B33=u0²/α²+v0²/β²+1
    #   v0 = (B12·B13 − B11·B23)/(B11·B22 − B12²)
    #   λ  = B33 − [B13² + v0·(B12·B13 − B11·B23)]/B11
    #   α  = √(λ/B11)          ← 曾误写成 √(λ·B11)，导致 fx 解成 0.001
    #   β  = √(λ·B11/(B11·B22 − B12²))
    #   u0 = −B13·α²/λ         （γ=0）
    denom = B11 * B22 - B12 ** 2
    if abs(denom) < 1e-30:
        raise CalibrationError(
            "intrinsics_from_homographies: B 退化（B11·B22−B12²≈0）——"
            "视图朝向过于接近或点集共线")
    v0 = (B12 * B13 - B11 * B23) / denom
    lam = B33 - (B13 ** 2 + v0 * (B12 * B13 - B11 * B23)) / B11
    if lam <= 0 or lam / B11 <= 0:
        raise CalibrationError(
            "intrinsics_from_homographies: λ=%r 非正（数据不自洽或符号约定不符）" % (lam,))
    alpha = math.sqrt(lam / B11)
    beta = math.sqrt(lam * B11 / denom)
    u0 = -B13 * (alpha ** 2) / lam
    return {"fx": float(alpha), "fy": float(beta),
            "cx": float(u0), "cy": float(v0),
            "skew": float(-B12 * alpha ** 2 * beta / lam)}


# --------------------------------------------------------------------------
# 棋盘视图 → 主入口
# --------------------------------------------------------------------------


def chessboard_object_points(cols: int, rows: int, square: float = 1.0,
                             z: float = 0.0) -> Array:
    """棋盘内角点世界坐标（cols×rows 个，Z=0 平面）。"""
    pts = []
    for r in range(rows):
        for c in range(cols):
            pts.append([c * square, r * square, z])
    return np.asarray(pts, dtype=np.float64)


def calibrate_from_chessboards(views: Sequence[Dict[str, Any]],
                               image_size: Tuple[float, float],
                               *, cols: int = 6, rows: int = 5,
                               square: float = 1.0) -> Dict[str, Any]:
    """多视角棋盘 → P2 camera/1（内参 + 重投影残差）。

    `views[i]` = {"pixels": [[u,v], ...], "R": 3x3, "t": [3]}（棋盘位姿，Z=0 平面），
    `pixels` 与 `chessboard_object_points` 的顺序一致。
    """
    if len(views) < 3:
        raise CalibrationError("calibrate_from_chessboards: 至少 3 个视图（得到 %d）"
                               % len(views))
    obj = chessboard_object_points(cols, rows, square)
    if len(obj) < 4:
        raise CalibrationError("calibrate_from_chessboards: 棋盘至少 4 个内角点"
                               "（cols×rows=%d）" % len(obj))

    Hs = []
    for i, v in enumerate(views):
        px = np.asarray(v["pixels"], dtype=np.float64)
        if px.shape != (len(obj), 2):
            raise CalibrationError("views[%d].pixels: 形状应为 (%d,2)，得到 %s"
                                   % (i, len(obj), px.shape))
        H = homography_dlt(obj[:, :2], px)
        Hs.append(H)

    k = intrinsics_from_homographies(Hs)
    K = np.array([[k["fx"], 0.0, k["cx"]],
                  [0.0, k["fy"], k["cy"]],
                  [0.0, 0.0, 1.0]])
    if not (k["fx"] > 0 and k["fy"] > 0):
        raise CalibrationError("标定失败：fx/fy 必须为正，得到 %r" % (k,))
    if not (0 <= k["cx"] <= image_size[0] and 0 <= k["cy"] <= image_size[1]):
        raise CalibrationError("标定失败：主点落在图像外（%r，图像 %s）"
                               % (k, image_size))

    # ---- 重投影残差（唯一质量判据）----
    res = []
    for i, v in enumerate(views):
        R = np.asarray(v["R"], dtype=np.float64)
        tvec = np.asarray(v["t"], dtype=np.float64).reshape(3, 1)
        for P, (u, w) in zip(obj, np.asarray(v["pixels"], dtype=np.float64)):
            Xc = R @ P.reshape(3, 1) + tvec
            if Xc[2, 0] <= 1e-9:
                continue
            uv = K @ Xc
            pred = (uv[0, 0] / uv[2, 0], uv[1, 0] / uv[2, 0])
            res.append(math.hypot(pred[0] - u, pred[1] - w))
    if not res:
        raise CalibrationError("标定失败：没有任何角点落在相机前方（位姿不自洽）")
    rms = float(np.sqrt(np.mean(np.square(res))))

    cam = {
        "schema": C.SCHEMA_CAM,
        "intrinsics": {"fx": k["fx"], "fy": k["fy"], "cx": k["cx"],
                       "cy": k["cy"],
                       "image_size": [float(image_size[0]), float(image_size[1])]},
        "extrinsics": {"eye": [0.0, 0.0, 0.0], "yaw_deg": 0.0,
                       "pitch_deg": 0.0, "roll_deg": 0.0},
        "pose_source": "calibrated",
        "residual_px": round(rms, 6),
    }
    return {"camera": C.validate_camera(cam), "residual_px": round(rms, 6),
            "n_views": len(views), "n_points": len(res)}


def calibrate_from_scene(scene_doc: Dict[str, Any]) -> Dict[str. Any]:
    raise NotImplementedError
