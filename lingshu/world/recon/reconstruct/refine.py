# -*- coding: utf-8 -*-
"""refine · 本质矩阵的非线性精化（Levenberg–Marquardt）。

★ 为什么需要：
  RANSAC 只是在**最大化内点计数**——鲁棒粗估，但不是精度最优。
  v0.20 实测：真实三视图旋转闭合误差 3.46°，反推需要好约 20 倍才能把重投影
  做到 2 px 以内。提升精度的标准手段是对内点做**最小二乘精化**：
  最小化全部内点的 Sampson 距离平方和。

★ 参数化（踩过坑，别改回去）：
  第一版用 t = normalize([a, b, 1])，**在真实场景下立刻奇异**——
  两视图的基线常常几乎垂直于光轴（侧向平移），此时 t_z ≈ 0，参数化退化。
  实测：合成 basic 场景 σ=0 时就报"t 接近垂直于光轴"，一次都没精化成功。

  现在用**局部切空间**参数化，无奇异：
      · 旋转：ω ∈ R³，R ← Rodrigues(ω) · R
      · 平移：在当前 t 的正交补里取一组标准正交基 (u, v)，
              t ← normalize(t + d₁·u + d₂·v)
  共 5 维，任何 t 方向都可用。

★ 不做鲁棒核：传进来的必须是**已筛过的内点**，否则外点会把解拉偏。
  若精化后代价反而升高，显式返回 accepted=False（不静默采纳）。

★★ 重要负结果（v0.21 实测，务必先读）：
  本模块把**单对**的 Sampson 代价降到很低，但**不能让三视图更一致**。
  实测真实三视图：逐对独立精化后，旋转闭合误差 3.43° → 4.05° / 3.03° / 7.56° /
  16.11° / 12.12°（5 个焦距档，只有 1 档变好）；合成良解甚至从 0.026° 恶化到 6.25°。
  原因：**闭合一致性是联合性质**。逐对独立最小二乘把每对各自拉到自己的最优，
  反而破坏了它们之间的相互约束。
  ⇒ 正确做法是**全局/联合优化**（三视图捆绑平差，同时优化 6 个位姿块 + 内参），
    而不是逐对精化。本模块目前只在**单对位姿**需要更精确时才有用（例如已知另一对位姿固定）。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

Array = np.ndarray


class RefineError(ValueError):
    """输入或参数非法。"""


def skew(v: Array) -> Array:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rodrigues(omega: Array) -> Array:
    """旋转向量 → 旋转矩阵（Rodrigues 公式）。"""
    w = np.asarray(omega, dtype=np.float64)
    th = float(np.linalg.norm(w))
    Kx = skew(w)
    if th < 1e-12:
        return np.eye(3) + Kx
    return (np.eye(3) + (math.sin(th) / th) * Kx
            + ((1.0 - math.cos(th)) / (th * th)) * (Kx @ Kx))


def sampson_sq(E: Array, x1: Array, x2: Array) -> Array:
    """逐点 Sampson 距离的平方（归一化像平面坐标量纲）。"""
    E = np.asarray(E, dtype=np.float64)
    h1 = np.hstack([x1, np.ones((len(x1), 1))])
    h2 = np.hstack([x2, np.ones((len(x2), 1))])
    Ex1 = h1 @ E.T
    Etx2 = h2 @ E
    num = (h2 * Ex1).sum(axis=1) ** 2
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return num / np.maximum(den, 1e-300)


def tangent_basis(t: Array) -> Tuple[Array, Array]:
    """构造与 t 正交的一组标准正交基 (u, v)。"""
    tn = np.asarray(t, dtype=np.float64)
    tn = tn / max(float(np.linalg.norm(tn)), 1e-300)
    # 选一个与 t 最不平行的坐标轴
    axis = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(axis, tn))) > 0.9:
        axis = np.array([0.0, 0.0, 1.0])
    u = np.cross(tn, axis)
    u = u / max(float(np.linalg.norm(u)), 1e-300)
    v = np.cross(tn, u)
    v = v / max(float(np.linalg.norm(v)), 1e-300)
    return u, v


def to_yd(R: Array, t: Array) -> Tuple[Array, Array]:
    """y-up 相机系 → y-down 归一化像平面系（与 `K⁻¹[u,v,1]` 同口径）。

    ★ 不做的后果：拿 y-up 的 (R,t) 配 y-down 的归一化坐标算 Sampson，
      等于差了半个反射 —— 优化器会"降低代价但位姿越走越偏"（v0.22 实测）。
    """
    D = np.diag([1.0, -1.0, 1.0])
    return D @ np.asarray(R, float) @ D, D @ np.asarray(t, float)


def refine_essential(R: Array, t: Array, x1: Array, x2: Array, *,
                     iters: int = 80, lam0: float = 1e-3,
                     fd_step: float = 1e-6,
                     improvement_tol: float = 1e-15
                     ) -> Dict[str, Any]:
    """对内点做 LM 精化。`x1/x2` 必须是**归一化像平面坐标**（x = K⁻¹[u,v,1]）。

    返回 {R, t, cost_before, cost_after, iters_run, accepted, n_points, warning}。
    """
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    if len(x1) < 8 or len(x1) != len(x2):
        raise RefineError("refine_essential: 需要 >=8 组且数量相等，得到 %d/%d"
                          % (len(x1), len(x2)))
    # ★ 进函数第一件事：换算到 y-down，与传入的归一化坐标口径一致
    Rn, tn = to_yd(R, t)
    Rn = Rn.copy(); tn = tn.copy()
    nrm = float(np.linalg.norm(tn))
    if nrm < 1e-12:
        raise RefineError("refine_essential: 平移为零")
    tn = tn / nrm

    def cost_of(p: Array) -> float:
        R = rodrigues(p[:3]) @ Rn
        u, v = tangent_basis(tn)
        tt = tn + float(p[3]) * u + float(p[4]) * v
        n2 = float(np.linalg.norm(tt))
        if n2 < 1e-12:
            return float("inf")
        E = skew(tt / n2) @ R
        s = sampson_sq(E, x1, x2)
        if not np.isfinite(s).all():
            return float("inf")
        return float(s.mean())

    p = np.zeros(5)
    c = cost_of(p)
    c0 = c
    lam = float(lam0)
    it = 0
    for it in range(1, int(iters) + 1):
        J = np.zeros(5)
        for k in range(5):
            dp = np.zeros(5)
            dp[k] = fd_step
            J[k] = (cost_of(p + dp) - c) / fd_step
        if not np.isfinite(J).all() or float(np.dot(J, J)) < 1e-300:
            break
        H = np.outer(J, J)
        try:
            step = -np.linalg.solve(H + lam * np.eye(5) * float(np.dot(J, J)), J)
        except np.linalg.LinAlgError:
            break
        accepted = False
        for _ in range(15):
            p_new = p + step
            c_new = cost_of(p_new)
            if np.isfinite(c_new) and c_new < c:
                p, c = p_new, c_new
                lam = max(lam * 0.3, 1e-12)
                accepted = True
                break
            lam *= 10.0
            step = step * 0.5
        if not accepted:
            break
        if (c0 - c) <= improvement_tol * abs(c0):
            break

    R_out = rodrigues(p[:3]) @ Rn
    u, v = tangent_basis(tn)
    t_out = tn + float(p[3]) * u + float(p[4]) * v
    n2 = float(np.linalg.norm(t_out))
    if n2 > 1e-12:
        t_out = t_out / n2
    else:
        t_out = tn
    # ★ 返回前换回 y-up（调用方拿到的 (R,t) 一律是 y-up 口径）
    D = np.diag([1.0, -1.0, 1.0])
    R_out = D @ R_out @ D
    t_out = D @ t_out
    return {"R": R_out, "t": t_out,
            "cost_before": round(c0, 14) if np.isfinite(c0) else None,
            "cost_after": round(c, 14) if np.isfinite(c) else None,
            "iters_run": it, "accepted": bool(c < c0),
            "n_points": int(len(x1)),
            "warning": None if c < c0 else "精化未能降低代价，已返回原解"}
