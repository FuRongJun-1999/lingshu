# -*- coding: utf-8 -*-
"""joint_ba · 以**三角化重投影**为代价的三视图联合优化（替掉 Sampson 单项）

★ 为什么要换代价函数（v0.39 实测）
  三视图上，`bundle_adjust` 只最小化 Sampson（代数）代价：
    · Sampson 7.97e-4 → 2.13e-6（降两个量级）
    · |t3| = 0.932，真值 0.925（尺度很准）
    · 但**三角化重投影 15.3 px → 32 px（变差）**
  原因是 Sampson 只约束「点在该对极线上」，**不管三条射线是否交于一点**；
  而重建要的正是「交于一点」。所以代价必须直接量三角化后的重投影误差。

★ 参数化（与 gauge 固定）
  · |t2| ≡ 1（单目多视图的经典 gauge，尺度不可观测）；
  · 11 维：ω2(3) 旋转增量、d2(2) 在 t2 正交补里的方向增量、ω3(3)、δ3(3)（t3 全自由，含长度）；
  · 全部为**增量**，起点 0；旋转用 Rodrigues。

★ 鲁棒性
  Huber（默认 δ=3 px）：外点对代价线性增长，不会把整体拉走。

★ 诚实边界
  · 数值雅可比（有限差分）；11 维 ⇒ 每次迭代 11 次代价评估，规模 ≤500 点尚可；
  · 只优化两视图位姿与 t3，**不优化内参**（f 已知）；
  · 收敛到局部极小的风险存在：返回 `accepted` 与前后代价，不静默采纳。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


class JointBAError(ValueError):
    """输入或参数非法。"""


def rodrigues(omega: Array) -> Array:
    w = np.asarray(omega, dtype=np.float64)
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * Kx + (1.0 - math.cos(th)) * (Kx @ Kx)


def tangent_basis(t: Array) -> Tuple[Array, Array]:
    t = np.asarray(t, dtype=np.float64)
    t = t / max(float(np.linalg.norm(t)), 1e-12)
    a = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(t, a)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(t, u)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    return u, v


def _P(K: Array, R: Array, t: Array) -> Array:
    return np.asarray(K, float) @ np.hstack([np.asarray(R, float), np.asarray(t, float)[:, None]])


def _triangulate_batch(Ps: Sequence[Array], uvs: Sequence[Array]) -> Array:
    """批量 DLT：每个点由 n 台相机给出 2n 行，取 AᵀA 最小特征向量。返回 (N,3)。"""
    N = len(uvs[0])
    rows = []
    for P, uv in zip(Ps, uvs):
        u = np.asarray(uv, float)[:, 0]
        v = np.asarray(uv, float)[:, 1]
        rows.append(u[:, None] * P[2][None, :] - P[0][None, :])
        rows.append(v[:, None] * P[2][None, :] - P[1][None, :])
    A = np.stack(rows, axis=1)                       # (N, 2n, 4)
    M = np.einsum("nij,nik->njk", A, A)
    _w, vecs = np.linalg.eigh(M)
    X = vecs[:, :, 0]                                 # 最小特征值对应的向量 (N,4)
    w = X[:, 3]
    w = np.where(np.abs(w) < 1e-12, np.nan, w)
    return X[:, :3] / w[:, None]


def _project_batch(P: Array, X: Array) -> Array:
    Xh = np.hstack([X, np.ones((len(X), 1))])
    p = Xh @ np.asarray(P, float).T
    z = p[:, 2]
    z = np.where(np.abs(z) < 1e-12, np.nan, z)
    return p[:, :2] / z[:, None], z


def joint_reproj_ba(pts1: Array, pts2: Array, pts3: Array, K: Array,
                    R2: Array, t2: Array, R3: Array, t3: Array, *,
                    huber_px: float = 3.0, iters: int = 60,
                    lam0: float = 1e-3, fd_step: float = 1e-6,
                    improvement_tol: float = 1e-12) -> Dict[str, Any]:
    """以三角化重投影（Huber）为代价，联合优化 R2,t2,R3,t3。"""
    p1 = np.asarray(pts1, float)
    p2 = np.asarray(pts2, float)
    p3 = np.asarray(pts3, float)
    n = len(p1)
    if not (len(p2) == len(p3) == n):
        raise JointBAError("三视图点数不等：%d/%d/%d" % (len(p1), len(p2), len(p3)))
    if n < 8:
        return {"ok": False, "reason": "点太少（%d < 8）" % n}
    # PinholeCamera.project uses a camera y axis that points up.
    K = np.asarray(K, float).copy()
    K[1, 1] = -K[1, 1]
    R2_0 = np.asarray(R2, float).copy()
    R3_0 = np.asarray(R3, float).copy()
    t2_0 = np.asarray(t2, float)
    t3_0 = np.asarray(t3, float)
    n2 = float(np.linalg.norm(t2_0))
    if not math.isfinite(n2) or n2 < 1e-9:
        return {"ok": False, "reason": "t2 无有效基线，无法固定尺度"}
    n3 = float(np.linalg.norm(t3_0))
    if not math.isfinite(n3) or n3 < 1e-9:
        return {"ok": False, "reason": "t3 无有效基线"}
    t2_0 = t2_0 / n2
    t3_0 = t3_0 / n2
    u2, v2 = tangent_basis(t2_0)

    def unpack(p: Array):
        R2i = rodrigues(p[0:3]) @ R2_0
        tt = t2_0 + float(p[3]) * u2 + float(p[4]) * v2
        nn = float(np.linalg.norm(tt))
        if nn < 1e-12:
            return None
        R3i = rodrigues(p[5:8]) @ R3_0
        t3i = t3_0 + np.asarray(p[8:11], float)
        return R2i, tt / nn, R3i, t3i

    def cost_of(p: Array) -> float:
        up = unpack(p)
        if up is None:
            return float("inf")
        R2i, t2i, R3i, t3i = up
        Ps = [_P(K, np.eye(3), np.zeros(3)), _P(K, R2i, t2i), _P(K, R3i, t3i)]
        X = _triangulate_batch(Ps, [p1, p2, p3])
        if not np.isfinite(X).all():
            return float("inf")
        # ★ 只在**有效点**上归一，且**不要求先有足够内点**：
        #   初值差时（例如 |t3| 差 2.5 倍）不会出现「一个 Huber 内点都没有 ⇒ 代价 inf」的死锁
        #   —— v0.40 实测踩过：修复前 cost 一直是 inf，优化器原地不动。
        tot = 0.0
        cnt = 0
        for P, uv in zip(Ps, (p1, p2, p3)):
            proj, z = _project_batch(P, X)
            valid = np.isfinite(proj).all(axis=1) & (z > 0)
            if not valid.any():
                continue
            r = np.linalg.norm(proj[valid] - uv[valid], axis=1)
            small = r <= huber_px
            tot += float(np.sum(0.5 * r[small] ** 2))
            tot += float(np.sum(huber_px * (r[~small] - 0.5 * huber_px)))
            cnt += int(valid.sum())
        if cnt < 8:
            return float("inf")
        return tot / float(cnt)

    p = np.zeros(11)
    c = cost_of(p)
    if not math.isfinite(c):
        return {"ok": False, "reason": "初始位姿没有足够的有效重投影"}
    c0 = c
    lam = float(lam0)
    it = 0
    for it in range(1, int(iters) + 1):
        J = np.zeros(11)
        for k in range(11):
            dp = np.zeros(11)
            dp[k] = fd_step
            J[k] = (cost_of(p + dp) - c) / fd_step
        if not np.isfinite(J).all() or float(np.dot(J, J)) < 1e-300:
            break
        H = np.outer(J, J)
        previous_cost = c
        try:
            step = -np.linalg.solve(H + lam * np.eye(11) * max(float(np.dot(J, J)), 1e-12), J)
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
            step /= 2.0
        if not accepted:
            break
        if previous_cost - c <= improvement_tol * max(abs(previous_cost), 1e-30):
            break
    up = unpack(p)
    if up is None:
        return {"ok": False, "reason": "优化结果不可用"}
    R2f, t2f, R3f, t3f = up
    return {"ok": True, "R2": R2f, "t2": t2f, "R3": R3f, "t3": t3f,
            "cost_before": c0, "cost_after": c,
            "iters_run": int(it), "accepted": bool(c < c0)}
