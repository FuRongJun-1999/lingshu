# -*- coding: utf-8 -*-
"""joint_ba · 以**三角化重投影**为代价的三视图联合优化（替掉 Sampson 单项）

★ 为什么要换代价函数（v0.39 实测）
  三视图上，`bundle_adjust` 只最小化 Sampson（代数）代价：
    · Sampson 7.97e-4 → 2.13e-6（降两个量级）
    · |t3| = 0.932，真值 0.925（尺度很准）
    · 但**三角化重投影 15.3 px → 32 px（变差）**
  原因是 Sampson 只约束「点在该对极线上」，**不管三条射线是否交于一点**；
  而重建要的正是「交于一点」。所以代价必须直接量三角化后的重投影误差。

★ v0.41 修复的两个核心问题
  1. 坐标系口径：`_P(K, R, t)` 必须使用 y-up 相机口径（`K[1, 1] = -K[1, 1]`），
     与 `PinholeCamera.project` 和 `bundle.projection_matrix_up` 一致；
  2. 优化器：用**IRLS Huber 加权残差向量**的 Gauss-Newton / LM（`JᵀJ` 曲率），
     替代标量梯度的秩 1 外积（`g·gᵀ` 等价最速下降，会导致 `|t3|` 卡死不动）。

★ 参数化（与 gauge 固定）
  · |t2| ≡ 1（单目多视图的经典 gauge，尺度不可观测）；
  · 11 维：ω2(3) 旋转增量、d2(2) 在 t2 正交补里的方向增量、ω3(3)、δ3(3)（t3 全自由，含长度）；
  · 全部为**增量**，起点 0；旋转用 Rodrigues。

★ 鲁棒性
  Huber（默认 δ=3 px）：外点对代价线性增长，不会把整体拉走。

★ 诚实边界
  · 数值雅可比（有限差分）；11 维 ⇒ 每次迭代 11 次残差评估，规模 ≤500 点尚可；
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


def _parameter(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if (isinstance(value, (bool, np.bool_, np.timedelta64))
            or not isinstance(value, (int, float, np.integer, np.floating))):
        raise JointBAError(f"{name} 必须是有限实数")
    try:
        number = float(value)
    except OverflowError as exc:
        raise JointBAError(f"{name} 超出浮点范围") from exc
    if not math.isfinite(number) or number < 0.0 or (number == 0.0 and not allow_zero):
        limit = ">= 0" if allow_zero else "> 0"
        raise JointBAError(f"{name} 必须有限且 {limit}")
    return number


def _numbers(value: Any, name: str, shape: Tuple[Optional[int], ...]) -> Array:
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise JointBAError(f"{name} 必须是规则数值数组") from exc
    if raw.ndim != len(shape) or any(n is not None and n != m for n, m in zip(shape, raw.shape)):
        raise JointBAError(f"{name} 的形状必须是 {shape}")
    if raw.dtype.kind not in "iuf" or (not isinstance(value, np.ndarray) and any(
            isinstance(x, (bool, np.bool_)) for x in np.asarray(value, dtype=object).flat)):
        raise JointBAError(f"{name} 必须是非布尔实数数组")
    arr = raw.astype(np.float64, copy=False)
    if not np.isfinite(arr).all():
        raise JointBAError(f"{name} 必须是有限实数")
    return arr


def _rotation(value: Array, name: str) -> Array:
    R = _numbers(value, name, (3, 3))
    with np.errstate(over="ignore", invalid="ignore"):
        if (not np.allclose(R.T @ R, np.eye(3), atol=1e-4, rtol=0.0)
                or abs(float(np.linalg.det(R)) - 1.0) > 1e-3):
            raise JointBAError(f"{name} 必须是行列式为 +1 的正交旋转矩阵")
    return R


def rodrigues(omega: Array) -> Array:
    w = _numbers(omega, "omega", (3,))
    th = math.hypot(*w)
    if not math.isfinite(th):
        raise JointBAError("omega 旋转角超出浮点范围")
    if th == 0.0:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * Kx + 2.0 * math.sin(0.5 * th) ** 2 * (Kx @ Kx)


def _log_so3(R: Array) -> Array:
    """旋转矩阵的主值对数，接近半周时从最大对角元所在行列恢复旋转轴。"""
    R = _rotation(R, "R")
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = math.hypot(*v)
    c = float(np.trace(R)) - 1.0
    angle = math.atan2(s, c)
    if c >= 0.0 or s > 1e-6:
        return v * (angle / s if s > 0.0 else 0.5)
    i = int(np.argmax(np.diag(R)))
    axis = R[i] + R[:, i] - c * np.eye(3)[i]
    if axis @ v < 0.0:
        axis = -axis
    return axis * (angle / math.hypot(*axis))


def tangent_basis(t: Array) -> Tuple[Array, Array]:
    t = np.asarray(t, dtype=np.float64)
    t = t / max(float(np.linalg.norm(t)), 1e-12)
    a = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(t, a)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(t, u)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    return u, v


def _K_up(K: Array) -> Array:
    """与 PinholeCamera.project（y 向上）口径一致的 3x3 投影内参。"""
    Ku = np.asarray(K, dtype=np.float64).copy()
    Ku[1, 1] = -Ku[1, 1]
    return Ku


def _P(K: Array, R: Array, t: Array) -> Array:
    return np.asarray(K, float) @ np.hstack([np.asarray(R, float), np.asarray(t, float)[:, None]])


def _triangulate_batch(Ps: Sequence[Array], uvs: Sequence[Array]) -> Array:
    """批量 DLT：每个点由 n 台相机给出 2n 行，取 AᵀA 最小特征向量。返回 (N,3)。"""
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


def _project_batch(P: Array, X: Array) -> Tuple[Array, Array]:
    Xh = np.hstack([X, np.ones((len(X), 1))])
    p = Xh @ np.asarray(P, float).T
    z = p[:, 2]
    z_safe = np.where(np.abs(z) < 1e-12, np.nan, z)
    return p[:, :2] / z_safe[:, None], z


def joint_reproj_ba(pts1: Array, pts2: Array, pts3: Array, K: Array,
                    R2: Array, t2: Array, R3: Array, t3: Array, *,
                    huber_px: float = 3.0, iters: int = 60,
                    lam0: float = 1e-3, fd_step: float = 1e-6,
                    improvement_tol: float = 1e-12) -> Dict[str, Any]:
    """以三角化重投影（Huber）为代价，用 Gauss-Newton LM 联合优化 R2,t2,R3,t3。"""
    if (isinstance(iters, (bool, np.bool_, np.timedelta64))
            or not isinstance(iters, (int, np.integer)) or iters < 0):
        raise JointBAError("iters 必须是非负整数")
    huber_px = _parameter(huber_px, "huber_px")
    lam0 = _parameter(lam0, "lam0")
    fd_step = _parameter(fd_step, "fd_step")
    improvement_tol = _parameter(improvement_tol, "improvement_tol", allow_zero=True)
    K = _numbers(K, "K", (3, 3))
    if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
        raise JointBAError("K 的 fx 和 fy 必须 > 0")
    R2_0 = _rotation(R2, "R2")
    R3_0 = _rotation(R3, "R3")
    t2_0 = _numbers(t2, "t2", (3,))
    t3_0 = _numbers(t3, "t3", (3,))
    p1 = _numbers(pts1, "pts1", (None, 2))
    p2 = _numbers(pts2, "pts2", (None, 2))
    p3 = _numbers(pts3, "pts3", (None, 2))
    n = len(p1)
    if not (len(p2) == len(p3) == n):
        raise JointBAError("三视图点数不等：%d/%d/%d" % (len(p1), len(p2), len(p3)))
    if n < 8:
        return {"ok": False, "reason": "点太少（%d < 8）" % n}
    Ku = _K_up(K)
    n2 = math.hypot(*t2_0)
    if not math.isfinite(n2) or n2 < 1e-9:
        return {"ok": False, "reason": "t2 无有效基线，无法固定尺度"}
    n3 = math.hypot(*t3_0)
    if not math.isfinite(n3) or n3 < 1e-9:
        return {"ok": False, "reason": "t3 无有效基线"}
    t2_0 = t2_0 / n2
    t3_0 = t3_0 / n2
    u2, v2 = tangent_basis(t2_0)

    def unpack(p: Array) -> Optional[Tuple[Array, Array, Array, Array]]:
        # 以原始旋转为基点，只对局部增量求指数，避免在 π 附近跨越对数分支。
        if not np.isfinite(p).all():
            return None
        R2i = rodrigues(p[0:3]) @ R2_0
        tt = t2_0 + float(p[3]) * u2 + float(p[4]) * v2
        nn = float(np.linalg.norm(tt))
        if nn < 1e-12:
            return None
        R3i = rodrigues(p[5:8]) @ R3_0
        t3i = t3_0 + np.asarray(p[8:11], float)
        return R2i, tt / nn, R3i, t3i

    def eval_residuals(p: Array) -> Tuple[Optional[Array], float]:
        up = unpack(p)
        if up is None:
            return None, float("inf")
        R2i, t2i, R3i, t3i = up
        Ps = [_P(Ku, np.eye(3), np.zeros(3)), _P(Ku, R2i, t2i), _P(Ku, R3i, t3i)]
        try:
            X = _triangulate_batch(Ps, [p1, p2, p3])
        except np.linalg.LinAlgError:
            return None, float("inf")
        if not np.isfinite(X).all():
            return None, float("inf")
        # ★ 只在**有效点**上归一，且**不要求先有足够内点**（v0.40 教训）；
        #   同时返回 IRLS Huber 加权残差向量用于真正的 JᵀJ 二阶曲率求解。
        res_parts = []
        tot = 0.0
        cnt = 0
        for P, uv in zip(Ps, (p1, p2, p3)):
            proj, z = _project_batch(P, X)
            valid = np.isfinite(proj).all(axis=1) & (z > 0)
            diff = np.where(valid[:, None], proj - uv, 0.0)
            rn = np.hypot(diff[:, 0], diff[:, 1])
            # δ > 0，因此内点的权重恰好为 1，且开方前的比值不会超过 1。
            w = np.sqrt(huber_px / np.maximum(rn, huber_px))
            w[~valid] = 0.0
            res_parts.append((w[:, None] * diff).ravel())
            if valid.any():
                ro = rn[valid]
                small = ro <= huber_px
                tot += float(np.sum(0.5 * ro[small] ** 2))
                tot += float(np.sum(huber_px * (ro[~small] - 0.5 * huber_px)))
                cnt += int(valid.sum())
        if cnt < 8:
            return None, float("inf")
        return np.concatenate(res_parts), tot / float(cnt)

    p = np.zeros(11)
    r, c = eval_residuals(p)
    if r is None or not np.isfinite(c):
        return {"ok": False, "reason": "初值无可三角化有效点"}
    c0 = c
    lam = float(lam0)
    it = 0
    for it in range(1, int(iters) + 1):
        J = np.zeros((len(r), 11))
        ok_jac = True
        for k in range(11):
            dp = np.zeros(11)
            dp[k] = fd_step
            rk, _ = eval_residuals(p + dp)
            if rk is None:
                ok_jac = False
                break
            J[:, k] = (rk - r) / fd_step
        if not ok_jac or not np.isfinite(J).all():
            break
        JtJ = J.T @ J
        g = J.T @ r
        if float(np.dot(g, g)) < 1e-300:
            break
        diag = np.maximum(np.diag(JtJ), 1e-8)
        previous_cost = c
        accepted = False
        step = np.zeros(11)
        for _ in range(15):
            try:
                step = -np.linalg.solve(JtJ + lam * np.diag(diag), g)
            except np.linalg.LinAlgError:
                break
            p_new = p + step
            r_new, c_new = eval_residuals(p_new)
            if r_new is not None and np.isfinite(c_new) and c_new < c:
                p, r, c = p_new, r_new, c_new
                lam = max(lam * 0.3, 1e-12)
                accepted = True
                break
            lam = 4.0 * lam
        if not accepted:
            break
        if float(np.linalg.norm(step)) < 1e-9:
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
