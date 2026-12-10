# -*- coding: utf-8 -*-
"""sparse_ba · 解析雅可比 + Schur 补 N 视图稀疏光束法平差（纯 NumPy）

★ 为什么需要它（v0.41 → v0.42）
  `joint_ba.py` 面向三视图全局共视点、用隐式 DLT + 11 维数值雅可比。
  要支持任意 N 帧（N >= 3）视频/多视角序列与**局部共视轨迹**（并非所有点都出现在第 0 帧），
  必须显式参数化 N 台相机位姿 + M 个 3D 点，并通过 Schur 补消元（Hpp 为 M 个 3x3 块对角），
  将线性求解规模降到 (6N x 6N)。

★ 坐标系与 Gauge
  · 相机投影一律使用 y-up 口径：u = fx*x/z + cx, v = cy - fy*y/z（与 PinholeCamera 一致）；
  · 固定第 0 台相机（ref_cam=0）不动；每步接受后将全局刚体与尺度归一化到 |t_1 - R_1 R_0^T t_0| = 1
    （保证单目 BA 不发生整体漂移或尺度坍缩）。

★ 鲁棒性
  · IRLS Huber 权重（默认 δ=2.5 px）；
  · 严格检查深度 z > 0 与步长接受条件，不静默发散。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .joint_ba import rodrigues

Array = np.ndarray


class SparseBAError(ValueError):
    """输入或参数非法。"""


def _skew_batch(v: Array) -> Array:
    """(K, 3) -> (K, 3, 3) 反对称矩阵。"""
    K = len(v)
    S = np.zeros((K, 3, 3), dtype=np.float64)
    S[:, 0, 1] = -v[:, 2]
    S[:, 0, 2] = v[:, 1]
    S[:, 1, 0] = v[:, 2]
    S[:, 1, 2] = -v[:, 0]
    S[:, 2, 0] = -v[:, 1]
    S[:, 2, 1] = v[:, 0]
    return S


def _project_so3(R: Array) -> Array:
    """将近似旋转矩阵正交投影回 SO(3)，消除连乘累积浮点漂移。"""
    U, _s, Vt = np.linalg.svd(R)
    Q = U @ Vt
    if float(np.linalg.det(Q)) < 0.0:
        U[:, -1] = -U[:, -1]
        Q = U @ Vt
    return Q


def _normalize_gauge(Rs: List[Array], ts: List[Array], Xs: Array,
                     ref: int = 0, scale_ref: int = 1
                     ) -> Tuple[List[Array], List[Array], Array]:
    """将第 ref 台相机刚体固定在 (I, 0)，并令 |t_{scale_ref}| = 1。"""
    R0 = Rs[ref]
    t0 = ts[ref]
    Rs_n = [_project_so3(R @ R0.T) for R in Rs]
    ts_n = [t - Rn @ t0 for t, Rn in zip(ts, Rs_n)]
    Xs_n = (R0 @ Xs.T + t0[:, None]).T
    s = float(np.linalg.norm(ts_n[scale_ref]))
    if s <= 1e-12 or not np.isfinite(s):
        raise SparseBAError("基线退化，无法归一化尺度")
    ts_n = [t / s for t in ts_n]
    Xs_n = Xs_n / s
    return Rs_n, ts_n, Xs_n


def _as_positive_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise SparseBAError(f"{name} 不能为布尔值")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise SparseBAError(f"{name} 必须为有限正数") from exc
    if not math.isfinite(out) or out <= 0.0:
        raise SparseBAError(f"{name} 必须为有限正数")
    return out


def _as_int_in_range(val: Any, name: str, low: int, high: Optional[int] = None) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise SparseBAError(f"{name} 必须为整数")
    out = int(val)
    if out < low or (high is not None and out >= high):
        raise SparseBAError(f"{name} 超出有效范围")
    return out


def _as_finite_float_array(
    val: Any,
    name: str,
    *,
    shape: Optional[Tuple[int, ...]] = None,
    ndim: Optional[int] = None,
    last_dim: Optional[int] = None,
) -> Array:
    try:
        arr = np.asarray(val, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SparseBAError(f"{name} 必须为有限数值数组") from exc
    if shape is not None and arr.shape != shape:
        raise SparseBAError(f"{name} 形状必须为 {shape}")
    if ndim is not None and arr.ndim != ndim:
        raise SparseBAError(f"{name} 维度必须为 {ndim}")
    if last_dim is not None and (arr.ndim < 1 or arr.shape[-1] != last_dim):
        raise SparseBAError(f"{name} 最后一维必须为 {last_dim}")
    if not np.isfinite(arr).all():
        raise SparseBAError(f"{name} 包含非有限值 (NaN/Inf)")
    return arr


def _validate_index_array(seq: Sequence[int], name: str, upper: int) -> Array:
    if isinstance(seq, (str, bytes)):
        raise SparseBAError(f"{name} 必须为一维整数索引序列")
    items: Optional[List[Any]] = None
    if isinstance(seq, np.ndarray):
        if seq.ndim != 1:
            raise SparseBAError(f"{name} 必须为一维整数索引序列")
        if seq.dtype == np.bool_:
            raise SparseBAError(f"{name} 不能包含布尔值")
        if seq.dtype == object:
            items = seq.tolist()
        elif not np.issubdtype(seq.dtype, np.integer):
            raise SparseBAError(f"{name} 必须为整数数组")
        else:
            idx = seq.astype(np.int64, copy=False)
    else:
        try:
            items = list(seq)
        except TypeError as exc:
            raise SparseBAError(f"{name} 必须为一维整数索引序列") from exc

    if items is not None:
        for x in items:
            if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
                raise SparseBAError(f"{name} 必须只包含整数索引")
        idx = np.asarray(items, dtype=np.int64)

    if len(idx) > 0 and (int(idx.min()) < 0 or int(idx.max()) >= upper):
        raise SparseBAError(f"{name} 索引越界")
    return idx


def sparse_bundle_adjust(
    K: Array,
    Rs_init: Sequence[Array],
    ts_init: Sequence[Array],
    points_3d: Array,
    obs_cam: Sequence[int],
    obs_pt: Sequence[int],
    obs_uv: Array,
    *,
    huber_px: float = 2.5,
    iters: int = 35,
    lam0: float = 1e-3,
    fixed_cam: int = 0,
    scale_cam: int = 1,
    normalize_gauge: bool = True,
) -> Dict[str, Any]:
    """N 视图稀疏光束法平差（解析雅可比 + Schur 补 LM）。"""
    K = _as_finite_float_array(K, "K", shape=(3, 3))
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise SparseBAError("内参焦距 fx, fy 必须大于 0")

    try:
        n_cams = len(Rs_init)
        n_ts = len(ts_init)
    except TypeError as exc:
        raise SparseBAError("Rs_init 与 ts_init 必须为序列") from exc
    if n_ts != n_cams or n_cams < 2:
        raise SparseBAError("相机数量不匹配或少于 2 台")

    huber_px = _as_positive_float(huber_px, "huber_px")
    lam0 = _as_positive_float(lam0, "lam0")
    iters = _as_int_in_range(iters, "iters", 0)
    fixed_cam = _as_int_in_range(fixed_cam, "fixed_cam", 0, n_cams)
    scale_cam = _as_int_in_range(scale_cam, "scale_cam", 0, n_cams)
    if normalize_gauge and fixed_cam == scale_cam:
        raise SparseBAError("normalize_gauge=True 时 fixed_cam 与 scale_cam 不能相同")

    Rs = [_as_finite_float_array(R, "Rs_init", shape=(3, 3)).copy() for R in Rs_init]
    ts = [_as_finite_float_array(t, "ts_init", shape=(3,)).copy() for t in ts_init]
    Xs = _as_finite_float_array(points_3d, "points_3d", ndim=2, last_dim=3).copy()
    n_pts = len(Xs)
    uv = _as_finite_float_array(obs_uv, "obs_uv", ndim=2, last_dim=2)
    n_obs = len(uv)

    c_idx = _validate_index_array(obs_cam, "obs_cam", n_cams)
    p_idx = _validate_index_array(obs_pt, "obs_pt", n_pts)
    if not (len(c_idx) == len(p_idx) == n_obs):
        raise SparseBAError("观测数组长度不一致")
    if n_obs < 8 or n_pts < 4:
        return {"ok": False, "reason": "观测或 3D 点数不足"}

    if normalize_gauge:
        Rs, ts, Xs = _normalize_gauge(Rs, ts, Xs, ref=fixed_cam, scale_ref=scale_cam)

    def evaluate(Rs_cur: Sequence[Array], ts_cur: Sequence[Array], Xs_cur: Array,
                 compute_jac: bool = True):
        R_arr = np.stack(Rs_cur, axis=0)         # (N, 3, 3)
        t_arr = np.stack(ts_cur, axis=0)         # (N, 3)
        Rk = R_arr[c_idx]                        # (K, 3, 3)
        tk = t_arr[c_idx]                        # (K, 3)
        Xk = Xs_cur[p_idx]                       # (K, 3)
        RX = np.einsum("kij,kj->ki", Rk, Xk)     # (K, 3)
        Xc = RX + tk                             # (K, 3)
        z = Xc[:, 2]
        valid = z > 1e-5
        if int(valid.sum()) < 8:
            return None

        zs = np.where(valid, z, 1.0)
        u_pred = fx * Xc[:, 0] / zs + cx
        v_pred = cy - fy * Xc[:, 1] / zs
        res = np.column_stack([
            np.where(valid, u_pred - uv[:, 0], 0.0),
            np.where(valid, v_pred - uv[:, 1], 0.0),
        ])  # (K, 2)
        rn = np.linalg.norm(res, axis=1)
        w = np.where(
            valid,
            np.where(rn <= huber_px, 1.0, np.sqrt(huber_px / np.maximum(rn, 1e-12))),
            0.0,
        )
        ro = rn[valid]
        small = ro <= huber_px
        cost = (
            float(np.sum(0.5 * ro[small] ** 2))
            + float(np.sum(huber_px * (ro[~small] - 0.5 * huber_px)))
        ) / float(valid.sum())

        if not compute_jac:
            return cost, rn[valid], None

        # 解析投影雅可比 J_proj: (K, 2, 3)
        inv_z = np.where(valid, 1.0 / zs, 0.0)
        inv_z2 = inv_z * inv_z
        J_proj = np.zeros((n_obs, 2, 3), dtype=np.float64)
        J_proj[:, 0, 0] = fx * inv_z
        J_proj[:, 0, 2] = -fx * Xc[:, 0] * inv_z2
        J_proj[:, 1, 1] = -fy * inv_z
        J_proj[:, 1, 2] = fy * Xc[:, 1] * inv_z2

        # 相机雅可比 Jc: (K, 2, 6), 增量顺序 [d_omega(3), d_t(3)]
        dXc_dcam = np.zeros((n_obs, 3, 6), dtype=np.float64)
        dXc_dcam[:, :, :3] = -_skew_batch(RX)
        dXc_dcam[:, :, 3:] = np.eye(3)[None, :, :]
        Jc = np.einsum("kij,kjl->kil", J_proj, dXc_dcam) * w[:, None, None]

        # 点雅可比 Jp: (K, 2, 3)
        Jp = np.einsum("kij,kjl->kil", J_proj, Rk) * w[:, None, None]
        rw = res * w[:, None]
        return cost, rn[valid], (Jc, Jp, rw)

    ev0 = evaluate(Rs, ts, Xs, compute_jac=True)
    if ev0 is None:
        return {"ok": False, "reason": "初值无可投影有效点"}
    c0, rn0, jac_data = ev0
    c = c0
    lam = float(lam0)
    it = 0

    for it in range(1, int(iters) + 1):
        Jc, Jp, rw = jac_data
        # 组装正规方程块
        Hcc = np.zeros((6 * n_cams, 6 * n_cams), dtype=np.float64)
        gc = np.zeros(6 * n_cams, dtype=np.float64)
        Hpp = np.zeros((n_pts, 3, 3), dtype=np.float64)
        gp = np.zeros((n_pts, 3), dtype=np.float64)
        Hcp = np.zeros((6 * n_cams, 3 * n_pts), dtype=np.float64)

        Hcc_k = np.einsum("kij,kil->kjl", Jc, Jc)          # (K, 6, 6)
        gc_k = np.einsum("kij,ki->kj", Jc, rw)             # (K, 6)
        Hpp_k = np.einsum("kij,kil->kjl", Jp, Jp)          # (K, 3, 3)
        gp_k = np.einsum("kij,ki->kj", Jp, rw)             # (K, 3)
        Hcp_k = np.einsum("kij,kil->kjl", Jc, Jp)          # (K, 6, 3)

        for k in range(n_obs):
            ci = int(c_idx[k])
            pi = int(p_idx[k])
            cs = slice(6 * ci, 6 * ci + 6)
            ps = slice(3 * pi, 3 * pi + 3)
            Hcc[cs, cs] += Hcc_k[k]
            gc[cs] += gc_k[k]
            Hpp[pi] += Hpp_k[k]
            gp[pi] += gp_k[k]
            Hcp[cs, ps] += Hcp_k[k]

        # 固定参考相机
        fcs = slice(6 * fixed_cam, 6 * fixed_cam + 6)
        Hcc[fcs, :] = 0.0
        Hcc[:, fcs] = 0.0
        Hcc[fcs, fcs] = np.eye(6)
        gc[fcs] = 0.0
        Hcp[fcs, :] = 0.0

        accepted = False
        for _ in range(12):
            # 阻尼 Hpp 并批量求逆 (M, 3, 3)
            diag_p = np.maximum(np.diagonal(Hpp, axis1=1, axis2=2), 1e-6)
            Hpp_d = Hpp.copy()
            idx3 = np.arange(3)
            Hpp_d[:, idx3, idx3] += lam * diag_p
            try:
                Hpp_inv = np.linalg.inv(Hpp_d)             # (M, 3, 3)
            except np.linalg.LinAlgError:
                lam = 4.0 * lam
                continue

            # 组装块对角逆 (3M, 3M) 向量化乘法
            Hcp_blocks = Hcp.reshape(6 * n_cams, n_pts, 3)
            Hcp_Hppinv = np.einsum("cmi,mij->cmj", Hcp_blocks, Hpp_inv).reshape(6 * n_cams, 3 * n_pts)
            S = Hcc - Hcp_Hppinv @ Hcp.T
            bS = gc - Hcp_Hppinv @ gp.ravel()

            diag_c = np.maximum(np.diag(S), 1e-6)
            S_d = S + lam * np.diag(diag_c)
            try:
                dc = -np.linalg.solve(S_d, bS)
            except np.linalg.LinAlgError:
                lam = 4.0 * lam
                continue

            # 回代 3D 点增量
            HcpT_dc = (Hcp.T @ dc).reshape(n_pts, 3)
            dp = -np.einsum("mij,mj->mi", Hpp_inv, gp + HcpT_dc)

            Rs_new = [rodrigues(dc[6 * i: 6 * i + 3]) @ Rs[i] for i in range(n_cams)]
            ts_new = [ts[i] + dc[6 * i + 3: 6 * i + 6] for i in range(n_cams)]
            Xs_new = Xs + dp
            if normalize_gauge:
                Rs_new, ts_new, Xs_new = _normalize_gauge(
                    Rs_new, ts_new, Xs_new, ref=fixed_cam, scale_ref=scale_cam
                )

            ev_new = evaluate(Rs_new, ts_new, Xs_new, compute_jac=True)
            if ev_new is not None and np.isfinite(ev_new[0]) and ev_new[0] < c:
                Rs, ts, Xs = Rs_new, ts_new, Xs_new
                c_new, rn_cur, jac_data = ev_new
                dc_norm = float(np.linalg.norm(dc))
                c = c_new
                lam = max(lam * 0.3, 1e-12)
                accepted = True
                break
            lam = 4.0 * lam

        if not accepted:
            break
        if dc_norm < 1e-8:
            break

    ev_final = evaluate(Rs, ts, Xs, compute_jac=False)
    rn_final = ev_final[1] if ev_final is not None else rn0
    return {
        "ok": True,
        "Rs": Rs,
        "ts": ts,
        "points_3d": Xs,
        "cost_before": c0,
        "cost_after": c,
        "median_err_px": round(float(np.median(rn_final)), 4),
        "rms_err_px": round(float(np.sqrt(np.mean(rn_final ** 2))), 4),
        "iters_run": int(it),
        "accepted": bool(c < c0),
    }
