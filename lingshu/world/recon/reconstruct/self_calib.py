# -*- coding: utf-8 -*-
"""self_calib · 无先验内参自标定（焦距 f + 一阶径向畸变 k1 估计与联合精化）

★ 为什么需要（v0.52 → v0.53）
  此前流水线均假设内参 K 与去畸变函数已知（E1）。当面对未知相机的图像序列时，
  本模块通过：
    1. 前三帧共同轨迹上的焦距粗网格扫描（以三视图联合初始化 + BA 重投影为判据）；
    2. 交替优化（外参/3D点由 `sparse_bundle_adjust` 更新 ↔ (f, k1) 由 Gauss-Newton LM 更新）；
  在无先验内参的情况下恢复焦距 f 与径向畸变系数 k1，并直接输出可用于 `WorldReconEngine` 的 K 与去畸变函数。
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import three_view as T3
from .sfm import build_feature_tracks
from .sparse_ba import sparse_bundle_adjust
from .three_view_init import joint_init_three_view

Array = np.ndarray


class SelfCalibError(ValueError):
    """输入或参数非法。"""


def make_radial_undistort(
    f: float, cx: float, cy: float, k1: float, k2: float = 0.0, iters: int = 5
) -> Callable[[Array], Array]:
    """构造 Brown-Conrady 径向去畸变函数（像素坐标 -> 无畸变像素坐标，y-up 口径）。"""
    f_v, cx_v, cy_v, k1_v, k2_v = float(f), float(cx), float(cy), float(k1), float(k2)

    def _und(pts: Array) -> Array:
        p = np.asarray(pts, dtype=np.float64)
        if len(p) == 0:
            return p.copy()
        xd = (p[:, 0] - cx_v) / f_v
        yd = (cy_v - p[:, 1]) / f_v
        xn, yn = xd.copy(), yd.copy()
        for _ in range(int(iters)):
            r2 = xn * xn + yn * yn
            rad = 1.0 + k1_v * r2 + k2_v * r2 * r2
            rad = np.where(np.abs(rad) < 1e-6, 1.0, rad)
            xn = xd / rad
            yn = yd / rad
        return np.column_stack([f_v * xn + cx_v, cy_v - f_v * yn])

    return _und


def _refine_fk1_gn(
    Rs: Sequence[Array],
    ts: Sequence[Array],
    Xs: Array,
    obs_cam: Array,
    obs_pt: Array,
    obs_uv_raw: Array,
    w: float,
    h: float,
    f0: float,
    k1_0: float = 0.0,
    *,
    huber_px: float = 3.0,
    iters: int = 20,
) -> Tuple[float, float, float]:
    """固定外参与 3D 点，用 Gauss-Newton LM 联合优化焦距 f 与径向畸变 k1。"""
    cx, cy = w / 2.0, h / 2.0
    R_arr = np.stack(Rs, axis=0)
    t_arr = np.stack(ts, axis=0)
    Xk = Xs[obs_pt]
    Xc = np.einsum("kij,kj->ki", R_arr[obs_cam], Xk) + t_arr[obs_cam]
    z = Xc[:, 2]
    valid = z > 1e-5
    if int(valid.sum()) < 8:
        return f0, k1_0, float("inf")
    xn = Xc[valid, 0] / z[valid]
    yn = Xc[valid, 1] / z[valid]
    r2 = xn * xn + yn * yn
    uv_v = obs_uv_raw[valid]

    def eval_res(p: Array) -> Tuple[Array, float]:
        f_v = float(p[0])
        k1_v = float(p[1])
        rad = 1.0 + k1_v * r2
        u_pred = f_v * xn * rad + cx
        v_pred = cy - f_v * yn * rad
        res = np.column_stack([u_pred - uv_v[:, 0], v_pred - uv_v[:, 1]])
        rn = np.linalg.norm(res, axis=1)
        wt = np.where(rn <= huber_px, 1.0, np.sqrt(huber_px / np.maximum(rn, 1e-12)))
        ro = rn
        small = ro <= huber_px
        cost = (
            float(np.sum(0.5 * ro[small] ** 2))
            + float(np.sum(huber_px * (ro[~small] - 0.5 * huber_px)))
        ) / float(len(ro))
        return (res * wt[:, None]).ravel(), cost

    p = np.array([float(f0), float(k1_0)], dtype=np.float64)
    r, c = eval_res(p)
    lam = 1e-3
    fd = np.array([1e-3, 1e-5])
    for _ in range(int(iters)):
        J = np.zeros((len(r), 2), dtype=np.float64)
        for k in range(2):
            dp = np.zeros(2)
            dp[k] = fd[k]
            rk, _ = eval_res(p + dp)
            J[:, k] = (rk - r) / fd[k]
        JtJ = J.T @ J
        g = J.T @ r
        diag = np.maximum(np.diag(JtJ), 1e-8)
        accepted = False
        for _ in range(10):
            try:
                step = -np.linalg.solve(JtJ + lam * np.diag(diag), g)
            except np.linalg.LinAlgError:
                break
            p2 = p + step
            if p2[0] <= 10.0 or abs(p2[1]) > 1.0:
                lam = 4.0 * lam
                continue
            r2_v, c2 = eval_res(p2)
            if c2 < c:
                p, r, c = p2, r2_v, c2
                lam = max(lam * 0.3, 1e-10)
                accepted = True
                break
            lam = 4.0 * lam
        if not accepted or float(np.linalg.norm(step)) < 1e-7:
            break
    return float(p[0]), float(p[1]), float(c)


def self_calibrate_sequence(
    images: Sequence[Array],
    *,
    f_rel_grid: Sequence[float] = (0.45, 0.55, 0.65, 0.80, 1.0, 1.25),
    alt_iters: int = 3,
    seed: int = 0,
) -> Dict[str, Any]:
    """从无标定图像序列自动估计焦距 f 与一阶径向畸变 k1。"""
    if len(images) < 3:
        raise SelfCalibError("self_calibrate_sequence: 至少需要 3 帧图像")
    h, w = images[0].shape[:2]
    base = float(max(w, h))

    ft = build_feature_tracks(images[:3], window=2, min_track_len=3)
    tracks = ft["tracks"]
    tri_idx = [tid for tid, tr in enumerate(tracks) if 0 in tr and 1 in tr and 2 in tr]
    if len(tri_idx) < 12:
        return {"ok": False, "reason": "前三帧共同轨迹不足（%d < 12）" % len(tri_idx)}

    p0 = np.asarray([tracks[tid][0] for tid in tri_idx], dtype=np.float64)
    p1 = np.asarray([tracks[tid][1] for tid in tri_idx], dtype=np.float64)
    p2 = np.asarray([tracks[tid][2] for tid in tri_idx], dtype=np.float64)

    best_score: Optional[Tuple[float, float, Dict[str, Any]]] = None
    for f_rel in f_rel_grid:
        f_cand = float(f_rel) * base
        K_cand = T3.intrinsics(f_cand, w, h)
        init3 = joint_init_three_view(
            p0, p1, p2, K_cand, image_size=(w, h),
            pair_iters=1000, pair_rounds=1, pnp_iters=200, ba_iters=30, seed=seed,
        )
        if not init3.get("ok"):
            continue
        med = float(init3["reproj"]["reproj_median_px"])
        if best_score is None or med < best_score[0]:
            best_score = (med, f_cand, init3)

    if best_score is None:
        return {"ok": False, "reason": "所有候选焦距下三视图初始化均失败"}

    _med0, f_cur, init3 = best_score
    k1_cur = 0.0
    keep = np.asarray(init3["keep"], dtype=bool)
    p0k, p1k, p2k = p0[keep], p1[keep], p2[keep]
    n_k = len(p0k)

    # 构造初始 3D 点（用 BA 后的三台相机三角化）
    from .bundle import triangulate_dlt
    from .geometry import PinholeCamera
    K_cur = T3.intrinsics(f_cur, w, h)
    Rs = [np.eye(3), np.asarray(init3["R2"], float), np.asarray(init3["R3"], float)]
    ts = [np.zeros(3), np.asarray(init3["t2"], float), np.asarray(init3["t3"], float)]
    cams = [PinholeCamera(K=K_cur, R=R, t=t, image_size=(w, h)) for R, t in zip(Rs, ts)]

    Xs_list, obs_cam, obs_pt, obs_raw = [], [], [], []
    for j in range(n_k):
        X = triangulate_dlt(cams, [p0k[j], p1k[j], p2k[j]])
        if X is None or not np.isfinite(X).all():
            continue
        pi = len(Xs_list)
        Xs_list.append(X)
        for ci, uv in enumerate((p0k[j], p1k[j], p2k[j])):
            obs_cam.append(ci)
            obs_pt.append(pi)
            obs_raw.append(uv)
    if len(Xs_list) < 8:
        return {"ok": False, "reason": "自标定初始 3D 点不足"}

    Xs = np.asarray(Xs_list, dtype=np.float64)
    oc_arr = np.asarray(obs_cam, dtype=np.int64)
    op_arr = np.asarray(obs_pt, dtype=np.int64)
    oraw_arr = np.asarray(obs_raw, dtype=np.float64)

    final_rms = None
    for _ in range(int(alt_iters)):
        candidate_f, candidate_k1, _cost = _refine_fk1_gn(
            Rs, ts, Xs, oc_arr, op_arr, oraw_arr, float(w), float(h), f_cur, k1_cur
        )
        if not (math.isfinite(candidate_f) and candidate_f > 0 and math.isfinite(candidate_k1)):
            break
        candidate_K = T3.intrinsics(candidate_f, w, h)
        und_fn = make_radial_undistort(candidate_f, w / 2.0, h / 2.0, candidate_k1)
        uv_und = und_fn(oraw_arr)
        ba = sparse_bundle_adjust(candidate_K, Rs, ts, Xs, oc_arr, op_arr, uv_und, iters=25)
        if not ba.get("ok"):
            break
        candidate_rms = float(ba["rms_err_px"])
        if not math.isfinite(candidate_rms):
            break

        # 内参、外参和残差一起更新，避免返回来自不同迭代的结果。
        f_cur, k1_cur = candidate_f, candidate_k1
        Rs, ts, Xs = ba["Rs"], ba["ts"], ba["points_3d"]
        final_rms = candidate_rms

    if final_rms is None:
        return {"ok": False, "reason": "自标定未得到具有有限重投影误差的有效解"}
    und_final = make_radial_undistort(f_cur, w / 2.0, h / 2.0, k1_cur)
    return {
        "ok": True,
        "f_px": round(f_cur, 3),
        "f_rel": round(f_cur / base, 4),
        "k1": round(k1_cur, 5),
        "K": T3.intrinsics(f_cur, w, h),
        "undistort_fn": und_final,
        "rms_err_px": final_rms,
    }
