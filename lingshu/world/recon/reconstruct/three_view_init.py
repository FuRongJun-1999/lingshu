# -*- coding: utf-8 -*-
"""three_view_init · 三视图一次性联合初始化（旋转先验 PnP + Gauss-Newton BA）

★ 为什么需要本模块（v0.40 → v0.41）
  v0.40 发现：把两对独立估计的位姿 (12, 13) 各自闭环后直接做联合 BA，
  误差会卡在 7 px / 1.2° —— 因为 pair 13 在大基线下旋转误差常达 3–4°，
  BA 只能在两个互不自洽的位姿之间做折中。

★ 本模块的做法（三视图自洽初始化）
  1. 对 (12, 23, 13) 三对分别做 `robust_pair`，选出几何质量最好的基准对；
  2. 在基准对确立的坐标系与尺度下三角化健康 3D 点；
  3. 收集第三视角的**旋转先验候选**（含闭合链传递 R23·R12 等），用 2 点 RANSAC
     线性求解平移 t（比 6 点 DLT 抗外点与共面强一个量级），随后 6-DoF Gauss-Newton
     LM 精化重投影 + 3×MAD 筛选紧凑内点；
  4. 统一变换回视图 1 原点 (I, 0) 且固定 gauge |t2| ≡ 1；
  5. 调用修复后的 `joint_reproj_ba`（y-up + JᵀJ 曲率）做联合精化。

★ 诚实边界
  · 需要已知内参 K；无 K 时不可用；
  · 在纹理面过少（如 24 散点面中某些视角几何退化）时如实返回 ok=False。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .bundle import three_view_reproj_cost, triangulate_dlt
from .geometry import PinholeCamera
from .joint_ba import joint_reproj_ba, rodrigues
from .robust_pose import robust_pair

Array = np.ndarray


class ThreeViewInitError(ValueError):
    """输入或参数非法。"""


def _rot_angle_deg(Ra: Array, Rb: Array) -> float:
    R = np.asarray(Ra, float) @ np.asarray(Rb, float).T
    c = (float(np.trace(R)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def solve_translation_from_rotation(Xw: Array, xn: Array, yn: Array, R: Array) -> Array:
    """已知旋转 R，线性最小二乘求解平移 t（最少 2 个 3D-2D 点，y-up 归一化坐标）。"""
    Xw = np.asarray(Xw, float)
    xn = np.asarray(xn, float)
    yn = np.asarray(yn, float)
    RX = (np.asarray(R, float) @ Xw.T).T
    n = len(Xw)
    A = np.zeros((2 * n, 3), dtype=np.float64)
    b = np.zeros(2 * n, dtype=np.float64)
    A[0::2, 0] = 1.0
    A[0::2, 2] = -xn
    b[0::2] = xn * RX[:, 2] - RX[:, 0]
    A[1::2, 1] = 1.0
    A[1::2, 2] = -yn
    b[1::2] = yn * RX[:, 2] - RX[:, 1]
    t, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return t


def refine_pnp_gn(Xw: Array, uv: Array, K: Array, R0: Array, t0: Array, *,
                  huber_px: float = 3.0, iters: int = 30,
                  lam0: float = 1e-3, fd_step: float = 1e-6) -> Tuple[Array, Array]:
    """6-DoF Gauss-Newton LM（IRLS Huber），最小化 3D→2D 重投影误差（y-up）。"""
    Xw = np.asarray(Xw, float)
    uv = np.asarray(uv, float)
    K = np.asarray(K, float)
    R0 = np.asarray(R0, float).copy()
    t0 = np.asarray(t0, float).copy()
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    def eval_res(p: Array) -> Tuple[Optional[Array], float]:
        R = rodrigues(p[:3]) @ R0
        t = t0 + p[3:6]
        Xc = (R @ Xw.T + t[:, None]).T
        z = Xc[:, 2]
        ok = z > 1e-6
        if int(ok.sum()) < 4:
            return None, float("inf")
        zs = np.where(ok, z, 1.0)
        u = fx * Xc[:, 0] / zs + cx
        v = cy - fy * Xc[:, 1] / zs
        dx = np.where(ok, u - uv[:, 0], 0.0)
        dy = np.where(ok, v - uv[:, 1], 0.0)
        rn = np.hypot(dx, dy)
        w = np.where(
            ok,
            np.where(rn <= huber_px, 1.0, np.sqrt(huber_px / np.maximum(rn, 1e-12))),
            0.0,
        )
        ro = rn[ok]
        small = ro <= huber_px
        tot = float(np.sum(0.5 * ro[small] ** 2)) + float(
            np.sum(huber_px * (ro[~small] - 0.5 * huber_px))
        )
        return np.concatenate([w * dx, w * dy]), tot / float(ok.sum())

    p = np.zeros(6)
    r, c = eval_res(p)
    if r is None:
        return R0, t0
    lam = float(lam0)
    for _ in range(int(iters)):
        J = np.zeros((len(r), 6), dtype=np.float64)
        ok_jac = True
        for k in range(6):
            dp = np.zeros(6)
            dp[k] = fd_step
            rk, _ = eval_res(p + dp)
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
        accepted = False
        step = np.zeros(6)
        for _ in range(12):
            try:
                step = -np.linalg.solve(JtJ + lam * np.diag(diag), g)
            except np.linalg.LinAlgError:
                break
            r2, c2 = eval_res(p + step)
            if r2 is not None and np.isfinite(c2) and c2 < c:
                p, r, c = p + step, r2, c2
                lam = max(lam * 0.3, 1e-12)
                accepted = True
                break
            lam = 4.0 * lam
        if not accepted or float(np.linalg.norm(step)) < 1e-9:
            break
    return rodrigues(p[:3]) @ R0, t0 + p[3:6]


def _project_errors(Xw: Array, uv: Array, K: Array, R: Array, t: Array) -> Tuple[Array, Array]:
    Xc = (np.asarray(R, float) @ Xw.T + np.asarray(t, float)[:, None]).T
    ok = Xc[:, 2] > 1e-4
    zs = np.where(ok, Xc[:, 2], 1.0)
    u = float(K[0, 0]) * Xc[:, 0] / zs + float(K[0, 2])
    v = float(K[1, 2]) - float(K[1, 1]) * Xc[:, 1] / zs
    err = np.where(ok, np.hypot(u - uv[:, 0], v - uv[:, 1]), np.inf)
    return ok, err


def pnp_ransac_with_rotations(Xw: Array, uv: Array, K: Array,
                              R_cands: Sequence[Array], *,
                              coarse_thresh_px: float = 12.0,
                              tight_thresh_px: float = 3.0,
                              iters: int = 300, seed: int = 0) -> Dict[str, Any]:
    """用旋转先验候选做 2 点 RANSAC PnP + 6-DoF GN 精化 + 紧凑内点筛选。"""
    Xw = np.asarray(Xw, float)
    uv = np.asarray(uv, float)
    K = np.asarray(K, float)
    n = len(Xw)
    if n < 6:
        return {"ok": False, "reason": "3D 点太少（%d < 6）" % n}
    xn = (uv[:, 0] - float(K[0, 2])) / float(K[0, 0])
    yn = (float(K[1, 2]) - uv[:, 1]) / float(K[1, 1])
    rng = np.random.default_rng(int(seed))

    best_score: Optional[Tuple[int, float]] = None
    best_inl: Optional[Array] = None
    best_R: Optional[Array] = None

    for R_cand in R_cands:
        Rc = np.asarray(R_cand, float)
        for _ in range(int(iters)):
            idx = rng.choice(n, size=2, replace=False)
            t_c = solve_translation_from_rotation(Xw[idx], xn[idx], yn[idx], Rc)
            if not np.isfinite(t_c).all():
                continue
            ok, err = _project_errors(Xw, uv, K, Rc, t_c)
            inl = ok & (err < coarse_thresh_px)
            cnt = int(inl.sum())
            if cnt < 4:
                continue
            med = float(np.median(err[inl]))
            score = (cnt, -med)
            if best_score is None or score > best_score:
                best_score = score
                best_inl = inl
                best_R = Rc

    if best_inl is None or best_R is None or int(best_inl.sum()) < 6:
        return {"ok": False, "reason": "2 点 PnP RANSAC 内点不足"}

    t0 = solve_translation_from_rotation(Xw[best_inl], xn[best_inl], yn[best_inl], best_R)
    R1, t1 = refine_pnp_gn(Xw[best_inl], uv[best_inl], K, best_R, t0,
                           huber_px=4.0, iters=30)

    ok2, err2 = _project_errors(Xw, uv, K, R1, t1)
    good_errs = err2[ok2 & np.isfinite(err2)]
    if good_errs.size < 6:
        return {"ok": False, "reason": "PnP 精化后正深度点不足"}
    med2 = float(np.median(good_errs))
    mad2 = float(np.median(np.abs(good_errs - med2)))
    thr = max(float(tight_thresh_px), med2 + 3.0 * 1.4826 * mad2)
    thr = min(thr, float(tight_thresh_px) * 2.0)
    tight = ok2 & (err2 <= thr)
    if int(tight.sum()) < 8:
        tight = ok2 & (err2 <= max(float(tight_thresh_px) * 2.0, med2 * 2.0))
    if int(tight.sum()) < 8:
        return {"ok": False, "reason": "PnP 紧凑内点不足（%d < 8）" % int(tight.sum())}

    R2, t2 = refine_pnp_gn(Xw[tight], uv[tight], K, R1, t1, huber_px=2.0, iters=30)
    return {"ok": True, "R": R2, "t": t2, "inliers": tight, "n_inliers": int(tight.sum())}


def _pair_score(res: Dict[str, Any]) -> Tuple[int, float]:
    if not res.get("ok"):
        return (-1, -1e9)
    med = res.get("median_err_px")
    return (int(res.get("n_kept", 0)), -(float(med) if med is not None else 1e6))


def _rebase_to_view1(R_list: List[Array], t_list: List[Array]
                     ) -> Optional[Tuple[Array, Array, Array, Array]]:
    """将任意基准相机系下的三台外参 (R_k, t_k) 统一变回视图 1 原点且 |t2|≡1。"""
    R1, t1 = R_list[0], t_list[0]
    R2 = R_list[1] @ R1.T
    t2 = t_list[1] - R2 @ t1
    R3 = R_list[2] @ R1.T
    t3 = t_list[2] - R3 @ t1
    n2 = float(np.linalg.norm(t2))
    if n2 < 1e-9 or not np.isfinite(n2):
        return None
    return R2, t2 / n2, R3, t3 / n2


def joint_init_three_view(pts1: Array, pts2: Array, pts3: Array, K: Array, *,
                          image_size: Sequence[float] = (640.0, 360.0),
                          pair_iters: int = 2000, pair_rounds: int = 2,
                          pnp_iters: int = 300, run_ba: bool = True,
                          ba_iters: int = 60, seed: int = 0) -> Dict[str, Any]:
    """三视图一次性联合初始化 + 可选 Gauss-Newton 联合 BA。"""
    p1 = np.asarray(pts1, float)
    p2 = np.asarray(pts2, float)
    p3 = np.asarray(pts3, float)
    n = len(p1)
    if not (len(p2) == len(p3) == n):
        raise ThreeViewInitError("三视图点数不等：%d/%d/%d" % (len(p1), len(p2), len(p3)))
    if n < 8:
        return {"ok": False, "reason": "三元组点数不足（%d < 8）" % n}

    K = np.asarray(K, float)
    p12 = robust_pair(p1, p2, K, image_size=image_size, iters=pair_iters,
                      rounds=pair_rounds, seed=seed)
    p23 = robust_pair(p2, p3, K, image_size=image_size, iters=pair_iters,
                      rounds=pair_rounds, seed=seed + 50)
    p13 = robust_pair(p1, p3, K, image_size=image_size, iters=pair_iters,
                      rounds=pair_rounds, seed=seed + 100)

    loop_err_before: Optional[float] = None
    if p12.get("ok") and p23.get("ok") and p13.get("ok"):
        loop_err_before = round(
            _rot_angle_deg(np.asarray(p23["R"]) @ np.asarray(p12["R"]),
                           np.asarray(p13["R"])),
            4,
        )

    # 排序基准对候选：按几何得分排序；若 12 内点充足且误差低则优先尝试 12
    cands_base = [("12", p12), ("23", p23), ("13", p13)]
    ok_bases = sorted(
        [(tag, res) for tag, res in cands_base if res.get("ok")],
        key=lambda kv: _pair_score(kv[1]),
        reverse=True,
    )
    if not ok_bases:
        return {"ok": False, "reason": "三对两视图位姿估计全部失败",
                "pairs": {"12": p12, "23": p23, "13": p13}}
    if p12.get("ok") and int(p12.get("n_kept", 0)) >= 20:
        ok_bases = [("12", p12)] + [kv for kv in ok_bases if kv[0] != "12"]

    pts_map = [p1, p2, p3]
    idx_map = {"12": (0, 1, 2), "23": (1, 2, 0), "13": (0, 2, 1)}
    chosen: Optional[Tuple[str, Array, Array, Array, Array, Array]] = None
    last_reason = "无可用基准对"

    for base_tag, base_res in ok_bases:
        ia, ib, ic = idx_map[base_tag]
        Ra_b = np.asarray(base_res["R"], float)
        ta_b = np.asarray(base_res["t"], float)
        ca = PinholeCamera(K=K, R=np.eye(3), t=np.zeros(3),
                           image_size=(float(image_size[0]), float(image_size[1])))
        cb = PinholeCamera(K=K, R=Ra_b, t=ta_b,
                           image_size=(float(image_size[0]), float(image_size[1])))
        Xs_list: List[Array] = []
        valid_indices: List[int] = []
        for i in np.flatnonzero(np.asarray(base_res["keep"], bool)):
            X = triangulate_dlt([ca, cb], [pts_map[ia][i], pts_map[ib][i]])
            if X is not None and X[2] > 0.01 and float((Ra_b @ X + ta_b)[2]) > 0.01:
                Xs_list.append(X)
                valid_indices.append(int(i))
        if len(Xs_list) < 8:
            last_reason = "基准对 %s 三角化有效点不足（%d < 8）" % (base_tag, len(Xs_list))
            continue

        Xw = np.asarray(Xs_list, float)
        v_idx = np.asarray(valid_indices, dtype=int)
        uv_c = pts_map[ic][v_idx]

        R_cands: List[Array] = []
        if base_tag == "12":
            if p13.get("ok"):
                R_cands.append(np.asarray(p13["R"], float))
            if p23.get("ok"):
                R_cands.append(np.asarray(p23["R"], float) @ Ra_b)
        elif base_tag == "23":
            if p12.get("ok"):
                R_cands.append(np.asarray(p12["R"], float).T)
            if p13.get("ok"):
                R_cands.append(np.asarray(p13["R"], float).T @ Ra_b)
        else:
            if p12.get("ok"):
                R_cands.append(np.asarray(p12["R"], float))
            if p23.get("ok"):
                R_cands.append(np.asarray(p23["R"], float).T @ Ra_b)
        if not R_cands:
            R_cands.append(np.eye(3))

        pnp = pnp_ransac_with_rotations(Xw, uv_c, K, R_cands, iters=pnp_iters, seed=seed)
        if not pnp.get("ok"):
            last_reason = "PnP 初始化失败（%s）：%s" % (base_tag, pnp.get("reason"))
            continue

        R_list = [np.eye(3)] * 3
        t_list = [np.zeros(3)] * 3
        R_list[ia], t_list[ia] = np.eye(3), np.zeros(3)
        R_list[ib], t_list[ib] = Ra_b, ta_b
        R_list[ic], t_list[ic] = np.asarray(pnp["R"], float), np.asarray(pnp["t"], float)
        rebased = _rebase_to_view1(R_list, t_list)
        if rebased is None:
            last_reason = "重投影到视图 1 原点失败（t2 退化）"
            continue

        keep_mask = np.zeros(n, dtype=bool)
        keep_mask[v_idx[np.asarray(pnp["inliers"], bool)]] = True
        if int(keep_mask.sum()) < 8:
            last_reason = "联合内点不足（%d < 8）" % int(keep_mask.sum())
            continue
        R2, t2, R3, t3 = rebased
        chosen = (base_tag, R2, t2, R3, t3, keep_mask)
        break

    if chosen is None:
        return {"ok": False, "reason": last_reason, "loop_err_before_deg": loop_err_before}
    base_tag, R2, t2, R3, t3, keep_mask = chosen

    ba_res: Optional[Dict[str, Any]] = None
    if run_ba:
        ba_res = joint_reproj_ba(p1[keep_mask], p2[keep_mask], p3[keep_mask],
                                 K, R2, t2, R3, t3, iters=ba_iters)
        if ba_res.get("ok") and ba_res.get("accepted"):
            R2 = np.asarray(ba_res["R2"], float)
            t2 = np.asarray(ba_res["t2"], float)
            R3 = np.asarray(ba_res["R3"], float)
            t3 = np.asarray(ba_res["t3"], float)

    reproj = three_view_reproj_cost(
        {"12": (p1[keep_mask], p2[keep_mask]), "13": (p1[keep_mask], p3[keep_mask])},
        K, R2, t2, R3, t3, image_size,
    )
    return {
        "ok": bool(reproj.get("ok")),
        "R2": R2,
        "t2": t2,
        "R3": R3,
        "t3": t3,
        "base_pair": base_tag,
        "keep": keep_mask,
        "n_inliers": int(keep_mask.sum()),
        "reproj": reproj,
        "loop_err_before_deg": loop_err_before,
        "ba": ba_res,
        "pairs": {"12": p12, "23": p23, "13": p13},
    }
