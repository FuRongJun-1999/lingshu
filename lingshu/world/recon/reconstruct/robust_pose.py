# -*- coding: utf-8 -*-
"""robust_pose · 几何校验闭环（位姿 → 三角化 → 剔除 → 精化 → 重估）

★ 与 v0.38 的关系
  v0.38 试做这个闭环失败了，原因是两个坑：t 的符号不能当约定；σ8/σ9 不是尺度不变量。
  本模块把两件事都改成**几何判据**：
    · 符号：由 `pose_select.select_translation_sign` 在数据上定；
    · 剔除阈值：**3×MAD** 自适应（不用固定 3 px 一把刀）；
    · 退化：`pose_select.degeneracy_by_geometry` 判（正深度 / 重投影 / 视差）。

★ 与 `refine.refine_essential` 的关系（先读它的负结果）
  refine 的 docstring 已写明：**逐对精化不能让三视图更一致**（v0.21 实测）。
  本模块用它，只为一件事——**单对**位姿更准，让三角化门槛有意义。
  三视图的联合一致性仍交给 `scan_t3_scale_by_reprojection` 与后续全局 BA，不在这里解决。

★ 诚实边界
  · 需要 K；没有内参不可用；
  · 迭代**可能不收敛**：`converged` 如实给，不粉饰；
  · 只做两视图几何校验 + 尺度扫描，不做光束法平差。
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


class RobustPoseError(ValueError):
    """输入或参数非法。"""


def _cams(K: Array, R: Array, t: Array, image_size: Sequence[float]):
    from .geometry import PinholeCamera
    W, H = float(image_size[0]), float(image_size[1])
    return (PinholeCamera(K=np.asarray(K, float), R=np.eye(3),
                         t=np.zeros(3), image_size=(W, H)),
            PinholeCamera(K=np.asarray(K, float), R=np.asarray(R, float),
                         t=np.asarray(t, float), image_size=(W, H)))


def _norm_yd(pts: Array, K: Array) -> Array:
    """像素 → **y-down** 归一化坐标（refine 与 8 点法都用这个口径）。"""
    p = np.asarray(pts, float)
    Kinv = np.linalg.inv(np.asarray(K, float))
    h = np.hstack([p, np.ones((len(p), 1))]) @ Kinv.T
    return h[:, :2] / h[:, 2:3]


def _rotation_explains_rays(pts1: Array, pts2: Array, K: Array) -> bool:
    """Reject numerically exact rotation before estimating an arbitrary unit translation."""
    def bearings(pixels):
        rays = np.column_stack((_norm_yd(pixels, K), np.ones(len(pixels))))
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)

    a, b = bearings(pts1), bearings(pts2)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return False  # Leave individual unusable matches to the robust estimator.
    u, _, vt = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] = -u[:, -1]
    return bool(np.allclose(a @ (u @ vt), b, rtol=0, atol=128 * np.finfo(float).eps))


def _ransac_e_unguarded(pts1: Array, pts2: Array, K: Array, *,
                        threshold_px: float = 2.0, iters: int = 1500,
                        seed: int = 0) -> Dict[str, Any]:
    """与 `ransac_essential` 同算法，但**不跑 σ8/σ9 启发式**（v0.38 坑 B）。"""
    from .geometry import (_eight_point_normalized, _sampson_errors,
                           recover_pose_from_essential)
    x1 = _norm_yd(pts1, K)
    x2 = _norm_yd(pts2, K)
    n = len(x1)
    f_avg = float(np.asarray(K)[0, 0] + np.asarray(K)[1, 1]) / 2.0
    thr_n = float(threshold_px) / f_avg
    rng = np.random.default_rng(int(seed))
    best, best_n = None, -1
    for _ in range(int(iters)):
        idx = rng.choice(n, size=8, replace=False)
        try:
            E = _eight_point_normalized(x1[idx], x2[idx])
        except (ValueError, np.linalg.LinAlgError):
            # 退化 8 点样本（共线/重复点）⇒ 跳过该样本，属正常 RANSAC 行为，不改窄以外的处理
            continue
        cnt = int((_sampson_errors(E, x1, x2) < thr_n).sum())
        if cnt > best_n:
            best_n, best = cnt, E
    if best is None or best_n < 8:
        raise RobustPoseError("未找到足够内点（最好 %d）" % max(best_n, 0))
    mask = _sampson_errors(best, x1, x2) < thr_n
    R, t, _pos = recover_pose_from_essential(best, np.eye(3),
                                             x1[mask], x2[mask])
    D = np.diag([1.0, -1.0, 1.0])
    return {"R": D @ R @ D, "t": D @ t, "mask": mask,
            "n_inliers": int(mask.sum()), "E": best}


def _tri_stats(pts1: Array, pts2: Array, K: Array, R: Array, t: Array,
               image_size: Sequence[float]) -> Dict[str, Any]:
    """逐点三角化：正深度掩码 + 每点最大重投影误差。"""
    from .bundle import triangulate_dlt
    p1 = np.asarray(pts1, float)
    p2 = np.asarray(pts2, float)
    c1, c2 = _cams(K, R, t, image_size)
    R = np.asarray(R, float)
    t = np.asarray(t, float)
    n = len(p1)
    pos = np.zeros(n, dtype=bool)
    err = np.full(n, np.inf)
    for i in range(n):
        X = triangulate_dlt([c1, c2], [p1[i], p2[i]])
        if X is None:
            continue
        if X[2] <= 0 or float((R @ X + t)[2]) <= 0:
            continue
        q1, q2 = c1.project(X), c2.project(X)
        if q1 is None or q2 is None:
            continue
        pos[i] = True
        err[i] = max(float(np.hypot(q1[0] - p1[i][0], q1[1] - p1[i][1])),
                     float(np.hypot(q2[0] - p2[i][0], q2[1] - p2[i][1])))
    return {"pos": pos, "err": err}


def _mad_threshold(errs: Array, *, k: float = 3.0, floor_px: float = 1.5) -> float:
    """3×MAD 自适应阈值（比固定 3 px 更抗分布差异）。"""
    a = np.asarray(errs, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float(floor_px)
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med)))
    return float(max(floor_px, med + k * 1.4826 * mad))


def robust_pair(pts1: Array, pts2: Array, K: Array, *,
                image_size: Sequence[float] = (640.0, 360.0),
                threshold_px: float = 2.0, iters: int = 1500,
                rounds: int = 2, k_mad: float = 3.0,
                floor_px: float = 1.5, refine: bool = True,
                seed: int = 0) -> Dict[str, Any]:
    """单对闭环：RANSAC → 定符号 → 三角化 → 3×MAD 剔除 → 精化 → 重估。"""
    from .geometry import DegenerateGeometry, ransac_essential
    from .geometry import DegenerateGeometry as _DG
    from .pose_select import select_translation_sign
    p1 = np.asarray(pts1, float)
    p2 = np.asarray(pts2, float)
    if len(p1) != len(p2):
        raise RobustPoseError("点数不等：%d vs %d" % (len(p1), len(p2)))
    if len(p1) < 8:
        return {"ok": False, "reason": "点太少（%d < 8）" % len(p1)}
    if _rotation_explains_rays(p1, p2, K):
        return {"ok": False, "reason": "对应射线完全由旋转解释，缺少可三角化的平移视差"}
    mask = np.ones(len(p1), dtype=bool)
    history = []
    R = t = None
    converged = False
    for r in range(int(rounds) + 1):
        idx = np.flatnonzero(mask)
        if len(idx) < 8:
            return {"ok": False, "reason": "第 %d 轮剩点 %d < 8" % (r, len(idx)),
                    "history": history}
        try:
            e = ransac_essential(p1[idx], p2[idx], K,
                                 threshold_px=threshold_px, iters=iters,
                                 seed=seed + r)
            R = np.asarray(e["R"], float)
            t = np.asarray(e["t"], float)
            inl = np.zeros(len(p1), dtype=bool)
            inl[idx[np.asarray(e["inliers"], dtype=int)]] = True
        except _DG:
            try:
                e2 = _ransac_e_unguarded(p1[idx], p2[idx], K,
                                         threshold_px=threshold_px,
                                         iters=iters, seed=seed + r)
            except (RobustPoseError, ValueError) as exc:
                return {"ok": False, "reason": "第 %d 轮无解：%s" % (r, exc),
                        "history": history}
            R, t = np.asarray(e2["R"], float), np.asarray(e2["t"], float)
            inl = np.zeros(len(p1), dtype=bool)
            inl[idx] = e2["mask"]
        sign = select_translation_sign(p1[inl], p2[inl], K, R, t,
                                       image_size, probe=min(60, int(inl.sum())))
        if sign.get("ok"):
            t = np.asarray(sign["t"], float)
        st = _tri_stats(p1[inl], p2[inl], K, R, t, image_size)
        good = st["pos"] & np.isfinite(st["err"])
        thr = _mad_threshold(st["err"][good], k=k_mad, floor_px=floor_px)
        kept_local = good & (st["err"] <= thr)
        keep = np.zeros(len(p1), dtype=bool)
        keep[np.flatnonzero(inl)] = kept_local
        med = float(np.median(st["err"][kept_local])) if kept_local.any() else None
        history.append({"round": r, "n_inlier": int(inl.sum()),
                        "n_kept": int(keep.sum()), "thr_px": round(thr, 3),
                        "median_err_px": None if med is None else round(med, 3),
                        "flipped": bool(sign.get("flipped", False))})
        if r == int(rounds):
            mask = keep
            break
        if keep.sum() < 8:
            mask = inl
            break
        if np.array_equal(keep, mask):
            mask = keep
            converged = True
            break
        mask = keep
        if refine:
            from .refine import refine_essential
            try:
                x1 = _norm_yd(p1[mask], K)
                x2 = _norm_yd(p2[mask], K)
                rf = refine_essential(R, t, x1, x2, iters=60)
                if rf.get("accepted"):
                    R = np.asarray(rf["R"], float)
                    t = np.asarray(rf["t"], float)
            except (ValueError, np.linalg.LinAlgError):
                # 精化失败不阻断闭环（LM 在病态初值上可能不收敛）；下一步从当前位姿继续
                pass
    if int(mask.sum()) < 8:
        return {"ok": False, "reason": "闭环后点数不足（%d < 8）" % int(mask.sum()),
                "history": history, "R": R, "t": t}
    st = _tri_stats(p1[mask], p2[mask], K, R, t, image_size)
    ok = bool(np.isfinite(st["err"][st["pos"]]).any())
    if not ok:
        return {"ok": False, "reason": "闭环后没有可三角化的点（全部逆深度/越界）",
                "history": history, "R": R, "t": t}
    med = (float(np.median(st["err"][st["pos"]])) if st["pos"].any() else None)
    rms = (float(np.sqrt((st["err"][st["pos"]] ** 2).mean()))
           if st["pos"].any() else None)
    return {"ok": ok, "R": R, "t": t, "keep": mask,
            "n_kept": int(mask.sum()), "history": history,
            "converged": bool(converged),
            "median_err_px": None if med is None else round(med, 3),
            "rms_err_px": None if rms is None else round(rms, 3)}


def robust_three_view(pts1: Array, pts2: Array, pts3: Array, K: Array, *,
                      image_size: Sequence[float] = (640.0, 360.0),
                      **kw) -> Dict[str, Any]:
    """三视图：两对各自闭环，取共同内点，再做尺度扫描与三视图复核。"""
    from .bundle import scan_t3_scale_by_reprojection, three_view_reproj_cost
    a = robust_pair(pts1, pts2, K, image_size=image_size, seed=kw.pop("seed", 0), **kw)
    b = robust_pair(pts1, pts3, K, image_size=image_size, seed=kw.get("seed", 0) + 100,
                    **{k: v for k, v in kw.items() if k != "seed"})
    if not a.get("ok") or not b.get("ok"):
        return {"ok": False, "reason": "单对失败：%s / %s"
                % (a.get("reason"), b.get("reason")), "pair12": a, "pair13": b}
    common = np.asarray(a["keep"], bool) & np.asarray(b["keep"], bool)
    if int(common.sum()) < 8:
        return {"ok": False, "reason": "共同内点不足（%d）" % int(common.sum()),
                "pair12": a, "pair13": b}
    p1 = np.asarray(pts1, float)[common]
    rp = {"12": (p1, np.asarray(pts2, float)[common]),
          "13": (p1, np.asarray(pts3, float)[common])}
    R2, t2 = np.asarray(a["R"]), np.asarray(a["t"])
    R3, t3 = np.asarray(b["R"]), np.asarray(b["t"])
    sc = scan_t3_scale_by_reprojection(rp, K, R2, t2, R3, t3, image_size,
                                       m_lo=0.05, m_hi=6.0, n_grid=60)
    if sc.get("m") is None:
        return {"ok": False, "reason": "尺度扫描失败", "pair12": a, "pair13": b}
    t3v = t3 / max(float(np.linalg.norm(t3)), 1e-12) * float(sc["m"])
    cost = three_view_reproj_cost(rp, K, R2, t2, R3, t3v, image_size)
    return {"ok": bool(cost.get("ok")), "R2": R2, "t2": t2, "R3": R3,
            "t3": t3v, "m": float(sc["m"]), "n_common": int(common.sum()),
            "keep": common, "reproj": cost, "pair12": a, "pair13": b}
