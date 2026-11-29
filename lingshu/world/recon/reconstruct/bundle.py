# -*- coding: utf-8 -*-
"""bundle · 三视图全局捆绑平差（共享位姿参数）。

★ 为什么必须"全局"而不是"逐对精化"（v0.21 的负结果）：
  逐对独立最小二乘把每个 (R,t) 各自拉到**它自己那对的**代价最小处，
  这在单对意义上是进步（代价确实降了），但**移动了它们之间的相对关系**，
  于是三视图闭合约束被破坏。实测：真实 5 个焦距档里只有 1 档闭合误差变好，
  合成一个 0.032° 的好解被"精化"成 5.21°。

  本模块把三视图的位姿作为**共享参数**一起优化：
      · 相机 1 = 世界系（(I, 0)），是规范（gauge）
      · 相机 2 = (R2, t2)，|t2| ≡ 1（消除整体尺度自由度）
      · 相机 3 = (R3, t3)，t3 是**完整三维矢量**（方向 + 相对尺度）
      · 公共焦距 f（可选固定）
  参数共 3 + 2 + 3 + 3 (+1) = 11~12 维。
  配对 23 的相对位姿由共享参数**导出**：R32 = R3·R2ᵀ, t32 = t3 − R3·R2ᵀ·t2。
  ⇒ 闭合不再是"额外约束"，而是**结构性自动成立** —— 这才是正确的建模方式。

★ 反自证设计：
  · 优化在**训练内点**上做，评估在**留出对应点**上做（held-out Sampson）；
    只看训练代价会被"参数足够多"骗过去。
  · 合成场景有真值（位姿 + 焦距），先验证能否还原，再去碰真实图像。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .refine import RefineError, rodrigues, sampson_sq, tangent_basis, skew

Array = np.ndarray


class BundleError(ValueError):
    """输入或参数非法。"""


#: t2 切空间基准（由 bundle_adjust 在每次调用时设为初值 t2）
T2_REF: List[Array] = [np.array([0.0, 0.0, 1.0])]


def to_yd(R: Array, t: Array) -> Tuple[Array, Array]:
    """y-up 相机系 → **标准 y-down 归一化像平面系**（8 点法/分解用的那个系）。

    ★ 这是本模块最容易踩的坑，务必理解：
      · `K⁻¹[u,v,1]` 得到的是 **y 向下**的归一化坐标（因为 v 轴向下）；
      · 而 `ransac_essential` / `decompose_essential` 输出的 (R,t) 已被转换成
        **y 向上**的相机系（R_yup = D·R_yd·D, t_yup = D·t_yd，D = diag(1,−1,1)）。
      ⇒ 直接拿 y-up 的 (R,t) 去配 y-down 的归一化坐标算 Sampson，**差了半个反射**。
      症状：把**真值位姿**代入，平均 Sampson² 仍有 2.7e-04（≈11 px），本该为 0；
      优化器于是"降低代价但位姿越走越偏"。

    本函数把 (R,t) 换回 y-down，与 `_normalize` 的坐标口径对齐。
    """
    D = np.diag([1.0, -1.0, 1.0])
    return D @ np.asarray(R, float) @ D, D @ np.asarray(t, float)


def _normalize(pts: Array, K: Array) -> Array:
    Kinv = np.linalg.inv(K)
    p = np.asarray(pts, dtype=np.float64)
    h = np.hstack([p, np.ones((len(p), 1))]) @ Kinv.T
    return h[:, :2] / h[:, 2:3]


def normalize_pairs(pairs: Dict[str, Tuple[Array, Array]], K: Array,
                    indices: Optional[Dict[str, Array]] = None
                    ) -> Dict[str, Tuple[Array, Array]]:
    """把像素坐标对应点转成归一化像平面坐标（可只取给定下标）。"""
    out: Dict[str, Tuple[Array, Array]] = {}
    for key in ("12", "23", "13"):
        if key not in pairs:
            raise BundleError("normalize_pairs: 缺少配对 %r" % key)
        p1, p2 = pairs[key]
        p1 = np.asarray(p1, dtype=np.float64)
        p2 = np.asarray(p2, dtype=np.float64)
        if indices is not None and key in indices:
            idx = np.asarray(indices[key], dtype=int)
            p1, p2 = p1[idx], p2[idx]
        out[key] = (_normalize(p1, K), _normalize(p2, K))
    return out


def _poses_from_params(p: Array) -> Tuple[Array, Array, Array, Array]:
    """参数 → (R2, t2, R3, t3)。t2 固定单位长度（gauge）。"""
    w2 = np.asarray(p[0:3], dtype=np.float64)
    d2 = np.asarray(p[3:5], dtype=np.float64)
    w3 = np.asarray(p[5:8], dtype=np.float64)
    t3 = np.asarray(p[8:11], dtype=np.float64)
    R2 = rodrigues(w2)
    # t2 从参考方向 [0,0,-1]（前向）出发，在切空间里走 2 维
    # ★ 切空间基准必须是**初值 t2 本身**，不能固定成"前向"。
    #   真实场景的平移常是**侧向**的（几乎垂直于光轴），用前向作基准时
    #   初值根本表示不出来 —— 实测 t2 方向误差 42.8°，位姿误差 0.03°→4.2°。
    t_ref = np.asarray(T2_REF[0], dtype=np.float64)
    u, v = tangent_basis(t_ref)
    t2 = t_ref + float(d2[0]) * u + float(d2[1]) * v
    n2 = float(np.linalg.norm(t2))
    if n2 < 1e-12:
        raise BundleError("_poses_from_params: t2 退化")
    t2 = t2 / n2
    R3 = rodrigues(w3)
    return R2, t2, R3, t3


def _pair_poses(R2: Array, t2: Array, R3: Array, t3: Array
                 ) -> Dict[str, Tuple[Array, Array]]:
    """由共享参数导出三对的相对位姿（X_b = R_ab X_a + t_ab）。"""
    R32 = R3 @ R2.T
    t32 = t3 - R32 @ t2
    return {"12": (R2, t2), "13": (R3, t3), "23": (R32, t32)}


def _cost(p: Array, pairs_n: Dict[str, Tuple[Array, Array]],
          fix_f: bool, f: float) -> float:
    try:
        R2, t2, R3, t3 = _poses_from_params(p)
    except BundleError:
        return float("inf")
    rel = _pair_poses(R2, t2, R3, t3)
    total, n = 0.0, 0
    for key, (x1, x2) in pairs_n.items():
        R, t = rel[key]
        E = skew(t) @ R
        s = sampson_sq(E, x1, x2)
        if not np.isfinite(s).all():
            return float("inf")
        total += float(s.sum())
        n += len(s)
    if n == 0:
        return float("inf")
    out = total / n
    if not fix_f and len(p) > 11:
        # 焦距偏离参考值要给代价（弱先验，防止无约束漂移）
        out += 1e-6 * float((p[11] - f) ** 2)
    return float(out)


def _init_t3_scale_by_cost(pairs_n: Dict[str, Tuple[Array, Array]],
                           R2: Array, t2: Array, R3: Array,
                           t3_dir: Array, *, n_grid: int = 80
                           ) -> float:
    """用**直接扫代价**给 |t3| 定初值（比闭式近似可靠，且与目标函数自洽）。

    ★ 为什么不能靠猜：三视图的基线相对尺度是未知量。
      · 用单位幅度（|t3|=1）会落在错误盆地；
      · 用几何闭式近似算出来会差成 2 倍（实测），
        后果是优化器在错误初值上"代价降了、位姿更差"。
      所以直接对**真实代价函数**做一维扫描：代价关于 |t3| 是光滑的，扫描很便宜。
    """
    d3 = np.asarray(t3_dir, float)
    d3 = d3 / max(float(np.linalg.norm(d3)), 1e-12)
    R32 = np.asarray(R3, float) @ np.asarray(R2, float).T
    t2v = np.asarray(t2, float)
    R2m = np.asarray(R2, float)
    R3m = np.asarray(R3, float)

    def cost_of(m: float) -> float:
        t3v = d3 * m
        rel = {"12": (R2m, t2v), "13": (R3m, t3v),
               "23": (R32, t3v - R32 @ t2v)}
        tot, cnt = 0.0, 0
        for key, (x1, x2) in pairs_n.items():
            R, tt = to_yd(*rel[key])
            s = sampson_sq(skew(tt) @ R, x1, x2)
            if not np.isfinite(s).all():
                return float("inf")
            tot += float(s.sum())
            cnt += len(s)
        return tot / max(cnt, 1)

    grid = np.exp(np.linspace(math.log(0.02), math.log(20.0), int(n_grid)))
    vals = [cost_of(float(m)) for m in grid]
    i = int(np.argmin(vals))
    return float(grid[i])


def bundle_adjust(pairs_n: Dict[str, Tuple[Array, Array]], *,
                  R2: Array, t2: Array, R3: Array, t3: Array,
                  f: float, fix_f: bool = True,
                  iters: int = 120, lam0: float = 1e-2,
                  fd_abs: float = 1e-6, fd_rel: float = 1e-4,
                  cost_floor: float = 1e-20,
                  min_rel_improve: float = 1e-10
                  ) -> Dict[str, Any]:
    """三视图捆绑平差。`pairs_n` 必须是**归一化像平面坐标**。

    ★ 接口契约（务必先读）：
      · `t2` 与 `t3` 一律视为**方向**（内部会归一化）。
        相机 2 的基线长度固定为 1（规范 gauge）；`t3` 的**幅度由内部闭式解定初值**，
        再交给 LM 优化 —— 因为三视图的基线相对尺度是未知量，不能由调用方拍。
      · 若调用方硬塞一个带幅度的 t3，会被重标定（实测会给出真值的 2 倍，
        然后优化器在一个错误初值上"把代价降下来但位姿变差"）。

    返回 {R2,t2,R3,t3,f,cost_before,cost_after,iters_run,accepted}。
    """
    # 初始参数：ω 与 d2 都是**增量**，起点为 0
    t2n = np.asarray(t2, dtype=np.float64)
    t2n = t2n / max(float(np.linalg.norm(t2n)), 1e-12)
    T2_REF[0] = t2n.copy()                     # ★ 基准 = 初值 t2 本身，d2 起点为 0
    t3v = np.asarray(t3, float)
    t3v = t3v / max(float(np.linalg.norm(t3v)), 1e-12)     # ★ 契约：t3 只是方向
    # ★ 初始化 |t3|：直接用单位幅度会落在错误盆地（见 _init_t3_scale 文档）
    m3 = _init_t3_scale_by_cost(pairs_n, np.asarray(R2, float), t2n,
                                np.asarray(R3, float), t3v)
    t3v = t3v * m3
    p = np.concatenate([np.zeros(3), np.zeros(2), np.zeros(3), t3v])
    if not fix_f:
        p = np.concatenate([p, [float(f)]])
    # 外部 R2/R3 作为增量基准：参数里 ω 是增量，需叠加在外部 R 上
    R2_0 = np.asarray(R2, dtype=np.float64).copy()
    R3_0 = np.asarray(R3, dtype=np.float64).copy()

    def cost(pv: Array) -> float:
        P = pv.copy()
        try:
            R2i = rodrigues(P[0:3]) @ R2_0
            d = P[3:5]
            t_ref = np.asarray(T2_REF[0], dtype=np.float64)
            uu, vv = tangent_basis(t_ref)
            tt = t_ref + float(d[0]) * uu + float(d[1]) * vv
            nn = float(np.linalg.norm(tt))
            if nn < 1e-12:
                return float("inf")
            t2i = tt / nn
            R3i = rodrigues(P[5:8]) @ R3_0
            t3i = P[8:11]
        except (BundleError, RefineError):
            return float("inf")
        rel = _pair_poses(R2i, t2i, R3i, t3i)
        total, cnt = 0.0, 0
        for key, (x1, x2) in pairs_n.items():
            R, t = to_yd(*rel[key])          # ★ 换到 y-down，与 _normalize 对齐
            s = sampson_sq(skew(t) @ R, x1, x2)
            if not np.isfinite(s).all():
                return float("inf")
            total += float(s.sum())
            cnt += len(s)
        if cnt == 0:
            return float("inf")
        out = total / cnt
        if len(pv) > 11:
            # ★ 不对 f 加"锚回初值"的先验 —— 那会让"解出对的焦距"变成假象
            #   （实测曾出现 f 偏差 0.00%，实为初值就被钉在真值上）。
            #   只做**正性**惩罚，越界才罚。
            fv = float(pv[11])
            if fv <= 1.0:
                return float("inf")
            out += 0.0
        return float(out)

    c = cost(p)
    c0 = c
    lam = float(lam0)
    n_par = len(p)
    it = 0
    for it in range(1, int(iters) + 1):
        # ★ 数值雅可比必须用**中心差分 + 自适应步长**：
        #   固定前向差分 + fd_step=1e-7 在最优附近完全失效 ——
        #   精确对应时最优代价是 ~1e-33（机器精度），差分全是噪声，
        #   求出的"梯度"毫无意义，于是**在最优点上也会迈出 1.2° 的巨大一步**。
        #   实测症状：从真值出发迭代 1 轮，R2 就偏了 1.21°。
        base = max(float(fd_abs), float(fd_rel) * math.sqrt(max(c, 0.0)))
        J = np.zeros(n_par)
        for k in range(n_par):
            dp = np.zeros(n_par)
            dp[k] = base
            c_plus = cost(p + dp)
            c_minus = cost(p - dp)
            J[k] = (c_plus - c_minus) / (2.0 * base)
        if not np.isfinite(J).all() or float(np.dot(J, J)) < 1e-300:
            break
        if c < float(cost_floor):
            break                                    # 已达精度地板，无需再动
        H = np.outer(J, J) + lam * np.eye(n_par) * float(np.dot(J, J))
        try:
            step = -np.linalg.solve(H, J)
        except np.linalg.LinAlgError:
            break
        accepted = False
        for _ in range(18):
            c_new = cost(p + step)
            # ★ 只在有**实质改善**时接受，避免在机器精度附近瞎走
            if (np.isfinite(c_new)
                    and c_new < c - float(min_rel_improve) * max(abs(c), 1e-30)):
                p = p + step
                c = c_new
                lam = max(lam * 0.3, 1e-12)
                accepted = True
                break
            lam *= 10.0
            step = step * 0.5
        if not accepted:
            break
        if (c0 - c) <= 1e-15 * abs(c0):
            break

    R2f = rodrigues(p[0:3]) @ R2_0
    t_ref = np.asarray(T2_REF[0], dtype=np.float64)
    uu, vv = tangent_basis(t_ref)
    tt = t_ref + float(p[3]) * uu + float(p[4]) * vv
    t2f = tt / max(float(np.linalg.norm(tt)), 1e-12)
    R3f = rodrigues(p[5:8]) @ R3_0
    t3f = p[8:11]
    ff = float(p[11]) if len(p) > 11 else float(f)
    return {"R2": R2f, "t2": t2f, "R3": R3f, "t3": t3f, "f": ff,
            "cost_before": round(c0, 14) if np.isfinite(c0) else None,
            "cost_after": round(c, 14) if np.isfinite(c) else None,
            "iters_run": it, "accepted": bool(c < c0), "n_params": n_par}


def projection_matrix_up(cam: Any) -> Array:
    """与 `PinholeCamera.project` **口径一致**的 3x4 投影矩阵（y 向上）。

    ★ 又一个坐标系坑（本轮实测）：`PinholeCamera.P` 是 `K·[R|t]`，给出的是
      **y 向下**的 v = fy·y/z + cy；而 `project()` 返回的是 **y 向上**的
      v = cy − fy·y/z。二者不一致 —— 拿 `P` 做 DLT 三角化，再用 `project` 判残差，
      残差恒为几十像素（实测：真值位姿下 RMS 92.7 px，本该≈0）。

    正确做法：把 K 的 fy 取负再乘，得到 v = −fy·y/z + cy，与 `project` 同式。
    """
    K = np.asarray(cam.K, dtype=np.float64).copy()
    K[1, 1] = -K[1, 1]
    R = np.asarray(cam.R, dtype=np.float64)
    tv = np.asarray(cam.t, dtype=np.float64).reshape(3, 1)
    return K @ np.hstack([R, tv])


def triangulate_dlt(cameras: Sequence[Any], uvs: Sequence[Sequence[float]]
                    ) -> Optional[Array]:
    """多视图 DLT 三角化（各相机给一个像素）。退化返回 None。"""
    A = []
    for cam, uv in zip(cameras, uvs):
        P = projection_matrix_up(cam)
        u, v = float(uv[0]), float(uv[1])
        A.append(u * P[2, :] - P[0, :])
        A.append(v * P[2, :] - P[1, :])
    A = np.asarray(A, dtype=np.float64)
    try:
        _u, _s, vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return None
    X = vt[-1]
    if abs(X[3]) < 1e-12:
        return None
    return X[:3] / X[3]


def three_view_reproj_cost(pairs_pix: Dict[str, Tuple[Array, Array]], K: Array,
                           R2: Array, t2: Array, R3: Array, t3: Array,
                           image_size: Sequence[float]) -> Dict[str, Any]:
    """三视图三角化 + 重投影 RMS（**直接约束基线相对尺度**）。

    ★ 为什么需要它：Sampson 距离对每对的 E 都是**尺度无关**的，因此三对里只有
      "23 对"的平移方向间接约束 |t3|，非常弱 —— 实测噪声下 |t3| 会跑飞到 3.5 倍。
      三角化 + 重投影对 |t3| 是**直接**的：|t3| 错了，三个视角的射线就不交于一点。

    只用**三视图都出现**的对应点（视图 1 坐标做最近邻配对，容差 tol_px）。
    """
    from .geometry import PinholeCamera
    W, H = float(image_size[0]), float(image_size[1])
    R2 = np.asarray(R2, float); t2 = np.asarray(t2, float)
    R3 = np.asarray(R3, float); t3 = np.asarray(t3, float)
    cam1 = PinholeCamera(K=np.asarray(K, float), R=np.eye(3), t=np.zeros(3),
                         image_size=(W, H))
    cam2 = PinholeCamera(K=np.asarray(K, float), R=R2, t=t2, image_size=(W, H))
    cam3 = PinholeCamera(K=np.asarray(K, float), R=R3, t=t3, image_size=(W, H))
    p12a, p12b = [np.asarray(v, float) for v in pairs_pix["12"]]
    p13a, p13b = [np.asarray(v, float) for v in pairs_pix["13"]]
    errs: List[float] = []
    tol = 2.0
    for i in range(len(p12a)):
        x1 = p12a[i]
        d = np.linalg.norm(p13a - x1, axis=1)
        j = int(np.argmin(d))
        if d[j] > tol:
            continue
        X = triangulate_dlt([cam1, cam2, cam3], [x1, p12b[i], p13b[j]])
        if X is None:
            continue
        r1 = cam1.project(X); r2 = cam2.project(X); r3 = cam3.project(X)
        if r1 is None or r2 is None or r3 is None:
            continue
        errs.append(max(float(np.hypot(r1[0] - x1[0], r1[1] - x1[1])),
                        float(np.hypot(r2[0] - p12b[i][0], r2[1] - p12b[i][1])),
                        float(np.hypot(r3[0] - p13b[j][0], r3[1] - p13b[j][1]))))
    if not errs:
        return {"ok": False, "reason": "没有三视图共同点（容差 %.1f px 内）" % tol}
    a = np.asarray(errs, float)
    return {"ok": True, "n_points": int(len(a)),
            "reproj_rms_px": round(float(np.sqrt(np.mean(a ** 2))), 4),
            "reproj_median_px": round(float(np.median(a)), 4)}


def scan_t3_scale_by_reprojection(pairs_pix: Dict[str, Tuple[Array, Array]],
                                  K: Array, R2: Array, t2: Array, R3: Array,
                                  t3_dir: Array, image_size: Sequence[float], *,
                                  m_lo: float = 0.05, m_hi: float = 8.0,
                                  n_grid: int = 60
                                  ) -> Dict[str, Any]:
    """一维扫描 |t3|，取三视图重投影 RMS 最小者。

    返回 {m, reproj_rms_px, curve}。
    """
    d3 = np.asarray(t3_dir, float)
    d3 = d3 / max(float(np.linalg.norm(d3)), 1e-12)
    grid = np.exp(np.linspace(math.log(m_lo), math.log(m_hi), int(n_grid)))
    curve: List[Dict[str, Any]] = []
    for m in grid:
        r = three_view_reproj_cost(pairs_pix, K, R2, t2, R3, d3 * float(m),
                                   image_size)
        curve.append({"m": round(float(m), 6),
                      "ok": r["ok"],
                      "rms": r.get("reproj_rms_px")})
    good = [c for c in curve if c["ok"] and c["rms"] is not None]
    if not good:
        return {"m": None, "reproj_rms_px": None, "curve": curve,
                "reason": "所有 |t3| 下都没有有效三角化"}
    best = min(good, key=lambda c: c["rms"])
    return {"m": best["m"], "reproj_rms_px": best["rms"], "curve": curve,
            "n_ok": len(good)}


def heldout_sampson(pairs_n: Dict[str, Tuple[Array, Array]],
                    R2: Array, t2: Array, R3: Array, t3: Array) -> Dict[str, Any]:
    """在给定（留出）对应点上量 Sampson 残差（均值 + 中位，归一化坐标）。"""
    rel = _pair_poses(np.asarray(R2), np.asarray(t2), np.asarray(R3), np.asarray(t3))
    per: Dict[str, Any] = {}
    allsq: List[float] = []
    for key, (x1, x2) in pairs_n.items():
        if len(x1) == 0:
            per[key] = None
            continue
        R, t = to_yd(*rel[key])              # ★ 同 cost：y-down 口径
        s = sampson_sq(skew(t) @ R, x1, x2)
        allsq.extend(s.tolist())
        per[key] = {"mean_sq": round(float(s.mean()), 14),
                    "median_px_like": round(float(math.sqrt(max(float(np.median(s)), 0.0))), 10),
                    "n": int(len(s))}
    if not allsq:
        return {"ok": False, "reason": "留出集为空"}
    a = np.asarray(allsq, dtype=np.float64)
    return {"ok": True, "mean_sq": round(float(a.mean()), 14),
            "rms_norm": round(float(np.sqrt(max(a.mean(), 0.0))), 10),
            "per_pair": per}
