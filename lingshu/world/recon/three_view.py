# -*- coding: utf-8 -*-
"""three_view · 三视图焦距估计（旋转回路闭合）。

★ 为什么三视图能定焦距而两视图不能：
  两视图下，"方形像素 + 主点居中"只把焦距约束到一个区间（v0.17 实测：判据在真值处
  精确为 0，但一整片区间都近似为 0）。三视图多出一个**独立**约束：
      位姿必须满足旋转回路闭合   R₁₃ ≈ R₂₃ · R₁₂
  这个闭合条件**不参与任何单个 E 的估计**，是真正的第三方约束。
  对错误的焦距，三个两两分解出的旋转拼不回去 ⇒ 闭合误差变大。

★ 反自证设计：
  · 判据（闭合误差）与估计（各对 E）用不同数据、不同方程 —— 不是自己验证自己；
  · 同时做**打乱对照**：把某一对的匹配随机置换后，闭合误差在任何焦距下都应很大；
  · 合成数据上已知真值焦距，先验证"判据是否在真值处取极小"，再去碰真实图像。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .reconstruct.geometry import (DegenerateGeometry, decompose_essential,
                                   ransac_essential)

#: 标准 y-down 归一化像平面系 → 本包统一使用的 y-up 相机系（反射 D）
_D = np.diag([1.0, -1.0, 1.0])

Array = np.ndarray


class ThreeViewError(ValueError):
    """输入或参数非法。"""


def _rot_angle_deg(Ra: Array, Rb: Array) -> float:
    """两个旋转矩阵之间的夹角（度）。"""
    R = np.asarray(Ra, dtype=np.float64) @ np.asarray(Rb, dtype=np.float64).T
    c = (np.trace(R) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def intrinsics(f: float, w: float, h: float,
               principal_point: Optional[Sequence[float]] = None) -> Array:
    cx, cy = (w / 2.0, h / 2.0) if principal_point is None else principal_point
    return np.array([[f, 0.0, float(cx)],
                     [0.0, f, float(cy)],
                     [0.0, 0.0, 1.0]])


def pose_candidates(E: Array) -> List[Tuple[Array, Array]]:
    """本质矩阵 → **全部 4 个**合法位姿候选（已在 y-up 相机系下）。

    ★ 为什么不能只留一个：位姿分解有**四重歧义**（两个 R 各配 ±t），
      单靠"正深度点数最多"在**短基线**时会选错（实测真实三视图闭合误差恒为 ~180°，
      正是选错分支的签名）。本函数把四个候选都交出去，让上层用
      **更硬的约束**（三视图旋转回路闭合）来选。
    """
    Em = np.asarray(E, dtype=np.float64)
    out: List[Tuple[Array, Array]] = []
    for R, t in decompose_essential(Em):
        # 与 geometry.ransac_essential 的换算保持一致
        out.append((_D @ np.asarray(R, float) @ _D, _D @ np.asarray(t, float)))
    if len(out) != 4:
        raise ThreeViewError("pose_candidates: 期望 4 个候选，得到 %d" % len(out))
    return out


def joint_disambiguate(Es: Dict[str, Array]) -> Dict[str, Any]:
    """对三对本质矩阵做**联合**四重歧义消解：挑使旋转回路闭合最好的组合。

    组合数 4³=64，全部枚举即可。返回
    {ok, error_deg, choice: {12:i,23:j,13:k}, R12,R23,R13}。
    """
    missing = [k for k in ("12", "23", "13") if k not in Es]
    if missing:
        raise ThreeViewError("joint_disambiguate: 缺少配对 %r" % (missing,))
    cand = {k: pose_candidates(Es[k]) for k in ("12", "23", "13")}
    best: Optional[Dict[str, Any]] = None
    for i, (R12, _t12) in enumerate(cand["12"]):
        for j, (R23, _t23) in enumerate(cand["23"]):
            R_pred = R23 @ R12
            for k, (R13, _t13) in enumerate(cand["13"]):
                err = _rot_angle_deg(R13, R_pred)
                if best is None or err < best["error_deg"]:
                    best = {"ok": True, "error_deg": round(err, 6),
                            "choice": {"12": i, "23": j, "13": k},
                            "R12": R12, "R23": R23, "R13": R13,
                            "t12": _t12, "t23": _t23, "t13": _t13}
    return best if best is not None else {"ok": False, "reason": "无候选组合"}


def translation_consistency(R12: Array, t12: Array, R23: Array, t23: Array,
                             t13: Array) -> Dict[str, Any]:
    """平移一致性残差（**尺度无关**，旋转闭合之外的第二个独立约束）。

    三视图的位姿必须满足（各 t 只知方向，尺度自由）：
        X2 = R12·X1 + t12,  X3 = R23·X2 + t23,  X3 = R13·X1 + t13
     ⇒  t13 ∝ R23·t12 + t23   （各自的未知尺度不同）

    等价于：**三个基线方向共面**。设 a = t12/|t12|, b = t23/|t23|, c = t13/|t13|，
    则 c 必须落在 (R23·a) 与 b 张成的平面内。残差取 c 到该平面的距离（0–1）。

    ★ 为什么这个约束比旋转闭合更"值钱"：
      旋转 R 只间接依赖焦距（通过 E 分解），而平移 t 的方向直接由 E 的非零空间
      与相机内参共同决定，对焦距变化更敏感。
    """
    a = np.asarray(t12, float); b = np.asarray(t23, float); c = np.asarray(t13, float)
    for nm, v in (("t12", a), ("t23", b), ("t13", c)):
        if not np.isfinite(v).all() or np.linalg.norm(v) < 1e-12:
            return {"ok": False, "reason": "%s 退化（零向量或非有限）" % nm}
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = c / np.linalg.norm(c)
    a_rot = np.asarray(R23, float) @ a
    n = np.cross(a_rot, b)
    nn = float(np.linalg.norm(n))
    if nn < 1e-9:
        # 两个基线方向平行 ⇒ 平面不确定，本约束无定义（真退化，不是误差为 0）
        return {"ok": False, "reason": "两基线方向平行，平面无法确定"}
    return {"ok": True, "residual": round(abs(float(np.dot(c, n))) / nn, 6)}


def loop_closure_error(pairs: Dict[str, Tuple[Array, Array]], f: float,
                       w: float, h: float, *, threshold_px: float = 2.0,
                       iters: int = 1500, seed: int = 0) -> Dict[str, Any]:
    """给定焦距，算三视图的旋转回路闭合误差。

    `pairs` 需含键 "12"、"23"、"13"，各为 (pts_in_view_a, pts_in_view_b)。
    返回 {ok, error_deg, reason?}。
    """
    # ★ 先做参数校验：否则若第一个配对估计失败会**提前 return**，
    #   后面缺失的键永远轮不到检查（测试实测：缺 "23"/"13" 时没抛错）。
    missing = [k for k in ("12", "23", "13") if k not in pairs]
    if missing:
        raise ThreeViewError("loop_closure_error: 缺少配对 %r" % (missing,))
    K = intrinsics(f, w, h)
    Es: Dict[str, Array] = {}
    for key in ("12", "23", "13"):
        p1, p2 = pairs[key]
        try:
            e = ransac_essential(np.asarray(p1, float), np.asarray(p2, float), K,
                                 threshold_px=threshold_px, iters=iters, seed=seed)
        except (DegenerateGeometry, ValueError) as exc:
            return {"ok": False, "reason": "%s 对估计失败：%s" % (key, exc)}
        Es[key] = np.asarray(e["E"], dtype=np.float64)
    # ★ v0.19：不再各自按"正深度点数"独立选解，而是**三对联合**枚举 4³ 组合，
    #   取旋转回路闭合最好的那一组。短基线下单对的正深度判据区分不了四重歧义。
    jd = joint_disambiguate(Es)
    if not jd["ok"]:
        return {"ok": False, "reason": "四重歧义联合消解失败"}
    # 第二个独立约束：平移方向共面性（尺度无关）
    tc = translation_consistency(jd["R12"], jd["t12"], jd["R23"], jd["t23"], jd["t13"])
    return {"ok": True, "error_deg": round(float(jd["error_deg"]), 4),
            "choice": jd["choice"], "joint": True,
            "translation_residual": tc.get("residual"),
            "translation_ok": tc["ok"],
            "translation_reason": tc.get("reason")}


def _solve_relative_scale(t12: Array, t23: Array, R23: Array,
                          t13: Array) -> Optional[float]:
    """求 s 使 R23·t12 + s·t23 与 t13 方向最一致（最小化叉积模长）。

    ★ 为什么需要：三视图的平移各有**独立未知尺度**。固定 s12=1 后，
      必须解出 s23 才能把三台相机放进同一个坐标系去三角化。
      这是单目多视图的标准"尺度传递"步骤，不能省。
    """
    a = np.asarray(R23, float) @ np.asarray(t12, float)
    b = np.asarray(t23, float)
    c = np.asarray(t13, float)
    cn = c / max(np.linalg.norm(c), 1e-12)
    # |(a + s·b) × ĉ|² 对 s 是二次函数 ⇒ 闭式最小
    ab = float(np.dot(a, b))
    bb = float(np.dot(b, b))
    # 投影到与 ĉ 垂直的平面后再解一维最小二乘
    Pa = a - np.dot(a, cn) * cn
    Pb = b - np.dot(b, cn) * cn
    PbPb = float(np.dot(Pb, Pb))
    if PbPb < 1e-12:
        return None                                  # b 与 ĉ 平行 ⇒ 尺度不可定
    return float(-np.dot(Pa, Pb) / PbPb)


def three_view_reprojection(pairs: Dict[str, Tuple[Array, Array]], f: float,
                            w: float, h: float, *, threshold_px: float = 2.0,
                            iters: int = 1500, seed: int = 0,
                            max_points: int = 200) -> Dict[str, Any]:
    """三视图三角化 + **三视图重投影误差**（与焦距强耦合的判据）。

    与旋转回路闭合的区别：闭合只约束旋转；本判据把三台相机放进同一坐标系后
    **真正三角化**，误差同时依赖内参（K）、旋转、平移尺度 —— 对焦距更敏感。

    做法：
      1. 三对各自估 E（用 K(f)），联合四重歧义消解得 R12,R23,R13 与 t12,t23,t13；
      2. 固定 s12=1，解 s23 使平移闭合，得 t13 = R23·t12 + s23·t23；
      3. 相机 1 = (I,0)、相机 2 = (R12,t12)、相机 3 = (R13,t13)；
      4. 用同一组对应点（三视图都出现的）三角化，量重投影 RMS。
    """
    from .reconstruct.geometry import PinholeCamera, rays_from_camera, triangulate_rays
    missing = [k for k in ("12", "23", "13") if k not in pairs]
    if missing:
        raise ThreeViewError("three_view_reprojection: 缺少配对 %r" % (missing,))
    K = intrinsics(f, w, h)
    Es: Dict[str, Array] = {}
    for key in ("12", "23", "13"):
        p1, p2 = pairs[key]
        try:
            e = ransac_essential(np.asarray(p1, float), np.asarray(p2, float), K,
                                 threshold_px=threshold_px, iters=iters, seed=seed)
        except (DegenerateGeometry, ValueError) as exc:
            return {"ok": False, "reason": "%s 对估计失败：%s" % (key, exc)}
        Es[key] = np.asarray(e["E"], float)
    jd = joint_disambiguate(Es)
    if not jd["ok"]:
        return {"ok": False, "reason": "四重歧义联合消解失败"}
    R12, t12 = np.asarray(jd["R12"]), np.asarray(jd["t12"])
    R23, t23 = np.asarray(jd["R23"]), np.asarray(jd["t23"])
    R13, t13 = np.asarray(jd["R13"]), np.asarray(jd["t13"])
    s23 = _solve_relative_scale(t12, t23, R23, t13)
    if s23 is None:
        return {"ok": False, "reason": "相对尺度不可定（t23 与 t13 平行）"}
    t13c = R23 @ t12 + s23 * t23                   # 与相机 1 同尺度的 t13
    D = np.diag([1.0, -1.0, 1.0])                  # y-up 相机系（PinholeCamera 约定）
    cam1 = PinholeCamera(K=K, R=np.eye(3), t=np.zeros(3), image_size=(w, h))
    cam2 = PinholeCamera(K=K, R=R12, t=t12, image_size=(w, h))
    cam3 = PinholeCamera(K=K, R=R13, t=t13c, image_size=(w, h))
    # 找三视图都出现的对应点：用 12 与 13 的点集求交（按坐标近似匹配）
    p12a, p12b = [np.asarray(v, float) for v in pairs["12"]]
    p23a, p23b = [np.asarray(v, float) for v in pairs["23"]]
    p13a, p13b = [np.asarray(v, float) for v in pairs["13"]]
    errs: List[float] = []
    used = 0
    for i in range(min(len(p12a), max_points)):
        x1 = p12a[i]
        # 在配对 13 里找同一视图 1 的点（最近邻，容差 2 px）
        d13 = np.linalg.norm(p13a - x1, axis=1)
        j = int(np.argmin(d13))
        if d13[j] > 2.0:
            continue
        x3 = p13b[j]
        x2 = p12b[i]
        o1, d1 = rays_from_camera(cam1, x1)
        o2, d2 = rays_from_camera(cam2, x2)
        o3, d3 = rays_from_camera(cam3, x3)
        tri = triangulate_rays([o1, o2, o3], [d1, d2, d3])
        if tri is None:
            continue
        X = tri["point"]
        r1 = cam1.project(X); r2 = cam2.project(X); r3 = cam3.project(X)
        if r1 is None or r2 is None or r3 is None:
            continue
        e = max(float(np.hypot(r1[0] - x1[0], r1[1] - x1[1])),
                float(np.hypot(r2[0] - x2[0], r2[1] - x2[1])),
                float(np.hypot(r3[0] - x3[0], r3[1] - x3[1])))
        errs.append(e)
        used += 1
    if not errs:
        return {"ok": False, "reason": "没有三视图共同对应点（或三角化全部退化）"}
    return {"ok": True, "n_points": len(errs),
            "reproj_rms_px": round(float(np.sqrt(np.mean(np.square(errs)))), 4),
            "reproj_median_px": round(float(np.median(errs)), 4),
            "s23": round(float(s23), 6)}


def estimate_focal_by_loop_closure(pairs: Dict[str, Tuple[Array, Array]],
                                    w: float, h: float, *, f_min: float = 0.3,
                                    f_max: float = 6.0, n_grid: int = 24,
                                    threshold_px: float = 2.0,
                                    iters: int = 1500, seed: int = 0
                                    ) -> Dict[str, Any]:
    """扫描焦距，取闭合误差最小者。`f_min/f_max` 是相对 max(w,h) 的倍数。

    返回 {focal_px, focal_rel, curve, best_error_deg, reason}。
    """
    base = float(max(w, h))
    grid = np.exp(np.linspace(math.log(f_min * base), math.log(f_max * base),
                              int(n_grid)))
    curve: List[Dict[str, Any]] = []
    for f in grid:
        r = loop_closure_error(pairs, float(f), w, h, threshold_px=threshold_px,
                               iters=iters, seed=seed)
        curve.append({"f": round(float(f), 2), "f_rel": round(float(f) / base, 4),
                      "ok": r["ok"], "error_deg": r.get("error_deg"),
                      "reason": r.get("reason")})
    good = [c for c in curve if c["ok"] and c["error_deg"] is not None]
    if not good:
        return {"focal_px": None, "focal_rel": None, "curve": curve,
                "best_error_deg": None,
                "reason": "所有焦距下都估不出位姿"}
    best = min(good, key=lambda c: c["error_deg"])
    return {"focal_px": best["f"], "focal_rel": best["f_rel"], "curve": curve,
            "best_error_deg": best["error_deg"],
            "n_ok": len(good), "reason": None}


def shuffled_pair(pairs: Dict[str, Tuple[Array, Array]], key: str,
                  seed: int = 999) -> Dict[str, Tuple[Array, Array]]:
    """打乱指定配对的 pts_b，作为闭合判据的对照。"""
    out = dict(pairs)
    p1, p2 = out[key]
    rng = np.random.default_rng(seed)
    out[key] = (np.asarray(p1, float), np.asarray(p2, float)[rng.permutation(len(p2))])
    return out
