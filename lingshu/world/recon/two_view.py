# -*- coding: utf-8 -*-
"""two_view · 真实图像两视图分析（不需要内参的第一步）。

为什么从基础矩阵开始：
  真正判断"这些匹配对不对"只需**极几何一致性**，它不需要焦距、不需要尺度。
  基础矩阵 F 满足 x2ᵀ F x1 = 0，用归一化 8 点法 + RANSAC 就能估。
  若匹配里存在一个被 F 支持的大子集 ⇒ 匹配有结构；否则 ⇒ 匹配是噪声。

★ 关键设计：**打乱对照（null-hypothesis control）**
  把 pts2 随机打乱后重跑同一个 RANSAC。若真实匹配的内点数与打乱后**没有显著差别**，
  就说明"找到的 F"只是 RANSAC 在噪声里过拟合，不代表匹配有结构。
  这是本包反自证纪律在两视图问题上的落地：不能只看"RANSAC 返回了 E/F"就当成功。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


class TwoViewError(ValueError):
    """输入或参数非法。"""


def _to_finite_float_array(val: Any, label: str, caller: str) -> Array:
    """校验并转为非布尔、全有限值的 float64 ndarray。"""
    raw = np.asarray(val)
    if np.issubdtype(raw.dtype, np.bool_) or (
        raw.dtype == np.object_
        and any(isinstance(v, (bool, np.bool_)) for v in raw.flat)
    ):
        raise TwoViewError("%s: %s 不能为布尔值" % (caller, label))
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TwoViewError("%s: %s 无法转为数值数组: %s" % (caller, label, exc)) from exc
    if not np.isfinite(arr).all():
        raise TwoViewError("%s: %s 含非有限值（NaN/Inf）" % (caller, label))
    return arr


def _validate_points(pts: Any, min_n: int, caller: str) -> Array:
    """校验单组二维点集为非布尔有限值 (N, 2) 浮点数组且 N >= min_n。"""
    arr = _to_finite_float_array(pts, "点坐标", caller)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise TwoViewError("%s: 点集须为 (N, 2) 形状，得到 %s" % (caller, arr.shape))
    if len(arr) < min_n:
        raise TwoViewError("%s: 至少需要 %d 组点，得到 %d" % (caller, min_n, len(arr)))
    return arr


def _validate_point_pairs(pts1: Any, pts2: Any, min_n: int,
                          caller: str) -> Tuple[Array, Array]:
    """校验成对二维点集：均为 (N, 2) 非布尔有限浮点数组、等长且 N >= min_n。"""
    p1 = _validate_points(pts1, 0, caller)
    p2 = _validate_points(pts2, 0, caller)
    if len(p1) != len(p2):
        raise TwoViewError("%s: 两视图点数须相等，得到 %d/%d"
                           % (caller, len(p1), len(p2)))
    if len(p1) < min_n:
        raise TwoViewError("%s: 至少需要 %d 组点，得到 %d" % (caller, min_n, len(p1)))
    return p1, p2


def _validate_float(val: Any, name: str, caller: str, *,
                    min_val: Optional[float] = None,
                    max_val: Optional[float] = None,
                    min_inclusive: bool = False,
                    max_inclusive: bool = True) -> float:
    """校验有限浮点数参数及其边界（拒绝布尔值）。"""
    if isinstance(val, (bool, np.bool_)):
        raise TwoViewError("%s: %s 不能为布尔值" % (caller, name))
    try:
        v = float(val)
    except (TypeError, ValueError) as exc:
        raise TwoViewError("%s: %s 须为数值，得到 %r" % (caller, name, val)) from exc
    if not math.isfinite(v):
        raise TwoViewError("%s: %s 须为有限值，得到 %r" % (caller, name, val))
    if min_val is not None and (v < min_val if min_inclusive else v <= min_val):
        op = ">=" if min_inclusive else ">"
        raise TwoViewError("%s: %s 须 %s %g，得到 %r" % (caller, name, op, min_val, v))
    if max_val is not None and (v > max_val if max_inclusive else v >= max_val):
        op = "<=" if max_inclusive else "<"
        raise TwoViewError("%s: %s 须 %s %g，得到 %r" % (caller, name, op, max_val, v))
    return v


def _validate_pos_int(val: Any, name: str, caller: str) -> int:
    """校验非布尔正整数参数（>= 1）。"""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TwoViewError("%s: %s 须为整数，得到 %r" % (caller, name, val))
    iv = int(val)
    if iv < 1:
        raise TwoViewError("%s: %s 须 >= 1，得到 %d" % (caller, name, iv))
    return iv


def _hartley_normalize(pts: Array) -> Tuple[Array, Array]:
    """Hartley 归一化：平移到质心、缩放到平均距离 sqrt(2)。返回 (Tn, pts_n)。"""
    p = _validate_points(pts, 1, "_hartley_normalize")
    c = p.mean(axis=0)
    d = float(np.sqrt(((p - c) ** 2).sum(axis=1)).mean())
    if not math.isfinite(d) or d < 1e-12:
        raise TwoViewError("_hartley_normalize: 点集退化或非有限（平均距离 %r）" % (d,))
    s = math.sqrt(2.0) / d
    T = np.array([[s, 0.0, -s * c[0]],
                  [0.0, s, -s * c[1]],
                  [0.0, 0.0, 1.0]])
    ph = np.hstack([p, np.ones((len(p), 1))]) @ T.T
    return T, ph[:, :2] / ph[:, 2:3]


def eight_point_f(pts1: Array, pts2: Array) -> Array:
    """归一化 8 点法求基础矩阵 F（满足 x2ᵀ F x1 = 0）。"""
    p1, p2 = _validate_point_pairs(pts1, pts2, 8, "eight_point_f")
    T1, n1 = _hartley_normalize(p1)
    T2, n2 = _hartley_normalize(p2)
    x1, y1 = n1[:, 0], n1[:, 1]
    x2, y2 = n2[:, 0], n2[:, 1]
    A = np.column_stack([x2 * x1, x2 * y1, x2,
                          y2 * x1, y2 * y1, y2,
                          x1, y1, np.ones(len(x1))])
    _u, _s, vt = np.linalg.svd(A)
    F = vt[-1].reshape(3, 3)
    # 强制秩 2（基础矩阵必须秩 2）
    u2, s2, vt2 = np.linalg.svd(F)
    s2[-1] = 0.0
    F = u2 @ np.diag(s2) @ vt2
    F = T2.T @ F @ T1
    n = float(np.linalg.norm(F))
    if not math.isfinite(n) or n <= 1e-12:
        raise TwoViewError("eight_point_f: 估计得到退化基础矩阵（范数 %r）" % (n,))
    return F / n


def sampson_distance(F: Array, pts1: Array, pts2: Array) -> Array:
    """Sampson 距离（像素量纲的极几何误差）。"""
    F_arr = _to_finite_float_array(F, "基础矩阵 F", "sampson_distance")
    if F_arr.shape != (3, 3):
        raise TwoViewError("sampson_distance: 基础矩阵 F 须为 (3, 3) 形状，得到 %s"
                           % (F_arr.shape,))
    p1, p2 = _validate_point_pairs(pts1, pts2, 1, "sampson_distance")
    x1 = np.hstack([p1, np.ones((len(p1), 1))])
    x2 = np.hstack([p2, np.ones((len(p2), 1))])
    Fx1 = x1 @ F_arr.T
    Ftx2 = x2 @ F_arr
    num = np.abs((x2 * Fx1).sum(axis=1))
    den = np.sqrt(Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2
                  + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2)
    return num / np.maximum(den, 1e-12)


def ransac_fundamental(pts1: Array, pts2: Array, *, threshold_px: float = 2.0,
                       iters: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """RANSAC 估基础矩阵。返回 {F, inlier_mask, n_inliers, inlier_ratio, sampson_rms_px}。"""
    p1, p2 = _validate_point_pairs(pts1, pts2, 8, "ransac_fundamental")
    threshold_px = _validate_float(
        threshold_px, "threshold_px", "ransac_fundamental",
        min_val=0.0, min_inclusive=False)
    iters = _validate_pos_int(iters, "iters", "ransac_fundamental")
    n = len(p1)
    rng = np.random.default_rng(seed)
    best_mask, best_n = None, -1
    for _ in range(iters):
        idx = rng.choice(n, size=8, replace=False)
        try:
            F = eight_point_f(p1[idx], p2[idx])
        except (TwoViewError, np.linalg.LinAlgError):
            continue
        d = sampson_distance(F, p1, p2)
        mask = d < threshold_px
        cnt = int(mask.sum())
        if cnt > best_n:
            best_n, best_mask = cnt, mask
    if best_mask is None or best_n < 8:
        return {"F": None, "inlier_mask": np.zeros(n, dtype=bool),
                "n_inliers": 0, "inlier_ratio": 0.0,
                "sampson_rms_px": None, "reason": "无有效解"}
    # 用全部内点重估一次
    try:
        F = eight_point_f(p1[best_mask], p2[best_mask])
        d = sampson_distance(F, p1, p2)
        mask = d < threshold_px
        if int(mask.sum()) >= 8:
            F = eight_point_f(p1[mask], p2[mask])
            d = sampson_distance(F, p1, p2)
            mask = d < threshold_px
    except (TwoViewError, np.linalg.LinAlgError):
        return {"F": None, "inlier_mask": np.zeros(n, dtype=bool),
                "n_inliers": 0, "inlier_ratio": 0.0,
                "sampson_rms_px": None, "reason": "内点重估退化"}
    rms = float(np.sqrt((d[mask] ** 2).mean())) if mask.any() else None
    return {"F": F, "inlier_mask": mask, "n_inliers": int(mask.sum()),
            "inlier_ratio": round(float(mask.sum()) / n, 4),
            "sampson_rms_px": round(rms, 4) if rms is not None else None}


def null_control(pts1: Array, pts2: Array, *, threshold_px: float = 2.0,
                 iters: int = 2000, seed: int = 12345) -> Dict[str, Any]:
    """打乱对照：把 pts2 随机置换后重跑同一 RANSAC。

    ★ 这一步是必须的：RANSAC 在纯噪声上也能"找到"一个支持若干点的 F。
      只有"真实匹配的内点数显著高于打乱后"才说明匹配里有结构。
    """
    p1, p2 = _validate_point_pairs(pts1, pts2, 8, "null_control")
    threshold_px = _validate_float(
        threshold_px, "threshold_px", "null_control",
        min_val=0.0, min_inclusive=False)
    iters = _validate_pos_int(iters, "iters", "null_control")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(p2))
    return ransac_fundamental(p1, p2[perm], threshold_px=threshold_px,
                              iters=iters, seed=seed)


def estimate_focal_from_fundamental(*_args, **_kw):
    """【未实现】由基础矩阵自标定焦距 —— 三种公式都试过，**均失败**，故不提供。

    记录三次尝试（详见 世界模型_实做记录_v0.16.md）：

    1. `det(E) = 0`（E = KᵀFK, K = diag(f,f,1)）
       ⇒ **恒成立**：det(E) = f⁴·det(F)，而 F 在估计时已被强制秩 2 ⇒ det(F)=0。
         对任何 f 都满足，毫无信息量。实测 4 个合成场景全部报"退化为常数多项式"。

    2. `σ₁(f)² − σ₂(f)² = 0`，主点平移用 `Fn = Tᵀ F T`
       ⇒ 平移方向写反。拿**真值 F** 代入，g 在真焦距处仍远离 0（g(692.82)=940）。
         正确变换是 `F' = T⁻ᵀ F T⁻¹`。

    3. 修正平移后用 `σ₁² = σ₂²`
       ⇒ **数值上恒为 0**：主点偏移（u₀≈400, v₀≈300）相对 f 不算小，
         Fn 被 u₀·F·u₀ 量级的项主导，E 的奇异值在双精度下相等（g/σ² ~ 1e-33），
         约束退化，无法定位 f。

    结论：这条路需要更仔细的数值处理（如 H&Z 的显式三次方程、或先做 Hartley 式
    的"虚设主点"归一化），本次没有做到。**不提供未验证的实现**。

    真实图像的内参应来自：EXIF（本机样本没有）或标定板（@calibrate@ 模块已有）。
    """
    raise NotImplementedError(
        "estimate_focal_from_fundamental: 未实现（三种公式均验证失败，见 docstring）。"
        "真实图像请用 EXIF 或标定板获得内参。")


def _homography_ransac(pts1: Array, pts2: Array, *, threshold_px: float = 3.0,
                       iters: int = 800, seed: int = 0) -> Dict[str, Any]:
    """RANSAC 单应（4 点 DLT）。用来判"平面/纯旋转"退化。

    为什么单应能判退化：若两视图之间只差一个旋转（相机没平移）或场景是一个平面，
    则存在单应 H 使 x2 ~ H x1 对**全部**点成立 ⇒ 视差里没有三维信息 ⇒ 无法三角化。
    """
    from .calibrate import homography_dlt
    p1, p2 = _validate_point_pairs(pts1, pts2, 4, "_homography_ransac")
    threshold_px = _validate_float(
        threshold_px, "threshold_px", "_homography_ransac",
        min_val=0.0, min_inclusive=False)
    iters = _validate_pos_int(iters, "iters", "_homography_ransac")
    n = len(p1)
    rng = np.random.default_rng(seed)
    best_mask, best_n = None, -1
    for _ in range(iters):
        idx = rng.choice(n, size=4, replace=False)
        try:
            H = homography_dlt(p1[idx], p2[idx])
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not np.isfinite(H).all():
            continue
        proj = np.hstack([p1, np.ones((n, 1))]) @ H.T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = proj[:, :2] / proj[:, 2:3]
        d = np.linalg.norm(uv - p2, axis=1)
        d = np.where(np.isfinite(d), d, np.inf)
        mask = d < threshold_px
        cnt = int(mask.sum())
        if cnt > best_n:
            best_n, best_mask = cnt, mask
    if best_mask is None:
        return {"H": None, "inlier_mask": np.zeros(n, dtype=bool),
                "n_inliers": 0, "inlier_ratio": 0.0}
    try:
        H = homography_dlt(p1[best_mask], p2[best_mask])
    except (ValueError, np.linalg.LinAlgError):
        H = None
    return {"H": H, "inlier_mask": best_mask, "n_inliers": int(best_mask.sum()),
            "inlier_ratio": round(float(best_mask.sum()) / n, 4)}


def degeneracy_check(pts1: Array, pts2: Array, *, threshold_px: float = 3.0,
                     iters: int = 800, disparity_floor_px: float = 1.0,
                     homography_ratio: float = 0.85) -> Dict[str, Any]:
    """判定这两视图能否支撑三维重建（**「有结构」之外的第二个必要条件**）。

    两条退化：
      1. **零基线**：中位视差 ≈ 0 ⇒ 相机没动 / 场景无相对运动 ⇒ 没有立体视差；
      2. **平面或纯旋转**：绝大多数对应点被单一单应拟合 ⇒ 存在 H 使 x2 ~ H·x1
         ⇒ 视差里不含三维信息。
    任一成立 ⇒ 无法三角化。这不是实现缺陷，是几何本身没有信息。
    """
    p1, p2 = _validate_point_pairs(pts1, pts2, 4, "degeneracy_check")
    threshold_px = _validate_float(
        threshold_px, "threshold_px", "degeneracy_check",
        min_val=0.0, min_inclusive=False)
    iters = _validate_pos_int(iters, "iters", "degeneracy_check")
    disparity_floor_px = _validate_float(
        disparity_floor_px, "disparity_floor_px", "degeneracy_check",
        min_val=0.0, min_inclusive=True)
    homography_ratio = _validate_float(
        homography_ratio, "homography_ratio", "degeneracy_check",
        min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=True)
    disp = np.linalg.norm(p2 - p1, axis=1)
    if not np.isfinite(disp).all():
        raise TwoViewError("degeneracy_check: 视差计算溢出非有限值")
    med = float(np.median(disp))
    hom = _homography_ransac(p1, p2, threshold_px=threshold_px, iters=iters)
    zero_baseline = med < disparity_floor_px
    planar = hom["inlier_ratio"] >= homography_ratio
    return {
        "median_disparity_px": round(med, 4),
        "p90_disparity_px": round(float(np.percentile(disp, 90)), 4),
        "homography_inlier_ratio": hom["inlier_ratio"],
        "zero_baseline": zero_baseline,
        "planar_or_pure_rotation": planar,
        "triangulable": not (zero_baseline or planar),
        "reasons": ([r for r, on in (
            ("中位视差 %.2f px < %.2f ⇒ 零基线，无立体视差" % (med, disparity_floor_px),
             zero_baseline),
            ("单应内点率 %.2f ≥ %.2f ⇒ 平面或纯旋转，视差无三维信息"
             % (hom["inlier_ratio"], homography_ratio), planar)) if on]),
    }


def heldout_validate(pts1: Array, pts2: Array, *, train_frac: float = 0.7,
                     threshold_px: float = 2.0, iters: int = 1500,
                     seed: int = 0,
                     n_repeats: int = 5) -> Dict[str, Any]:
    """**留出集验证**极几何：在训练子集上估 F，在未参与估计的留出集上测。

    ★ 为什么需要：内点数、RANSAC 内点率这类指标都是**在用来拟合的同一批点上**量的，
      天然偏乐观。留出集验证回答的是另一个问题："这个极几何能不能解释**没见过的**对应点？"
      真实数据没有位姿真值，留出集泛化是少数可行的客观检验之一。

    做法：重复 n_repeats 次随机划分（train/held-out），每次
      · 在 train 上用 RANSAC 估 F
      · 统计 held-out 中 Sampson 距离 < threshold 的比例
      · 同时做**打乱对照**：held-out 的 pts2 随机置换后同法统计
    只有留出集命中率显著高于打乱后，才说明极几何是**可泛化**的。
    """
    p1, p2 = _validate_point_pairs(pts1, pts2, 0, "heldout_validate")
    train_frac = _validate_float(
        train_frac, "train_frac", "heldout_validate",
        min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=False)
    threshold_px = _validate_float(
        threshold_px, "threshold_px", "heldout_validate",
        min_val=0.0, min_inclusive=False)
    iters = _validate_pos_int(iters, "iters", "heldout_validate")
    n_repeats = _validate_pos_int(n_repeats, "n_repeats", "heldout_validate")
    n = len(p1)
    if n < 16:
        return {"ok": False, "reason": "对应点太少（%d < 16），无法划分训练/留出" % n}
    rng = np.random.default_rng(seed)
    rates, ctrl_rates = [], []
    for _ in range(n_repeats):
        idx = rng.permutation(n)
        n_tr = max(8, int(round(train_frac * n)))
        tr, te = idx[:n_tr], idx[n_tr:]
        if len(te) < 4:
            continue
        try:
            r = ransac_fundamental(p1[tr], p2[tr], threshold_px=threshold_px,
                                   iters=iters, seed=seed)
        except (TwoViewError, np.linalg.LinAlgError):
            continue
        if r["F"] is None:
            continue
        d = sampson_distance(r["F"], p1[te], p2[te])
        rates.append(float((d < threshold_px).mean()))
        perm = rng.permutation(len(te))
        dc = sampson_distance(r["F"], p1[te], p2[te][perm])
        ctrl_rates.append(float((dc < threshold_px).mean()))
    if not rates:
        return {"ok": False, "reason": "各次划分都没能估出 F"}
    held = float(np.mean(rates))
    ctrl = float(np.mean(ctrl_rates))
    return {"ok": True, "heldout_hit_rate": round(held, 4),
            "control_hit_rate": round(ctrl, 4),
            "excess": round(held - ctrl, 4),
            "n_repeats": len(rates),
            "generalizes": held > ctrl + 0.10}


def analyze_pair(pts1: Array, pts2: Array, *, threshold_px: float = 2.0,
                 iters: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """真实匹配的两视图结构判定 + 打乱对照。"""
    p1, p2 = _validate_point_pairs(pts1, pts2, 0, "analyze_pair")
    threshold_px = _validate_float(
        threshold_px, "threshold_px", "analyze_pair",
        min_val=0.0, min_inclusive=False)
    iters = _validate_pos_int(iters, "iters", "analyze_pair")
    if len(p1) < 8:
        return {"ok": False, "reason": "匹配数不足 8，无法估计极几何",
                "n_matches": len(p1)}
    real = ransac_fundamental(p1, p2, threshold_px=threshold_px, iters=iters,
                              seed=seed)
    ctrl = null_control(p1, p2, threshold_px=threshold_px, iters=iters)
    has_structure = real["n_inliers"] > max(8, 1.5 * ctrl["n_inliers"])
    # ★ 「有结构」只是**必要条件**。零基线 / 平面场景也能给出 100% 内点，
    #   但那样的视差里没有三维信息。必须再过一遍退化检查。
    degen = degeneracy_check(p1, p2)
    if not has_structure:
        verdict = "无结构（与打乱对照无显著差别）"
    elif not degen["triangulable"]:
        verdict = "有结构但退化（不能三角化）"
    else:
        verdict = "有结构且可三角化"
    return {
        "ok": has_structure,
        "n_matches": len(p1),
        "real": real,
        "control": ctrl,
        "degeneracy": degen,
        "excess_inliers": real["n_inliers"] - ctrl["n_inliers"],
        "verdict": verdict,
    }
