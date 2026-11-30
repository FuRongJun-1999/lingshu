# -*- coding: utf-8 -*-
"""calibrate_distortion · 径向畸变标定（W1-2b）。

为什么必须做：`calibrate.py` 只解 fx/fy/cx/cy（针孔）。真实镜头都有畸变，
广角尤其明显——用无畸变模型标定，边缘角点的重投影残差会到 10–50 px，
标定结果**在图像边缘不可用**。

模型（Brown–Conrady 径向两项，y 向上归一化坐标系）：
    xn = (u − cx)/fx,  yn = −(v − cy)/fy
    r² = xn² + yn²
    xd = xn·(1 + k1·r² + k2·r⁴),  yd = yn·(1 + k1·r² + k2·r⁴)
    u = fx·xd + cx,  v = cy − fy·yd

求解：两阶段
  1. 用 `calibrate.calibrate_from_chessboards` 得针孔初值（含各视图位姿）
  2. Levenberg–Marquardt 联合优化 (fx,fy,cx,cy,k1,k2) + 每视图 (rvec,tvec)

纯 numpy（带 2）。不引入 scipy —— LM 只有 30 行，且要能白箱审计。

诚实边界：
  · 只做**径向**两项；切向畸变（p1,p2）/鱼眼/卷帘不在本期
  · 需要足够覆盖画面边缘的角点；全在中心的棋盘**标不出**畸变（显式检测）
  · 参数可观性：k1 与焦距在中心区域强耦合，需边缘点解耦
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import calibrate as CAL
from . import contracts as C

Array = np.ndarray


class DistortionError(ValueError):
    """畸变标定失败（覆盖不足 / 不可观 / 发散）。"""


# --------------------------------------------------------------------------
# 畸变模型
# --------------------------------------------------------------------------


def distort_normalized(xn: Array, yn: Array, k1: float, k2: float) -> Tuple[Array, Array]:
    """归一化坐标 → 畸变后归一化坐标。"""
    r2 = xn * xn + yn * yn
    fac = 1.0 + k1 * r2 + k2 * r2 * r2
    return xn * fac, yn * fac


def project_distorted(p: Sequence[float], R: Array, t: Array,
                      fx: float, fy: float, cx: float, cy: float,
                      k1: float, k2: float) -> Optional[Tuple[float, float, float]]:
    """世界点 → 畸变像素（y 向上相机系）。"""
    Xc = R @ np.asarray(p, dtype=np.float64).reshape(3) + t.reshape(3)
    z = Xc[2]
    if z <= 1e-9:
        return None
    xn, yn = Xc[0] / z, Xc[1] / z
    xd, yd = distort_normalized(np.array([xn]), np.array([yn]), k1, k2)
    return (float(fx * xd[0] + cx), float(cy - fy * yd[0]), float(z))


def _rodrigues(rvec: Array) -> Array:
    """旋转向量 → 3x3（Rodrigues 公式）。"""
    r = np.asarray(rvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = r / theta
    Kx = np.array([[0.0, -k[2], k[1]],
                   [k[2], 0.0, -k[0]],
                   [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(theta) * Kx + (1.0 - math.cos(theta)) * (Kx @ Kx)


def _mat_to_rodrigues(R: Array) -> Array:
    """3x3 → 旋转向量（逆 Rodrigues）。"""
    R = np.asarray(R, dtype=np.float64)
    cos_t = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    theta = math.acos(cos_t)
    if theta < 1e-9:
        return np.zeros(3)
    if abs(math.pi - theta) < 1e-6:
        # 180°：从对称部分取轴
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.maximum(np.diag(A), 0.0))
        idx = int(np.argmax(axis))
        if axis[idx] > 0:
            axis = A[:, idx] / axis[idx]
        n = np.linalg.norm(axis)
        return (axis / n if n > 0 else np.array([1.0, 0, 0])) * theta
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.zeros(3)
    return axis / n * theta


# --------------------------------------------------------------------------
# LM 优化
# --------------------------------------------------------------------------


def _numeric_jacobian(f, x: Array, eps: float = 1e-7) -> Array:
    """中心差分雅可比（残差为向量）。"""
    x = np.asarray(x, dtype=np.float64)
    r0 = f(x)
    m, n = len(r0), len(x)
    J = np.zeros((m, n))
    for j in range(n):
        dx = np.zeros(n)
        h = eps * max(1.0, abs(x[j]))
        dx[j] = h
        J[:, j] = (f(x + dx) - f(x - dx)) / (2.0 * h)
    return J


def levenberg_marquardt(f, x0: Array, *, iters: int = 200, lam0: float = 1e-3,
                        tol: float = 1e-10) -> Dict[str, Any]:
    """最小化 ‖f(x)‖²，返回 {x, cost, iters, converged}。"""
    x = np.asarray(x0, dtype=np.float64).copy()
    r = f(x)
    cost = float(r @ r)
    damping = lam0
    for it in range(1, iters + 1):
        J = _numeric_jacobian(f, x)
        JtJ = J.T @ J
        g = J.T @ r
        if np.linalg.norm(g) < tol:
            return {"x": x, "cost": cost, "iters": it, "converged": True}
        improved = False
        for _ in range(12):
            A = JtJ + damping * np.diag(np.maximum(np.diag(JtJ), 1e-12))
            try:
                dx = np.linalg.solve(A, -g)
            except np.linalg.LinAlgError:
                damping = 10.0 * damping
                continue
            x_new = x + dx
            r_new = f(x_new)
            cost_new = float(r_new @ r_new)
            if cost_new < cost:
                x, r, cost = x_new, r_new, cost_new
                damping = max(damping / 3.0, 1e-12)
                improved = True
                break
            damping = 10.0 * damping
        if not improved:
            return {"x": x, "cost": cost, "iters": it, "converged": False}
    return {"x": x, "cost": cost, "iters": iters, "converged": False}


# --------------------------------------------------------------------------
# 主入口
# --------------------------------------------------------------------------


def calibrate_with_distortion(views: Sequence[Dict[str, Any]],
                              image_size: Tuple[float, float],
                              *, cols: int = 6, rows: int = 5,
                              square: float = 1.0,
                              fix_principal_point: bool = False,
                              iters: int = 200) -> Dict[str, Any]:
    """多视角棋盘 → camera/1（含 k1,k2）+ 重投影残差。

    `views[i]` 同 `calibrate.calibrate_from_chessboards`：
    `{"pixels": [[u,v],...], "R": 3x3, "t": [3]}`，但 pixels 可以是**带畸变**的真实观测。
    """
    if len(views) < 3:
        raise DistortionError("calibrate_with_distortion: 至少 3 个视图（得到 %d）"
                              % len(views))
    obj = CAL.chessboard_object_points(cols, rows, square)
    n_pt = len(obj)

    # ---- 阶段 1：针孔初值 ----
    try:
        base = CAL.calibrate_from_chessboards(views, image_size, cols=cols, rows=rows,
                                              square=square)
    except CAL.CalibrationError as exc:
        raise DistortionError("针孔初值失败：%s" % exc)
    ki = base["camera"]["intrinsics"]

    # ---- 覆盖度检查：畸变只有在有边缘点时可观 ----
    W, H = float(image_size[0]), float(image_size[1])
    all_px = np.vstack([np.asarray(v["pixels"], dtype=float) for v in views])
    r_max = float(np.max(np.hypot((all_px[:, 0] - ki["cx"]) / ki["fx"],
                                  (all_px[:, 1] - ki["cy"]) / ki["fy"])))
    if r_max < 0.35:
        raise DistortionError(
            "畸变不可观：角点最大归一化半径仅 %.2f（< 0.35）。"
            "需让棋盘覆盖画面边缘（至少一两个视图把角点摆到边角）" % r_max)

    # ---- 阶段 2：LM 联合优化 ----
    rvecs = [_mat_to_rodrigues(np.asarray(v["R"], dtype=float)) for v in views]
    tvecs = [np.asarray(v["t"], dtype=float).reshape(3) for v in views]
    px_list = [np.asarray(v["pixels"], dtype=float) for v in views]

    n_free = 4 + 2 + 6 * len(views) - (0 if not fix_principal_point else 2)
    def pack(fx, fy, cx, cy, k1, k2, rv, tv):
        parts = [fx, fy] + ([] if fix_principal_point else [cx, cy]) + [k1, k2]
        for r, t in zip(rv, tv):
            parts.extend(list(r)); parts.extend(list(t))
        return np.array(parts, dtype=float)

    def unpack(x):
        i = 0
        fx, fy = x[0], x[1]; i = 2
        if fix_principal_point:
            cx, cy = ki["cx"], ki["cy"]
        else:
            cx, cy = x[2], x[3]; i = 4
        k1, k2 = x[i], x[i + 1]; i += 2
        rv, tv = [], []
        for _ in range(len(views)):
            rv.append(x[i:i + 3]); i += 3
            tv.append(x[i:i + 3]); i += 3
        return fx, fy, cx, cy, k1, k2, rv, tv

    def residual(x):
        fx, fy, cx, cy, k1, k2, rv, tv = unpack(x)
        out = []
        for vi in range(len(views)):
            R = _rodrigues(rv[vi])
            t = tv[vi]
            for P, uv in zip(obj, px_list[vi]):
                r = project_distorted(P, R, t, fx, fy, cx, cy, k1, k2)
                if r is None:
                    out.extend([1e3, 1e3])       # 落在相机后 → 强惩罚
                else:
                    out.extend([r[0] - uv[0], r[1] - uv[1]])
        return np.array(out, dtype=float)

    x0 = pack(ki["fx"], ki["fy"], ki["cx"], ki["cy"], 0.0, 0.0, rvecs, tvecs)
    res = levenberg_marquardt(residual, x0, iters=iters)
    fx, fy, cx, cy, k1, k2, rv, tv = unpack(res["x"])

    if not (fx > 0 and fy > 0):
        raise DistortionError("优化后焦距非正（fx=%r fy=%r）" % (fx, fy))
    rms = math.sqrt(res["cost"] / max(1, len(residual(res["x"]))))

    cam = {
        "schema": C.SCHEMA_CAM,
        "intrinsics": {
            "fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy),
            "image_size": [W, H],
            "distortion": {"model": "radial", "k": [float(k1), float(k2)]},
        },
        "extrinsics": {"eye": [0.0, 0.0, 0.0], "yaw_deg": 0.0,
                       "pitch_deg": 0.0, "roll_deg": 0.0},
        "pose_source": "calibrated",
        "residual_px": round(rms, 6),
    }
    return {
        "camera": C.validate_camera(cam),
        "residual_px": round(rms, 6),
        "distortion": {"k1": float(k1), "k2": float(k2)},
        "pinhole_residual_px": base["residual_px"],
        "n_views": len(views), "n_points": n_pt,
        "max_normalized_radius": round(r_max, 4),
        "converged": bool(res["converged"]), "iters": res["iters"],
        "pose_vectors": [{"rvec": list(map(float, r)), "tvec": list(map(float, t))}
                         for r, t in zip(rv, tv)],
    }
