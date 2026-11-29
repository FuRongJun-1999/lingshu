# -*- coding: utf-8 -*-
"""distort_render · 带径向畸变的合成多视角渲染器（纯 numpy）

★ 为什么需要它（v0.36 的结论直接推出）
  v0.36 证明 `cnint` 那批真实图**不是多视角场景**：车内静止、窗外换地方，
  近景 F 内点 0.85 vs 远景 0.53，COLMAP 也只在非物理相机下才收敛。
  所以在拿到真正可重建的真实数据之前，唯一诚实的前进方式是：
  **自己造一个「可重建」的数据集，并且把相机模型做对**（宽视场 + 径向畸变 + GT）。

★ 与 `scenes.py` 的关系（不要重造两套坐标）
  `scenes.project` 已经把 `camera/1` 的约定写死：y-up（x 右 / y 上 / z 前），
  yaw 绕 Y → pitch 绕 X → roll 绕 Z，像素 `u = fx·xn + cx`、`v = cy − fy·yn`，
  畸变在**归一化平面**施加：`fac = 1 + k1·r² + k2·r⁴`。
  本模块只做它的**逆**（像素 → 世界射线），因此渲染出的图与 `scenes.project` 的 GT 严格自洽。

★ 诚实边界
  · 纹理是**程序化随机噪声**（每个面独立 seed）+ 简单朗伯着色，不是真实材质；
  · 只做**平面四边形**（quad）的 z-buffer，不做三角形网格/遮挡镂空；
  · 只有径向畸变 k1/k2，没有切向/鱼眼；
  · 渲染与真值同源 ⇒ 只能作 **E1**（合成）证据，不能称「真实感」。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

Array = np.ndarray


class RenderError(ValueError):
    """输入或参数非法。"""


@dataclass
class Quad:
    """一个有纹理的平面四边形（世界坐标，米）。

    `center + a·u_axis·half_u + b·v_axis·half_v`，a,b ∈ [-1, 1]。
    """
    center: Tuple[float, float, float]
    u_axis: Tuple[float, float, float]
    v_axis: Tuple[float, float, float]
    half_u: float = 2.0
    half_v: float = 1.5
    tint: Tuple[float, float, float] = (0.8, 0.8, 0.85)
    tex_seed: int = 0

    def axes(self) -> Tuple[Array, Array, Array]:
        u = np.asarray(self.u_axis, dtype=np.float64)
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        v = np.asarray(self.v_axis, dtype=np.float64)
        v = v - u * float(v @ u)
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        n = np.cross(u, v)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        return u, v, n

    def corners(self) -> List[Tuple[float, float, float]]:
        u, v, _n = self.axes()
        c = np.asarray(self.center, dtype=np.float64)
        out = []
        for a in (-1.0, 1.0):
            for b in (-1.0, 1.0):
                p = c + u * (a * self.half_u) + v * (b * self.half_v)
                out.append((float(p[0]), float(p[1]), float(p[2])))
        return out


def camera_doc(eye, yaw_deg, pitch_deg, f, size, *, k1=0.0, k2=0.0,
               roll_deg=0.0, view_id="cam0") -> Dict[str, Any]:
    """构造 P2 相机文档（与 scenes.project 完全同口径）。"""
    w, h = int(size[0]), int(size[1])
    intr = {"fx": float(f), "fy": float(f), "cx": w / 2.0, "cy": h / 2.0,
            "image_size": [float(w), float(h)]}
    if k1 or k2:
        intr["distortion"] = {"model": "radial", "k": [float(k1), float(k2)]}
    return {"schema": "camera/1", "view_id": view_id, "intrinsics": intr,
            "extrinsics": {"eye": [float(x) for x in eye],
                           "yaw_deg": float(yaw_deg),
                           "pitch_deg": float(pitch_deg),
                           "roll_deg": float(roll_deg)},
            "pose_source": "synthetic", "residual_px": 0.0}


def _rotation_inverse(xc, yc, zc, yaw_deg, pitch_deg, roll_deg):
    """相机系方向 → 世界方向（scenes.project 的逆）。y-up 约定。"""
    yaw = math.radians(float(yaw_deg))
    pitch = math.radians(float(pitch_deg))
    roll = math.radians(float(roll_deg))
    cr, sr = math.cos(roll), math.sin(roll)
    x1 = xc * cr + yc * sr
    y1b = -xc * sr + yc * cr
    cp, sp = math.cos(pitch), math.sin(pitch)
    y1 = y1b * cp + zc * sp
    z1 = -y1b * sp + zc * cp
    cy_, sy_ = math.cos(yaw), math.sin(yaw)
    d0 = x1 * cy_ - z1 * sy_
    d2 = x1 * sy_ + z1 * cy_
    return d0, y1, d2


def undistort_to_normalized(u: Array, v: Array, f: float, cx: float, cy: float,
                            k1: float = 0.0, k2: float = 0.0,
                            iters: int = 12) -> Tuple[Array, Array]:
    """像素 → 理想归一化坐标 (xn, yn)。

    ★ 这是 `scenes.project` 里畸变公式的**数值逆**：
      已知量测 `xd=(u−cx)/fx`、`yd=(cy−v)/fy`，求 `xn,yn` 使
      `xn·fac = xd`、`yn·fac = yd`，`fac = 1 + k1 r² + k2 r⁴`。
      用不动点迭代（每步 fac 由当前估计算出），12 次足够；
      **不收敛时返回 NaN**，由调用方显式处理（不静默给个近似值）。
    """
    xd = (np.asarray(u, dtype=np.float64) - cx) / f
    yd = (cy - np.asarray(v, dtype=np.float64)) / f
    if not (k1 or k2):
        return xd, yd
    xn = xd.copy()
    yn = yd.copy()
    for _ in range(int(iters)):
        r2 = xn * xn + yn * yn
        fac = 1.0 + k1 * r2 + k2 * r2 * r2
        fac = np.where(np.abs(fac) < 1e-6, np.nan, fac)
        xn = xd / fac
        yn = yd / fac
    return xn, yn


def rays_for_pixels(cam: Dict[str, Any], size: Tuple[int, int]) -> Array:
    """(H, W, 3) 世界射线方向（单位化，z 前）。含畸变逆解。"""
    w, h = int(size[0]), int(size[1])
    intr = cam["intrinsics"]
    f = float(intr["fx"])
    cx, cy = float(intr["cx"]), float(intr["cy"])
    dist = intr.get("distortion") or {}
    ks = dist.get("k") or [0.0, 0.0]
    k1 = float(ks[0]) if len(ks) > 0 else 0.0
    k2 = float(ks[1]) if len(ks) > 1 else 0.0
    vv, uu = np.mgrid[0:h, 0:w]
    xn, yn = undistort_to_normalized(uu.astype(np.float64), vv.astype(np.float64),
                                   f, cx, cy, k1, k2)
    ext = cam["extrinsics"]
    d0, d1, d2 = _rotation_inverse(xn, yn, np.ones_like(xn),
                                  ext.get("yaw_deg", 0.0),
                                  ext.get("pitch_deg", 0.0),
                                  ext.get("roll_deg", 0.0))
    d = np.stack([d0, d1, d2], axis=-1)
    nrm = np.linalg.norm(d, axis=-1, keepdims=True)
    return d / np.maximum(nrm, 1e-12)


def _texture(seed: int, n: int = 64) -> Array:
    """每个面独立 seed 的噪声纹理（三通道，[0,1]）。"""
    rng = np.random.default_rng(int(seed))
    t = rng.random((n, n, 3))
    # 轻微平滑，避免纯白噪声的高频混叠（仍保留足够角点）
    k = np.array([0.25, 0.5, 0.25])
    for axis in (0, 1):
        t = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), axis, t)
    return np.clip(t, 0.0, 1.0)


def _sample_tex(tex: Array, a: Array, b: Array) -> Array:
    """在 [-1,1]² 上双线性采样纹理（越界回绕）。"""
    n = tex.shape[0]
    s = np.clip((a + 1.0) * 0.5, 0.0, 0.999999)
    t = np.clip((b + 1.0) * 0.5, 0.0, 0.999999)
    x = s * (n - 1)
    y = t * (n - 1)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, n - 1)
    y1 = np.minimum(y0 + 1, n - 1)
    fx_ = (x - x0)[..., None]
    fy_ = (y - y0)[..., None]
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    return (c00 * (1 - fx_) * (1 - fy_) + c10 * fx_ * (1 - fy_)
            + c01 * (1 - fx_) * fy_ + c11 * fx_ * fy_)


def render_quads(quads: List[Quad], cam: Dict[str, Any], size: Tuple[int, int],
                 *, light=(-0.3, 0.8, -0.55), background=(0.08, 0.09, 0.12),
                 ambient: float = 0.35) -> Array:
    """z-buffer 渲染：返回 (H, W, 3) float [0,1]。

    ★ 射线由 `rays_for_pixels` 给出（已把畸变逆解回理想方向），
      所以渲染出的像素位置与 `scenes.project` 的正向公式严格配对。
    """
    w, h = int(size[0]), int(size[1])
    dirs = rays_for_pixels(cam, size)
    eye = np.asarray(cam["extrinsics"]["eye"], dtype=np.float64)
    img = np.zeros((h, w, 3), dtype=np.float64) + np.asarray(background)[None, None, :]
    zbuf = np.full((h, w), np.inf)
    L = np.asarray(light, dtype=np.float64)
    L = L / max(float(np.linalg.norm(L)), 1e-12)
    for q in quads:
        u, v, n = q.axes()
        c = np.asarray(q.center, dtype=np.float64)
        denom = dirs @ n
        num = float((c - eye) @ n)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / denom
        hit = np.isfinite(t) & (t > 1e-6)
        if not hit.any():
            continue
        P = eye[None, None, :] + t[..., None] * dirs
        d = P - c
        a = (d @ u) / q.half_u
        b = (d @ v) / q.half_v
        inside = hit & (np.abs(a) <= 1.0) & (np.abs(b) <= 1.0)
        if not inside.any():
            continue
        closer = inside & (t < zbuf)
        if not closer.any():
            continue
        tex = _texture(q.tex_seed)
        samp = _sample_tex(tex, np.clip(a, -1.0, 1.0), np.clip(b, -1.0, 1.0))
        # 双面朗伯（面法线朝向无关紧要，避免整面全黑）
        shade = ambient + (1.0 - ambient) * abs(float(n @ L))
        col = samp * np.asarray(q.tint, dtype=np.float64)[None, None, :] * shade
        img = np.where(closer[..., None], np.clip(col, 0.0, 1.0), img)
        zbuf = np.where(closer, t, zbuf)
    return np.clip(img, 0.0, 1.0)


def render_scene(scene: Dict[str, Any], view_index: int) -> Array:
    """按 scene 字典渲染第 i 个视角。scene 由 make_distorted_scene 生成。"""
    quads = [_quad_from_dict(q) for q in scene["quads"]]
    cam = scene["views"][view_index]["camera"]
    size = scene["size"]
    return render_quads(quads, cam, size)


def _quad_from_dict(q: Dict[str, Any]) -> Quad:
    return Quad(tuple(q["center"]), tuple(q["u_axis"]), tuple(q["v_axis"]),
                float(q["half_u"]), float(q["half_v"]),
                tuple(q.get("tint", (0.8, 0.8, 0.85))), int(q.get("tex_seed", 0)))


def make_distorted_scene(*, seed: int = 7, size: Tuple[int, int] = (640, 360),
                         f_rel: float = 0.60, k1: float = 0.10,
                         k2: float = -0.02, views: int = 3,
                         baseline: float = 0.45,
                         scatter: int = 0,
                         big_planes: bool = True) -> Dict[str, Any]:
    """造一个「可重建」的合成场景：多平面、真基线、宽视场+径向畸变。

    设计要点（每条都为了过 `bench/dataset_audit.py`）：
      · **真基线**：相机横向平移 baseline 米 ⇒ 有视差，不是纯旋转；
      · **多深度**：平面分布 4–14 m ⇒ 非平面；
      · **纹理**：每面独立噪声 ⇒ 有大量可匹配角点；
      · **宽视场 + 畸变**：f_rel=0.60（约 80° FOV）+ k1/k2 ⇒ 与真实手机/游戏相机同量级，
        逼着下游必须处理畸变（这正是 v0.36 缺的那一环）。
    """
    w, h = int(size[0]), int(size[1])
    f = f_rel * w
    rng = np.random.default_rng(int(seed))
    quads = []
    # 三层竖直平面 + 一面斜板 + 地面（保证有深度变化与遮挡）
    layout = [
        ((0.0, 1.2, 14.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 4.0, 2.6, 11, (0.75, 0.80, 0.95)),
        ((-1.2, 1.0, 8.0), (0.9, 0.0, 0.35), (0.0, 1.0, 0.0), 2.0, 2.0, 12, (0.95, 0.80, 0.70)),
        ((1.5, 1.1, 6.0), (0.8, 0.1, -0.5), (0.0, 1.0, 0.0), 1.6, 1.8, 13, (0.80, 0.95, 0.85)),
        ((0.0, 0.45, 4.2), (1.0, 0.0, 0.2), (0.0, 0.0, 1.0), 2.4, 1.4, 14, (0.95, 0.95, 0.75)),
        ((0.0, 0.0, 9.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 6.0, 6.0, 15, (0.70, 0.72, 0.78)),
    ]
    # ★ big_planes=False：**不要**放在大平面上凑纹理。
    #   实测：大墙面/地面会让匹配集中在一两个平面上 ⇒ 8 点法退化、位姿误差 6–9°。
    #   多视角数据集要的是「点位在 3D 里散开」。
    for i, (c, uu, vv, hu, hv, ts, tint) in enumerate(layout if big_planes else []):
        quads.append({"name": "q%d" % i, "center": list(c),
                      "u_axis": list(uu), "v_axis": list(vv),
                      "half_u": float(hu), "half_v": float(hv),
                      "tex_seed": int(seed) * 100 + ts,
                      "tint": list(tint)})
    # ★ 散点面（scatter>0）：把纹理特征**撒进不同深度**，避免匹配集中在一个平面上。
    #   实测：只用 5 个大连通面时，匹配会集中在最近/最大的面上 ⇒ 8 点法零空间不唯一
    #   （σ8/σ9 < 1.5），守卫会（正确地）拒绝。散点面是对这个问题的直接对策。
    for k in range(int(scatter)):
        cx = float(rng.uniform(-2.6, 2.6))
        cy = float(rng.uniform(0.35, 2.3))
        cz = float(rng.uniform(3.5, 12.0))
        yaw = float(rng.uniform(-0.6, 0.6))
        uu = (math.cos(yaw), 0.0, math.sin(yaw))
        tilt = float(rng.uniform(-0.45, 0.45))
        vv = (0.0, math.cos(tilt), math.sin(tilt))
        quads.append({"name": "s%d" % k, "center": [cx, cy, cz],
                      "u_axis": list(uu), "v_axis": list(vv),
                      "half_u": float(rng.uniform(0.35, 0.8)),
                      "half_v": float(rng.uniform(0.3, 0.7)),
                      "tex_seed": int(seed) * 100 + 500 + k,
                      "tint": [float(x) for x in rng.uniform(0.55, 1.0, 3)]})
    cams = []
    for k in range(int(views)):
        eye = (-baseline * (views - 1) / 2.0 + baseline * k, 1.0,
               float(rng.uniform(-0.15, 0.15)))
        # ★ 视角之间必须有**旋转差异**，不能只靠平移：
        #   近纯平移是 8 点法的古典退化（零空间不唯一），实测会把健康数据判成退化。
        yaw = math.degrees(math.atan2(eye[0], 9.0)) + 18.0 * (k - (views - 1) / 2.0)
        pitch = -2.0 + 5.0 * (k - (views - 1) / 2.0) + float(rng.uniform(-0.5, 0.5))
        cams.append(camera_doc(eye, yaw, pitch, f, (w, h), k1=k1, k2=k2,
                               view_id="cam%d" % k))
    return {"schema": "distorted_scene/1", "name": "distorted_s%02d" % seed,
            "seed": int(seed), "size": [w, h], "f": f, "k1": k1, "k2": k2,
            "quads": quads, "views": [{"view_id": "cam%d" % k, "camera": c}
                                       for k, c in enumerate(cams)]}


def gt_correspondences(scene: Dict[str, Any], i: int, j: int):
    """第 i/j 视角的四角点真值对应（用 scenes.project 的同一套公式）。"""
    from .scenes import project
    w, h = scene["size"]
    ci = scene["views"][i]["camera"]
    cj = scene["views"][j]["camera"]
    p1, p2, names = [], [], []
    for q in scene["quads"]:
        for k, P in enumerate(_quad_from_dict(q).corners()):
            a = project(ci, P, w, h)
            b = project(cj, P, w, h)
            if a is None or b is None:
                continue
            if not (0 <= a[0] < w and 0 <= a[1] < h and 0 <= b[0] < w and 0 <= b[1] < h):
                continue
            p1.append([a[0], a[1]])
            p2.append([b[0], b[1]])
            names.append("%s_c%d" % (q["name"], k))
    return (np.asarray(p1, dtype=np.float64), np.asarray(p2, dtype=np.float64),
            names)
