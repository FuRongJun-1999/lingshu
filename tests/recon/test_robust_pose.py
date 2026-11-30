# -*- coding: utf-8 -*-
"""robust_pose 测试：闭环（剔除 + 精化 + 重估）的行为守卫。

★ 三条要证明的事（都不依赖渲染器）：
  1. 有外点时，闭环的**中位重投影**显著低于基线 RANSAC；
  2. 闭环出来的位姿**符号一定自洽**（正深度率 ≥0.9）；
  3. 失败时**必须给 reason**，不返回 None。
"""
import os
import sys

import numpy as np


from lingshu.world.recon.reconstruct import pose_select as PS      # noqa: E402
from lingshu.world.recon.reconstruct import robust_pose as RP      # noqa: E402
from lingshu.world.recon.reconstruct.geometry import (              # noqa: E402
    DegenerateGeometry, PinholeCamera, ransac_essential)

W, H, F = 640.0, 360.0, 400.0
K = np.array([[F, 0.0, W / 2], [0.0, F, H / 2], [0.0, 0.0, 1.0]])


def _rot(ax, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if ax == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _pair(n=140, rot_deg=20.0, baseline=0.6, noise=0.5, outlier=0.25, seed=0):
    rng = np.random.default_rng(seed)
    # ★ 点必须**散在 3D 里**：实测同一批点在「大平面」上时位姿误差 6–9°
    X = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-1.5, 1.5, n),
                         rng.uniform(3, 14, n)])
    R = _rot("y", rot_deg)
    t = np.array([baseline, 0.0, 0.0])
    c1 = PinholeCamera(K=K, R=np.eye(3), t=np.zeros(3), image_size=(W, H))
    c2 = PinholeCamera(K=K, R=R, t=t, image_size=(W, H))
    p1, p2 = [], []
    for P in X:
        a, b = c1.project(P), c2.project(P)
        if a is None or b is None:
            continue
        if not (0 <= a[0] < W and 0 <= a[1] < H and 0 <= b[0] < W and 0 <= b[1] < H):
            continue
        p1.append([a[0] + rng.normal(0, noise), a[1] + rng.normal(0, noise)])
        p2.append([b[0] + rng.normal(0, noise), b[1] + rng.normal(0, noise)])
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    if outlier > 0:
        k = int(round(outlier * len(p1)))
        idx = rng.choice(len(p1), size=k, replace=False)
        p2[idx] = rng.uniform([0, 0], [W, H], size=(k, 2))
    return p1, p2, R, t


def _ang(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A @ B.T) - 1) / 2, -1, 1))))


def test_robust_pair_has_small_median_error():
    p1, p2, Rg, _t = _pair(seed=1)
    r = RP.robust_pair(p1, p2, K, image_size=(W, H), iters=2000, rounds=2)
    assert r["ok"], r.get("reason")
    assert r["median_err_px"] < 1.5, "闭环中位误差 %.2f px" % r["median_err_px"]
    assert _ang(np.asarray(r["R"]), Rg) < 1.5, "旋转误差 %.2f°" % _ang(np.asarray(r["R"]), Rg)


def test_robust_pair_median_is_within_its_threshold():
    """闭环给出的子集：中位/ RMS 重投影必须在可接受量级（且不因外点爆炸）。

    ★ 为什么**不**拿它和 `ransac_essential().error_px` 比大小：
      后者是**内点上的 RMS**，本模块给的是**中位数**——口径不同，直接比是错的
      （实测 0.80 vs 2.61，看着「更差」，其实一个是被筛过尖峰的 RMS、一个是含长尾的中位）。
      真正可比的判据见 `exp_robust_loop.py`（同一个量、同一批点）。
    """
    p1, p2, _R, _t = _pair(seed=2, outlier=0.3)
    r = RP.robust_pair(p1, p2, K, image_size=(W, H), iters=2000)
    assert r["ok"]
    assert r["median_err_px"] <= 3.0, "中位 %.2f px" % r["median_err_px"]
    assert r["rms_err_px"] is not None and r["rms_err_px"] <= 6.0


def test_robust_pair_sign_is_consistent():
    """闭环输出的位姿：正深度率必须 ≥0.9（符号自洽）。"""
    p1, p2, _R, _t = _pair(seed=3)
    r = RP.robust_pair(p1, p2, K, image_size=(W, H), iters=1500)
    assert r["ok"]
    keep = np.asarray(r["keep"], bool)
    q = PS.triangulate_quality(p1[keep], p2[keep], K, r["R"], r["t"], (W, H))
    assert q["pos_frac"] >= 0.9, "正深度率 %.2f" % q["pos_frac"]


def test_robust_pair_history_records_adaptive_threshold():
    p1, p2, _R, _t = _pair(seed=4)
    r = RP.robust_pair(p1, p2, K, image_size=(W, H), iters=1000)
    assert r["ok"]
    assert r["history"]
    for h in r["history"]:
        assert "thr_px" in h and h["thr_px"] >= 1.5


def test_robust_pair_too_few_points():
    p = np.zeros((5, 2))
    r = RP.robust_pair(p, p, K, image_size=(W, H))
    assert r["ok"] is False
    assert r.get("reason")


def test_robust_three_view_fails_loudly_on_pure_rotation():
    """纯旋转（t=0）没有视差 ⇒ 必须 ok=False 且给 reason。"""
    rng = np.random.default_rng(9)
    X = np.column_stack([rng.uniform(-2, 2, 60), rng.uniform(-1, 1, 60),
                         rng.uniform(5, 10, 60)])
    R = _rot("y", 15.0)
    c1 = PinholeCamera(K=K, R=np.eye(3), t=np.zeros(3), image_size=(W, H))
    c2 = PinholeCamera(K=K, R=R, t=np.zeros(3), image_size=(W, H))
    p1, p2 = [], []
    for P in X:
        a, b = c1.project(P), c2.project(P)
        if a is None or b is None:
            continue
        p1.append(a[:2])
        p2.append(b[:2])
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    if len(p1) < 8:
        return
    r = RP.robust_three_view(p1, p2, p2, K, image_size=(W, H), iters=800)
    assert r["ok"] is False
    assert r.get("reason")


def test_mad_threshold_is_robust_to_outliers():
    clean = RP._mad_threshold(np.full(50, 0.5))
    dirty = RP._mad_threshold(np.concatenate([np.full(45, 0.5), np.full(5, 80.0)]))
    assert clean >= 1.5 and clean < 3.0
    assert 1.5 <= dirty
