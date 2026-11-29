# -*- coding: utf-8 -*-
"""pose_select 测试：**几何判据**取代约定与阈值（v0.38 两个坑的守卫）。

★ 这组测试故意不检查「符号是正是负」，只检查「正深度比例是否达标」：
  约定会随实现变，几何可行性不会。
"""
import os
import sys

import numpy as np


from lingshu.world.recon.reconstruct import pose_select as PS     # noqa: E402
from lingshu.world.recon.reconstruct.geometry import PinholeCamera  # noqa: E402

W, H, F = 640.0, 360.0, 400.0
K = np.array([[F, 0.0, W / 2], [0.0, F, H / 2], [0.0, 0.0, 1.0]])


def _rot(ax, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if ax == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _data(rot_deg=20.0, t=(0.6, 0.0, 0.0), n=80, seed=0, noise=0.5):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(-2, 2, n), rng.uniform(-1.2, 1.2, n),
                         rng.uniform(5, 12, n)])
    R = _rot("y", rot_deg)
    t = np.asarray(t, float)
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
    return np.asarray(p1, float), np.asarray(p2, float), R, t


def test_quality_small_errors_on_true_pose():
    p1, p2, R, t = _data(noise=0.0)
    q = PS.triangulate_quality(p1, p2, K, R, t, (W, H))
    assert q["ok"]
    assert q["pos_frac"] > 0.99
    assert q["median_reproj_px"] < 1e-6


def test_select_translation_sign_always_gives_positive_depth():
    """★ 不管传进来的是 t 还是 −t，选完都必须正深度率 ≥ 0.99。"""
    p1, p2, R, t = _data()
    for cand in (t, -t):
        r = PS.select_translation_sign(p1, p2, K, R, cand, (W, H))
        assert r["ok"]
        assert r["pos_frac"] > 0.99, "选完正深度只有 %.3f" % r["pos_frac"]


def test_select_translation_sign_reports_flip():
    p1, p2, R, t = _data()
    a = PS.select_translation_sign(p1, p2, K, R, t, (W, H))
    b = PS.select_translation_sign(p1, p2, K, R, -t, (W, H))
    assert a["flipped"] != b["flipped"], "两个相反候选的 flipped 标记必须相反"


def test_degeneracy_passes_healthy_pair():
    p1, p2, R, t = _data()
    d = PS.degeneracy_by_geometry(p1, p2, K, R, t, (W, H))
    assert d["ok"] and not d["degenerate"], d["reasons"]


def test_degeneracy_flags_pure_rotation():
    """纯旋转（t=0）：没有视差 ⇒ 必须判退化，且理由里要有「零基线」。"""
    p1, p2, R, _t = _data()
    d = PS.degeneracy_by_geometry(p1, p2, K, R, np.zeros(3), (W, H))
    assert d["degenerate"]
    joined = " ".join(d["reasons"])
    assert ("零基线" in joined) or ("正深度" in joined), joined


def test_degeneracy_flags_identity_comparison():
    """两视图完全相同（视差 0）⇒ 必须判退化。"""
    p1, _p2, R, t = _data()
    d = PS.degeneracy_by_geometry(p1, p1, K, R, t, (W, H))
    assert d["degenerate"]


def test_quality_rejects_mismatched_lengths():
    p = np.zeros((5, 2))
    try:
        PS.triangulate_quality(p, np.zeros((4, 2)), K, np.eye(3), np.zeros(3), (W, H))
    except PS.PoseSelectError:
        return
    raise AssertionError("点数不等必须抛 PoseSelectError")
