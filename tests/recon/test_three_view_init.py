# -*- coding: utf-8 -*-
"""three_view_init 测试：三视图联合初始化 + 旋转先验 PnP + Gauss-Newton BA。"""
import math
import numpy as np
import pytest

from lingshu.world.recon.reconstruct import three_view_init as TVI
from lingshu.world.recon.reconstruct.geometry import PinholeCamera

W, H, F = 640.0, 360.0, 400.0
K = np.array([[F, 0.0, W / 2], [0.0, F, H / 2], [0.0, 0.0, 1.0]])


def _rot(ax, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if ax == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ang(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A @ B.T) - 1.0) / 2.0, -1.0, 1.0))))


def _make_three_view(n=140, seed=0, noise=0.4, outlier_frac=0.15):
    rng = np.random.default_rng(seed)
    X = np.column_stack([
        rng.uniform(-3.0, 3.0, n),
        rng.uniform(-1.5, 1.5, n),
        rng.uniform(4.5, 13.0, n),
    ])
    R2 = _rot("y", 16.0)
    t2 = np.array([0.6, 0.0, 0.0])
    R3 = _rot("y", 28.0) @ _rot("x", -4.0)
    t3 = np.array([1.15, 0.12, 0.25])
    cams = [
        PinholeCamera(K=K, R=np.eye(3), t=np.zeros(3), image_size=(W, H)),
        PinholeCamera(K=K, R=R2, t=t2, image_size=(W, H)),
        PinholeCamera(K=K, R=R3, t=t3, image_size=(W, H)),
    ]
    pts = [[], [], []]
    for P in X:
        proj = [c.project(P) for c in cams]
        if any(p is None for p in proj):
            continue
        if not all(0.0 <= p[0] < W and 0.0 <= p[1] < H for p in proj):
            continue
        for k in range(3):
            pts[k].append([proj[k][0] + rng.normal(0.0, noise),
                           proj[k][1] + rng.normal(0.0, noise)])
    p1, p2, p3 = [np.asarray(p, float) for p in pts]
    m = int(len(p1) * outlier_frac)
    if m > 0:
        out_idx = rng.choice(len(p1), size=m, replace=False)
        p3[out_idx] += rng.uniform(25.0, 80.0, size=(m, 2))
    gt_ratio = float(np.linalg.norm(t3) / np.linalg.norm(t2))
    return (p1, p2, p3), (R2, R3, gt_ratio)


def test_joint_init_three_view_accuracy_and_gauge():
    (p1, p2, p3), (R2g, R3g, gt_ratio) = _make_three_view(seed=11)
    r = TVI.joint_init_three_view(p1, p2, p3, K, image_size=(W, H), seed=0)
    assert r["ok"], r.get("reason")
    assert abs(float(np.linalg.norm(r["t2"])) - 1.0) < 1e-9
    assert _ang(r["R2"], R2g) <= 0.5
    assert _ang(r["R3"], R3g) <= 0.5
    assert abs(float(np.linalg.norm(r["t3"])) - gt_ratio) / gt_ratio <= 0.05
    assert r["reproj"]["reproj_median_px"] <= 2.0


def test_pnp_ransac_recovers_pose_with_outliers():
    rng = np.random.default_rng(7)
    X = np.column_stack([rng.uniform(-2, 2, 80), rng.uniform(-1, 1, 80), rng.uniform(5, 12, 80)])
    R_gt = _rot("y", 12.0) @ _rot("x", 3.0)
    t_gt = np.array([0.8, -0.1, 0.3])
    cam = PinholeCamera(K=K, R=R_gt, t=t_gt, image_size=(W, H))
    uv = np.asarray([cam.project(P)[:2] for P in X], float) + rng.normal(0.0, 0.3, (80, 2))
    # 注入 20% 严重外点 + 2° 旋转扰动先验
    uv[:16] += 50.0
    R_prior = _rot("y", 2.0) @ R_gt
    res = TVI.pnp_ransac_with_rotations(X, uv, K, [R_prior], seed=0)
    assert res["ok"], res.get("reason")
    assert _ang(res["R"], R_gt) <= 0.5
    assert float(np.linalg.norm(res["t"] - t_gt)) <= 0.1
    assert res["n_inliers"] >= 55


def test_joint_init_rejects_bad_inputs():
    with pytest.raises(TVI.ThreeViewInitError):
        TVI.joint_init_three_view(np.zeros((10, 2)), np.zeros((9, 2)), np.zeros((10, 2)), K)
    r = TVI.joint_init_three_view(np.zeros((5, 2)), np.zeros((5, 2)), np.zeros((5, 2)), K)
    assert r["ok"] is False
    assert r.get("reason")
