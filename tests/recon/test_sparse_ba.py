# -*- coding: utf-8 -*-
"""sparse_ba 测试：N 视图部分共视轨迹的 Schur 补稀疏 BA。"""
import math
import numpy as np
import pytest

from lingshu.world.recon.eval_recon import alignment_report
from lingshu.world.recon.reconstruct import sparse_ba as SBA
from lingshu.world.recon.reconstruct.geometry import PinholeCamera
from lingshu.world.recon.reconstruct.joint_ba import rodrigues

W, H, F = 640.0, 360.0, 400.0
K = np.array([[F, 0.0, W / 2], [0.0, F, H / 2], [0.0, 0.0, 1.0]])


def _rot_y(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def test_sparse_ba_six_views_partial_tracks_and_sim3():
    rng = np.random.default_rng(42)
    n_cams = 6
    n_pts = 120
    X_gt = np.column_stack([
        rng.uniform(-3.0, 3.0, n_pts),
        rng.uniform(-1.5, 1.5, n_pts),
        rng.uniform(5.0, 13.0, n_pts),
    ])
    Rs_gt, ts_gt, cams = [], [], []
    for k in range(n_cams):
        Rk = _rot_y(k * 7.5)
        # 弧形相机轨迹
        center = np.array([k * 0.45, 0.05 * math.sin(k), -0.1 * k])
        tk = -Rk @ center
        Rs_gt.append(Rk)
        ts_gt.append(tk)
        cams.append(PinholeCamera(K=K, R=Rk, t=tk, image_size=(W, H)))

    obs_cam, obs_pt, obs_uv = [], [], []
    for j, P in enumerate(X_gt):
        # 随机跳过部分视角，制造局部共视轨迹
        vis = [k for k in range(n_cams) if (k + j) % 5 != 0]
        if len(vis) < 3:
            vis = list(range(n_cams))
        for k in vis:
            proj = cams[k].project(P)
            if proj is not None and 0.0 <= proj[0] < W and 0.0 <= proj[1] < H:
                obs_cam.append(k)
                obs_pt.append(j)
                obs_uv.append([proj[0] + rng.normal(0, 0.4), proj[1] + rng.normal(0, 0.4)])
    obs_uv = np.asarray(obs_uv, float)

    # 注入扰动（固定第 0 帧，扰动其余相机 2° 与 0.15m，3D 点 0.2m）
    Rs_init = [Rs_gt[0].copy()]
    ts_init = [ts_gt[0].copy()]
    for k in range(1, n_cams):
        Rs_init.append(rodrigues(rng.normal(0, 0.035, 3)) @ Rs_gt[k])
        ts_init.append(ts_gt[k] + rng.normal(0, 0.15, 3))
    X_init = X_gt + rng.normal(0, 0.2, X_gt.shape)

    r = SBA.sparse_bundle_adjust(K, Rs_init, ts_init, X_init, obs_cam, obs_pt, obs_uv, iters=35)
    assert r["ok"], r.get("reason")
    assert r["accepted"]
    assert r["median_err_px"] <= 1.0
    # Gauge 检查
    assert np.allclose(r["Rs"][0], np.eye(3), atol=1e-9)
    assert np.allclose(r["ts"][0], np.zeros(3), atol=1e-9)
    assert abs(float(np.linalg.norm(r["ts"][1])) - 1.0) < 1e-8

    # Sim(3) 对齐真值相机中心与 3D 点云
    c_est = np.asarray([-R.T @ t for R, t in zip(r["Rs"], r["ts"])])
    c_gt = np.asarray([-R.T @ t for R, t in zip(Rs_gt, ts_gt)])
    sim_c = alignment_report(c_est, c_gt, with_scale=True)
    assert sim_c["rmse_m"] is not None and sim_c["rmse_m"] <= 0.05

    sim_x = alignment_report(r["points_3d"], X_gt, with_scale=True)
    assert sim_x["rmse_m"] is not None and sim_x["rmse_m"] <= 0.15


def test_sparse_ba_validates_inputs():
    with pytest.raises(SBA.SparseBAError):
        SBA.sparse_bundle_adjust(K, [np.eye(3), np.eye(3)], [np.zeros(3), np.zeros(3)],
                                 np.zeros((5, 3)), [0, 1], [0], np.zeros((2, 2)))
    r = SBA.sparse_bundle_adjust(K, [np.eye(3), np.eye(3)], [np.zeros(3), np.array([1.0, 0, 0])],
                                 np.zeros((3, 3)), [0, 1], [0, 1], np.zeros((2, 2)))
    assert r["ok"] is False
