# -*- coding: utf-8 -*-
"""joint_ba 测试：以三角化重投影为代价的联合优化。

★ 判据（都不依赖约定）：
  1. 在**含噪声 + 初值有偏**的合成三视图上，代价与重投影中位都要下降；
  2. gauge 固定：返回的 |t2| == 1；
  3. 点不足时 ok=False 且给 reason。
"""
import numpy as np
import pytest

from lingshu.world.recon import distort_render, features
from lingshu.world.recon.reconstruct import joint_ba as JB
from lingshu.world.recon.reconstruct import robust_pose
from lingshu.world.recon.reconstruct.bundle import three_view_reproj_cost
from lingshu.world.recon.reconstruct.geometry import PinholeCamera

W, H, F = 640.0, 360.0, 400.0
K = np.array([[F, 0.0, W / 2], [0.0, F, H / 2], [0.0, 0.0, 1.0]])


def _rot(ax, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if ax == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _three_view(n=120, seed=0, noise=0.5):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-1.5, 1.5, n),
                         rng.uniform(4, 14, n)])
    R2 = _rot("y", 18.0)
    t2 = np.array([0.5, 0.0, 0.0])
    R3 = _rot("y", -12.0)
    t3 = np.array([0.0, 0.15, 0.6])
    cams = [PinholeCamera(K=K, R=np.eye(3), t=np.zeros(3), image_size=(W, H)),
            PinholeCamera(K=K, R=R2, t=t2, image_size=(W, H)),
            PinholeCamera(K=K, R=R3, t=t3, image_size=(W, H))]
    pts = [[], [], []]
    for P in X:
        proj = [c.project(P) for c in cams]
        if any(p is None for p in proj):
            continue
        if not all(0 <= p[0] < W and 0 <= p[1] < H for p in proj):
            continue
        for k in range(3):
            pts[k].append([proj[k][0] + rng.normal(0, noise),
                           proj[k][1] + rng.normal(0, noise)])
    return [np.asarray(p, float) for p in pts], (R2, t2, R3, t3)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_joint_ba_reduces_cost_and_reprojection(seed):
    (p1, p2, p3), (R2, t2, R3, t3) = _three_view(seed=seed)
    # 初值：旋转偏 2°，t3 尺度偏 1.5 倍
    R2i = _rot("y", 2.0) @ R2
    R3i = _rot("x", -2.0) @ R3
    t3i = t3 / np.linalg.norm(t3) * float(np.linalg.norm(t3)) * 1.5
    before = three_view_reproj_cost({"12": (p1, p2), "13": (p1, p3)}, K,
                                    R2i, t2, R3i, t3i, (W, H))
    r = JB.joint_reproj_ba(p1, p2, p3, K, R2i, t2, R3i, t3i, iters=40)
    assert r["ok"], r.get("reason")
    after = three_view_reproj_cost({"12": (p1, p2), "13": (p1, p3)}, K,
                                   r["R2"], r["t2"], r["R3"], r["t3"], (W, H))
    assert r["cost_after"] <= r["cost_before"]
    assert after["reproj_median_px"] < before["reproj_median_px"]
    assert after["reproj_median_px"] < 2.0


def test_joint_ba_keeps_gauge():
    (p1, p2, p3), (R2, t2, R3, t3) = _three_view(seed=2)
    r = JB.joint_reproj_ba(p1, p2, p3, K, R2, t2, R3, t3, iters=15)
    assert r["ok"]
    assert abs(float(np.linalg.norm(r["t2"])) - 1.0) < 1e-9


def test_joint_ba_preserves_translation_ratio_at_initialization():
    (p1, p2, p3), (R2, t2, R3, t3) = _three_view(seed=2, noise=0.0)
    result = JB.joint_reproj_ba(p1, p2, p3, K, R2, t2, R3, t3, iters=0)
    assert result["ok"], result.get("reason")
    np.testing.assert_allclose(result["t3"], t3 / np.linalg.norm(t2))
    assert result["cost_before"] < 1e-10


def test_joint_ba_reports_failure_with_few_points():
    p = np.zeros((5, 2))
    r = JB.joint_reproj_ba(p, p, p, K, np.eye(3), np.array([1.0, 0, 0]),
                           np.eye(3), np.array([0, 0, 1.0]))
    assert r["ok"] is False
    assert r.get("reason")


def test_joint_ba_rejects_zero_baseline():
    (p1, p2, p3), (R2, t2, R3, _t3) = _three_view(seed=3, n=40)
    r = JB.joint_reproj_ba(p1, p2, p3, K, R2, t2, R3, np.zeros(3), iters=5)
    assert r["ok"] is False


def test_joint_ba_rejects_missing_scale_anchor():
    (p1, p2, p3), (R2, _t2, R3, t3) = _three_view(seed=3, n=40)
    result = JB.joint_reproj_ba(p1, p2, p3, K, R2, np.zeros(3), R3, t3)
    assert result["ok"] is False
    assert "t2" in result["reason"]


def test_joint_ba_reports_invalid_initial_cost(monkeypatch):
    (p1, p2, p3), (R2, t2, R3, t3) = _three_view(seed=3, n=40)
    points = np.full((len(p1), 3), np.nan)
    monkeypatch.setattr(JB, "_triangulate_batch", lambda *_: points)
    result = JB.joint_reproj_ba(p1, p2, p3, K, R2, t2, R3, t3)
    assert result["ok"] is False
    assert result["reason"]


def test_joint_ba_reprojects_rendered_multiview_scene_within_two_pixels():
    scene = distort_render.make_distorted_scene(seed=7, scatter=40, big_planes=False)
    width, height = scene["size"]
    focal = scene["f"]
    cx, cy = width / 2, height / 2
    intrinsics = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
    images = [distort_render.render_scene(scene, view) for view in range(3)]
    matches = features.match_three_views(*images, descriptor="hog", max_features=1200)
    assert matches["n_triplets"] >= 100

    corrected = []
    for key in ("pts1", "pts2", "pts3"):
        u, v = matches[key].T
        x, y = distort_render.undistort_to_normalized(
            u, v, focal, cx, cy, scene["k1"], scene["k2"])
        corrected.append(np.column_stack((focal * x + cx, focal * y + cy)))

    initial = robust_pose.robust_three_view(*corrected, intrinsics)
    assert initial["ok"], initial.get("reason")
    assert initial["n_common"] >= 100
    p1, p2, p3 = (points[initial["keep"]] for points in corrected)
    pose_keys = ("R2", "t2", "R3", "t3")
    result = JB.joint_reproj_ba(
        p1, p2, p3, intrinsics, *(initial[key] for key in pose_keys))
    assert result["ok"], result.get("reason")
    after = three_view_reproj_cost(
        {"12": (p1, p2), "13": (p1, p3)}, intrinsics,
        *(result[key] for key in pose_keys), (width, height))
    assert after["reproj_median_px"] < initial["reproj"]["reproj_median_px"]
    assert after["reproj_median_px"] < 2.0
