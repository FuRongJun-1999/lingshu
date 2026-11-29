# -*- coding: utf-8 -*-
"""distort_render 测试：渲染器 / 畸变 / 真值 的自洽性守卫。

★ 重点不是「图好看」，而是**渲染与真值必须同一套相机模型**：
  若渲染用的畸变与 `scenes.project` 不一致，GT 就永远错，
  下游再怎么调都救不回来 —— v0.36 之前的所有真实域读数正死在同类前提上。
"""
import os
import sys

import numpy as np


from lingshu.world.recon import distort_render as DR                 # noqa: E402
from lingshu.world.recon import scenes as S                          # noqa: E402
from lingshu.world.recon.reconstruct.geometry import PinholeCamera   # noqa: E402


def _scene(seed=7, scatter=0):
    return DR.make_distorted_scene(seed=seed, size=(320, 180), f_rel=0.60,
                                   k1=0.10, k2=-0.02, views=3, scatter=scatter)


def test_camera_doc_has_p2_shape():
    cam = DR.camera_doc((0.0, 1.0, 0.0), 0.0, 0.0, 200.0, (320, 180),
                        k1=0.1, k2=-0.02)
    assert cam["schema"] == "camera/1"
    assert cam["intrinsics"]["fx"] == 200.0
    assert cam["intrinsics"]["distortion"]["k"] == [0.1, -0.02]


def test_undistort_is_inverse_of_scenes_project():
    """★ 畸变逆解必须与 scenes.project 的正向公式互逆（<1e-3 px）。"""
    sc = _scene()
    cam = sc["views"][1]["camera"]
    f = sc["f"]
    w, h = sc["size"]
    cam0 = {**cam, "intrinsics": {k: v for k, v in cam["intrinsics"].items()
                                  if k != "distortion"}}
    for P in [(0.0, 1.0, 8.0), (-0.7, 1.2, 5.0), (1.1, 0.6, 6.5)]:
        a = S.project(cam, P, w, h)
        b = S.project(cam0, P, w, h)
        xn, yn = DR.undistort_to_normalized(np.array([a[0]]), np.array([a[1]]),
                                           f, w / 2.0, h / 2.0, 0.10, -0.02)
        u = f * float(xn[0]) + w / 2.0
        v = h / 2.0 - f * float(yn[0])
        assert abs(u - b[0]) < 1e-3 and abs(v - b[1]) < 1e-3


def test_no_distortion_is_identity():
    u = np.array([10.0, 100.0, 300.0])
    v = np.array([5.0, 90.0, 170.0])
    xn, yn = DR.undistort_to_normalized(u, v, 200.0, 160.0, 90.0, 0.0, 0.0)
    assert np.allclose(xn, (u - 160.0) / 200.0)
    assert np.allclose(yn, (90.0 - v) / 200.0)


def test_render_shape_and_range():
    sc = _scene()
    im = DR.render_scene(sc, 0)
    h, w = sc["size"][1], sc["size"][0]
    assert im.shape == (h, w, 3)
    assert float(im.min()) >= 0.0 and float(im.max()) <= 1.0
    assert np.isfinite(im).all()


def test_render_is_deterministic_by_seed():
    a = DR.render_scene(_scene(seed=11), 0)
    b = DR.render_scene(_scene(seed=11), 0)
    c = DR.render_scene(_scene(seed=12), 0)
    assert np.array_equal(a, b), "同 seed 必须逐位相同"
    assert not np.array_equal(a, c), "换 seed 必须变"


def test_views_differ_has_parallax():
    sc = _scene()
    i0, i1 = DR.render_scene(sc, 0), DR.render_scene(sc, 1)
    assert float(np.abs(i0 - i1).mean()) > 0.01, "两视角几乎相同 ⇒ 没有基线"


def test_pinhole_camera_agrees_with_scenes():
    """★ 渲染器的相机与 PinholeCamera 必须同一套约定（真值才可用）。

    ★ 为什么不用 gt_correspondences 的索引：它会**跳过出框的点**，
      下标与 quad 角点顺序不再一一对应（写测试时踩过：比到了另一个点，差 160 px）。
    """
    sc = _scene()
    f = sc["f"]
    w, h = sc["size"]
    cam = sc["views"][0]["camera"]
    cols = [np.asarray(DR._rotation_inverse(*e, cam["extrinsics"]["yaw_deg"],
                                             cam["extrinsics"]["pitch_deg"], 0.0))
            for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    R = np.column_stack(cols).T
    eye = np.asarray(cam["extrinsics"]["eye"], float)
    K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])
    pc = PinholeCamera(K=K, R=R, t=-R @ eye, image_size=(w, h))
    cam0 = {**cam, "intrinsics": {k: v for k, v in cam["intrinsics"].items()
                                  if k != "distortion"}}
    for P in [(0.0, 1.0, 8.0), (-0.7, 1.2, 5.0), (1.1, 0.6, 6.5)]:
        b = S.project(cam0, P, w, h)
        proj = pc.project(np.asarray(P, float))
        if b is None or proj is None:
            continue
        assert abs(b[0] - proj[0]) < 1e-6 and abs(b[1] - proj[1]) < 1e-6


def test_scatter_adds_quads():
    a = len(_scene(scatter=0)["quads"])
    b = len(_scene(scatter=6)["quads"])
    assert b == a + 6


def test_ray_directions_are_unit():
    cam = DR.camera_doc((0.0, 1.0, 0.0), 5.0, -2.0, 200.0, (160, 90),
                        k1=0.1, k2=-0.02)
    d = DR.rays_for_pixels(cam, (160, 90))
    assert np.allclose(np.linalg.norm(d, axis=-1), 1.0, atol=1e-9)
