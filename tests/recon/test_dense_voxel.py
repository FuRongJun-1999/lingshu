# -*- coding: utf-8 -*-
"""dense_voxel 测试：多视角剪影雕刻 IoU + 光度一致性 + WorldState 体素导出。"""
import math
import numpy as np
import pytest

from lingshu.world.recon import distort_render as DR, three_view as T3
from lingshu.world.recon.reconstruct import dense_voxel as DV, sfm as SFM
from lingshu.world.recon.worldstate import WorldState


def _rot_y(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def test_silhouette_voxel_carving_sphere_iou():
    w, h, f = 160, 120, 180.0
    K = T3.intrinsics(f, w, h)
    sphere_c = np.array([0.0, 0.0, 4.0])
    sphere_r = 0.75

    # 环形 8 台相机围绕球心观察
    poses = {}
    masks = []
    imgs = []
    yy, xx = np.mgrid[0:h, 0:w]
    for k in range(8):
        ang = k * 45.0
        R = _rot_y(ang)
        cam_pos = sphere_c + R.T @ np.array([0.0, 0.0, -4.0])
        t = -R @ cam_pos
        poses[k] = (R, t)

        # 解析光线-球面求交生成精确二值剪影与图像
        dx = (xx - w / 2.0) / f
        dy = (h / 2.0 - yy) / f
        dirs_cam = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
        dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        dirs_w = dirs_cam @ R  # cam->world is R^T, row-vec @ R
        oc = cam_pos - sphere_c
        b = np.einsum("ijk,k->ij", dirs_w, oc)
        c = float(np.dot(oc, oc) - sphere_r * sphere_r)
        hit = (b * b - c) >= 0.0
        masks.append(hit)
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[hit] = [200, 80, 60]
        imgs.append(img)

    res = DV.carve_voxel_grid(
        imgs, K, poses,
        bounds=([-1.0, -1.0, 3.0], [1.0, 1.0, 5.0]),
        resolution=24, masks=masks, min_views=6,
    )
    assert res["ok"]
    assert res["n_occupied"] > 0

    gt_dist = np.linalg.norm(res["centers"] - sphere_c[None, :], axis=1)
    gt_occ = (gt_dist <= sphere_r).reshape(24, 24, 24)
    iou = DV.voxel_iou(res["occupied"], gt_occ)
    assert iou >= 0.70

    ws = WorldState(tick=2)
    DV.voxel_surface_to_worldstate(res, ws, tick=2, max_voxels=80)
    assert 0 < ws.stats()["n_entities"] <= 80


def test_end_to_end_sfm_to_dense_voxel_worldstate():
    sc = DR.make_distorted_scene(
        seed=7, size=(640, 360), f_rel=0.60, k1=0.10, k2=-0.02,
        views=4, scatter=40, big_planes=False,
    )
    imgs = [(DR.render_scene(sc, k) * 255).astype(np.uint8) for k in range(4)]
    h, w = imgs[0].shape[:2]
    f = sc["f"]
    K = T3.intrinsics(f, w, h)

    def und(p):
        xn, yn = DR.undistort_to_normalized(
            p[:, 0], p[:, 1], f, w / 2.0, h / 2.0, sc["k1"], sc["k2"]
        )
        return np.column_stack([f * xn + w / 2.0, h / 2.0 - f * yn])

    sfm_res = SFM.reconstruct_sequence(imgs, K, undistort_fn=und, image_size=(w, h), seed=0)
    assert sfm_res["ok"]
    carve = DV.carve_voxel_grid(
        imgs, K, sfm_res["poses"],
        points_3d=sfm_res["points_3d"], resolution=20, min_views=3, max_color_std=30.0,
    )
    assert carve["ok"] and carve["n_surface"] > 0
    ws = WorldState(tick=0)
    DV.voxel_surface_to_worldstate(carve, ws, max_voxels=60)
    assert ws.stats()["n_entities"] > 0


def test_dense_voxel_validates_inputs():
    with pytest.raises(DV.DenseVoxelError):
        DV.carve_voxel_grid([], np.eye(3), {})
    with pytest.raises(DV.DenseVoxelError):
        DV.voxel_iou(np.zeros((2, 2, 2), bool), np.zeros((3, 3, 3), bool))
