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


def _mini_carve_inputs():
    imgs = [np.full((16, 16, 3), 128, dtype=np.uint8) for _ in range(2)]
    K = np.array([[20.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]])
    poses = {
        0: (np.eye(3), np.zeros(3)),
        1: (np.eye(3), np.array([0.4, 0.0, 0.0])),
    }
    bounds = ([-0.5, -0.5, 2.0], [0.5, 0.5, 3.0])
    return imgs, K, poses, bounds


@pytest.mark.parametrize("bad_K", [
    np.eye(2),
    np.array([[0.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]]),
    np.array([[20.0, 0.0, 8.0], [0.0, -5.0, 8.0], [0.0, 0.0, 1.0]]),
    np.array([[np.nan, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]]),
    np.array([[20.0, 0.0, np.inf], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]]),
])
def test_carve_voxel_grid_rejects_invalid_intrinsics(bad_K):
    imgs, _, poses, bounds = _mini_carve_inputs()
    with pytest.raises(DV.DenseVoxelError):
        DV.carve_voxel_grid(imgs, bad_K, poses, bounds=bounds, resolution=4, min_views=1)


@pytest.mark.parametrize("kwargs", [
    {"resolution": 3},
    {"resolution": 0},
    {"resolution": True},
    {"resolution": 4.0},
    {"min_views": 0},
    {"min_views": -1},
    {"min_views": False},
    {"min_views": True},
    {"min_views": 2.0},
    {"max_color_std": -0.1},
    {"max_color_std": np.nan},
    {"max_color_std": np.inf},
    {"max_color_std": True},
])
def test_carve_voxel_grid_rejects_invalid_scalar_params(kwargs):
    imgs, K, poses, bounds = _mini_carve_inputs()
    with pytest.raises(DV.DenseVoxelError):
        DV.carve_voxel_grid(imgs, K, poses, bounds=bounds, **kwargs)


def test_carve_voxel_grid_accepts_ndarray_bounds_and_boundary_scalars():
    imgs, K, poses, bounds = _mini_carve_inputs()
    arr_bounds = np.asarray(bounds, dtype=np.float64)
    assert arr_bounds.shape == (2, 3)
    res = DV.carve_voxel_grid(
        imgs, K, poses, bounds=arr_bounds, resolution=4, min_views=1, max_color_std=0.0,
    )
    assert res["ok"] and res["n_occupied"] > 0


@pytest.mark.parametrize("bad_bounds", [
    ([1.0, 1.0, 3.0], [-1.0, -1.0, 2.0]),
    ([-0.5, -0.5, 2.0], [-0.5, 0.5, 3.0]),
    ([np.nan, -0.5, 2.0], [0.5, 0.5, 3.0]),
    ([0.0, 0.0, 2.0], [1.0, np.inf, 3.0]),
    ([0.0, 0.0], [1.0, 1.0]),
    np.zeros((3, 3)),
])
def test_carve_voxel_grid_rejects_invalid_bounds(bad_bounds):
    imgs, K, poses, _ = _mini_carve_inputs()
    with pytest.raises(DV.DenseVoxelError):
        DV.carve_voxel_grid(imgs, K, poses, bounds=bad_bounds, resolution=4, min_views=1)


def test_auto_bounds_validates_points_camera_centers_and_pad_ratio():
    pts = np.array([[0.0, 0.0, 2.0], [1.0, 1.0, 4.0]])
    bmin, bmax = DV._auto_bounds(pts, pad_ratio=0.0)
    assert np.all(bmax > bmin)

    for bad_pts in (
        np.array([[0.0, 0.0, 2.0]]),
        np.array([0.0, 0.0, 2.0]),
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.array([[0.0, np.nan, 2.0], [1.0, 1.0, 4.0]]),
    ):
        with pytest.raises(DV.DenseVoxelError):
            DV._auto_bounds(bad_pts)

    for bad_cc in (
        np.zeros((0, 3)),
        np.zeros((2, 2)),
        np.array([[0.0, np.inf, 0.0]]),
    ):
        with pytest.raises(DV.DenseVoxelError):
            DV._auto_bounds(pts, camera_centers=bad_cc)

    for bad_pad in (-0.1, np.nan, np.inf, True, False):
        with pytest.raises(DV.DenseVoxelError):
            DV._auto_bounds(pts, pad_ratio=bad_pad)


@pytest.mark.parametrize("bad_pose", [
    (np.diag([1.0, 1.0, -1.0]), np.zeros(3)),   # det = -1 reflection
    (2.0 * np.eye(3), np.zeros(3)),              # scaled R
    (np.diag([2.0, 0.5, 1.0]), np.zeros(3)),     # det = 1, non-orthogonal
    (np.eye(2), np.zeros(3)),                    # wrong R shape
    (np.eye(3), np.zeros(2)),                    # wrong t shape
    (np.array([[np.nan, 0, 0], [0, 1, 0], [0, 0, 1]]), np.zeros(3)),
    (np.eye(3), np.array([0.0, np.inf, 0.0])),
])
def test_carve_voxel_grid_rejects_invalid_used_poses(bad_pose):
    imgs, K, poses, bounds = _mini_carve_inputs()
    poses[1] = bad_pose
    with pytest.raises(DV.DenseVoxelError):
        DV.carve_voxel_grid(imgs, K, poses, bounds=bounds, resolution=4, min_views=1)


def test_carve_voxel_grid_skips_unused_out_of_range_view():
    imgs, K, poses, bounds = _mini_carve_inputs()
    poses_with_extra = dict(poses)
    poses_with_extra[99] = (np.diag([1.0, 1.0, -1.0]), np.zeros(3))
    res = DV.carve_voxel_grid(imgs, K, poses_with_extra, bounds=bounds, resolution=4, min_views=1)
    assert res["ok"] and res["n_occupied"] > 0


def test_carve_voxel_grid_validates_masks_length_and_shape():
    imgs, K, poses, bounds = _mini_carve_inputs()
    with pytest.raises(DV.DenseVoxelError):
        DV.carve_voxel_grid(
            imgs, K, poses, bounds=bounds, resolution=4, min_views=1,
            masks=[np.ones((16, 16), dtype=bool)],
        )
    with pytest.raises(DV.DenseVoxelError):
        DV.carve_voxel_grid(
            imgs, K, poses, bounds=bounds, resolution=4, min_views=1,
            masks=[np.ones((16, 16), dtype=bool), np.ones((8, 16), dtype=bool)],
        )


def test_voxel_surface_to_worldstate_validates_max_voxels_and_finiteness():
    imgs, K, poses, bounds = _mini_carve_inputs()
    carve = DV.carve_voxel_grid(imgs, K, poses, bounds=bounds, resolution=4, min_views=1)
    assert carve["n_surface"] > 0

    for bad_max in (0, -1, False, True, np.bool_(True), 2.0):
        with pytest.raises(DV.DenseVoxelError):
            DV.voxel_surface_to_worldstate(carve, WorldState(tick=0), max_voxels=bad_max)

    empty_carve = dict(carve, surface_mask=np.zeros_like(carve["surface_mask"]))
    with pytest.raises(DV.DenseVoxelError):
        DV.voxel_surface_to_worldstate(empty_carve, WorldState(tick=0), max_voxels=0)

    for key in ("mean_rgb", "centers", "voxel_size"):
        bad_carve = dict(carve)
        arr = np.array(carve[key], dtype=np.float64, copy=True)
        arr.ravel()[0] = np.nan
        bad_carve[key] = arr
        with pytest.raises(DV.DenseVoxelError):
            DV.voxel_surface_to_worldstate(bad_carve, WorldState(tick=0), max_voxels=5)

    bad_vsz = dict(carve, voxel_size=np.array([0.0, 0.1, 0.1]))
    with pytest.raises(DV.DenseVoxelError):
        DV.voxel_surface_to_worldstate(bad_vsz, WorldState(tick=0), max_voxels=5)

    ws = WorldState(tick=1)
    DV.voxel_surface_to_worldstate(carve, ws, max_voxels=1)
    assert ws.stats()["n_entities"] == 1
