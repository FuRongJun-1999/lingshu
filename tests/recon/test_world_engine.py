# -*- coding: utf-8 -*-
"""world_engine 测试：端到端 4D 世界模型引擎全链路闭环。"""
import numpy as np
import pytest

from lingshu.world.recon import distort_render as DR, three_view as T3
from lingshu.world.recon.reconstruct.world_engine import WorldReconEngine, WorldReconEngineError


def test_world_recon_engine_full_pipeline():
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

    eye0 = np.asarray(sc["views"][0]["camera"]["extrinsics"]["eye"], float)
    eye1 = np.asarray(sc["views"][1]["camera"]["extrinsics"]["eye"], float)
    gt_baseline = float(np.linalg.norm(eye1 - eye0))

    engine = WorldReconEngine()
    out = engine.ingest_sequence(
        imgs, K, undistort_fn=und, image_size=(w, h),
        baseline_prior=("cam_0", "cam_1", gt_baseline),
        voxel_resolution=16, tick=0, t=0.0, seed=0,
    )
    assert out["ok"], out.get("reason")
    assert out["sfm"]["registered_views"] == [0, 1, 2, 3]
    assert out["sfm"]["median_err_px"] <= 1.0
    assert out["n_entities"] >= 1
    assert out["n_voxels_surface"] > 0
    assert out["n_mesh_faces"] > 0
    assert out["visibility"]["free_frac"] > 0.0

    # 验证米制尺度恢复后 cam_0 与 cam_1 基线长度精确等于 gt_baseline
    ws = out["worldstate"]
    c0 = np.asarray(ws.cameras["cam_0"]["extrinsics"]["eye"], float)
    c1 = np.asarray(ws.cameras["cam_1"]["extrinsics"]["eye"], float)
    assert abs(float(np.linalg.norm(c1 - c0)) - gt_baseline) < 1e-6

    # 验证前向预测与 NBV 推荐
    fut = engine.predict_future(0.5)
    assert fut.t == pytest.approx(0.5)
    nbv = engine.recommend_next_view(
        [(np.eye(3), np.zeros(3)), (np.eye(3), np.array([0.5, 0.0, 0.0]))],
        K, (w, h),
    )
    assert nbv["ok"] and nbv["best_index"] in (0, 1)


def test_world_recon_engine_validates_inputs():
    engine = WorldReconEngine()
    with pytest.raises(WorldReconEngineError):
        engine.ingest_sequence([np.zeros((32, 32, 3), dtype=np.uint8)] * 2, np.eye(3))
    with pytest.raises(WorldReconEngineError):
        engine.recommend_next_view([(np.eye(3), np.zeros(3))], np.eye(3), (64, 64))


@pytest.fixture
def known_sfm_geometry(monkeypatch):
    from lingshu.world.recon.reconstruct import world_engine

    poses = {
        0: (np.eye(3), np.zeros(3)),
        1: (np.eye(3), np.array([-1.0, 0.0, 0.0])),
        2: (np.eye(3), np.array([1.0, 0.0, 0.0])),
    }
    sfm = {
        "ok": True,
        "poses": poses,
        "points_3d": np.array([[-1.0, -0.5, 4.0], [1.0, 0.5, 6.0]]),
        "registered_views": [0, 1, 2],
        "n_points": 2,
        "median_err_px": 0.0,
        "rms_err_px": 0.0,
    }
    monkeypatch.setattr(world_engine, "reconstruct_sequence", lambda *a, **kw: dict(sfm))
    monkeypatch.setattr(world_engine, "lift_entities_from_sfm", lambda *a, **kw: {"n_entities": 0})
    images = [np.full((48, 64, 3), 128, dtype=np.uint8) for _ in poses]
    return world_engine, images, T3.intrinsics(30.0, 64, 48), poses


def test_dense_outputs_and_visibility_share_the_metric_world_frame(known_sfm_geometry, monkeypatch):
    world_engine, images, intrinsics, poses = known_sfm_geometry
    relative = WorldReconEngine()
    relative.ingest_sequence(images, intrinsics, voxel_resolution=6)
    real_visibility = world_engine.compute_visibility_grid
    visibility_inputs = []

    def observe_visibility(occupied, bounds, camera, positions, size):
        visibility_inputs.append((bounds, positions))
        return real_visibility(occupied, bounds, camera, positions, size)

    monkeypatch.setattr(world_engine, "compute_visibility_grid", observe_visibility)
    metric = WorldReconEngine()
    scale = 2.5
    result = metric.ingest_sequence(
        images, intrinsics, voxel_resolution=6,
        baseline_prior=("cam_0", "cam_1", scale),
    )

    assert result["scale_used"] == pytest.approx(scale)
    for key in ("bounds", "centers", "voxel_size"):
        np.testing.assert_allclose(
            metric.last_voxels[key], np.asarray(relative.last_voxels[key]) * scale,
        )
    np.testing.assert_array_equal(metric.last_voxels["occupied"], relative.last_voxels["occupied"])
    np.testing.assert_allclose(
        metric.last_mesh["vertices"], relative.last_mesh["vertices"] * scale, atol=1e-12,
    )
    bounds, metric_poses = visibility_inputs[0]
    np.testing.assert_allclose(bounds, metric.last_voxels["bounds"])
    for view, (rotation, translation) in poses.items():
        np.testing.assert_allclose(metric_poses[view][0], rotation)
        np.testing.assert_allclose(metric_poses[view][1], translation * scale)
        np.testing.assert_allclose(metric.last_sfm["poses"][view][1], translation)


def test_failed_ingest_preserves_artifacts_from_last_success(known_sfm_geometry):
    from lingshu.world.recon.reconstruct.metric_scale import MetricScaleError

    _, images, intrinsics, _ = known_sfm_geometry
    engine = WorldReconEngine()
    engine.ingest_sequence(images, intrinsics, voxel_resolution=6)
    names = ("last_sfm", "last_voxels", "last_mesh", "last_visibility", "last_worldstate")
    before = {name: getattr(engine, name) for name in names}

    with pytest.raises(MetricScaleError):
        engine.ingest_sequence(
            images, intrinsics, voxel_resolution=6,
            baseline_prior=("cam_0", "missing", 2.5),
        )

    assert all(getattr(engine, name) is before[name] for name in names)


def test_navigation_volume_includes_registered_cameras_and_reuses_metric_bounds(known_sfm_geometry):
    _, images, intrinsics, poses = known_sfm_geometry
    engine = WorldReconEngine()
    options = dict(voxel_resolution=6, baseline_prior=("cam_0", "cam_1", 2.5))
    engine.ingest_sequence(images, intrinsics, **options)
    assert engine.last_voxels["bounds"][0][2] > 0
    engine.ingest_sequence(images, intrinsics, include_camera_centers=True, **options)
    bounds = np.array(engine.last_voxels["bounds"])
    for rotation, translation in poses.values():
        center = -rotation.T @ translation * 2.5
        assert np.all((bounds[0] < center) & (center < bounds[1]))
    engine.ingest_sequence(images, intrinsics, voxel_bounds=bounds, **options)
    np.testing.assert_allclose(engine.last_voxels["bounds"], bounds)
    with pytest.raises(WorldReconEngineError):
        engine.ingest_sequence(images, intrinsics, voxel_bounds=bounds[::-1], **options)
