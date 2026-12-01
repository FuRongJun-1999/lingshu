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
