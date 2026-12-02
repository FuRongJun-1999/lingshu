# -*- coding: utf-8 -*-
"""active_mapping 测试：多步 NBV 主动探索闭环与未知空间收敛。"""
import numpy as np
import pytest

from lingshu.world.recon import distort_render as DR, three_view as T3
from lingshu.world.recon.reconstruct import active_mapping as AM


def _R_from_cam(cam):
    ext = cam["extrinsics"]
    cols = [
        np.asarray(
            DR._rotation_inverse(
                *e, ext["yaw_deg"], ext["pitch_deg"], ext.get("roll_deg", 0.0)
            )
        )
        for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    ]
    return np.column_stack(cols).T


def test_active_exploration_reduces_unknown_and_grows_map():
    sc = DR.make_distorted_scene(
        seed=7, size=(640, 360), f_rel=0.60, k1=0.10, k2=-0.02,
        views=6, scatter=40, big_planes=False,
    )
    all_imgs = [(DR.render_scene(sc, k) * 255).astype(np.uint8) for k in range(6)]
    h, w = all_imgs[0].shape[:2]
    f = sc["f"]
    K = T3.intrinsics(f, w, h)

    def und(p):
        xn, yn = DR.undistort_to_normalized(
            p[:, 0], p[:, 1], f, w / 2.0, h / 2.0, sc["k1"], sc["k2"]
        )
        return np.column_stack([f * xn + w / 2.0, h / 2.0 - f * yn])

    # 将视图 0, 1 相对位姿定为参考尺度，构造候选视角 3, 4, 5（在初始相机系下）
    Rc = [_R_from_cam(v["camera"]) for v in sc["views"]]
    eyes = [np.asarray(v["camera"]["extrinsics"]["eye"], float) for v in sc["views"]]
    R0 = Rc[0]
    b01 = float(np.linalg.norm(eyes[1] - eyes[0]))
    cand_indices = [3, 4, 5]
    cand_poses = []
    for vi in cand_indices:
        Ri = Rc[vi] @ R0.T
        ti = -Ri @ ((eyes[vi] - eyes[0]) / max(b01, 1e-9))
        cand_poses.append((Ri, ti))

    res = AM.run_active_exploration(
        all_imgs[:3],
        cand_poses,
        observe_fn=lambda idx: all_imgs[cand_indices[idx]],
        K=K,
        undistort_fn=und,
        image_size=(w, h),
        max_steps=2,
        voxel_resolution=16,
        seed=0,
    )
    assert res["ok"], res.get("reason")
    assert len(res["history"]) == 3
    # 探索后未知空间占比下降（或自由空间增加），3D 地标点显著增长
    assert res["unknown_after"] <= res["unknown_before"]
    assert res["points_after"] > res["points_before"]


def test_active_mapping_validates_inputs():
    with pytest.raises(AM.ActiveMappingError):
        AM.run_active_exploration([np.zeros((16, 16, 3), np.uint8)] * 2, [(np.eye(3), np.zeros(3))], lambda i: None, np.eye(3))



@pytest.mark.parametrize("max_steps", [0, 1])
def test_mapping_requires_visibility_before_reporting_success_or_observing(monkeypatch, max_steps):
    class SparseOnlyEngine(AM.WorldReconEngine):
        def ingest_sequence(self, *args, **kwargs):
            return {"ok": True, "sfm": {"n_points": 20}, "n_entities": 0, "visibility": None}

    def unexpected_observation(index):
        pytest.fail("A new observation requires a valid visibility grid")

    monkeypatch.setattr(AM, "WorldReconEngine", SparseOnlyEngine)
    images = [np.zeros((16, 16, 3), dtype=np.uint8)] * 3
    poses = [(np.eye(3), np.zeros(3))]
    result = AM.run_active_exploration(
        images, poses, unexpected_observation, np.eye(3), max_steps=max_steps,
    )

    assert result["ok"] is False
    assert result["history"] == []
    assert result["reason"]
