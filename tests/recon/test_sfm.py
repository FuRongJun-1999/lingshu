# -*- coding: utf-8 -*-
"""sfm 测试：N 视图增量式 SfM + Schur 补稀疏 BA + WorldState 导出。"""
import numpy as np
import pytest

from lingshu.world.recon import distort_render as DR, three_view as T3
from lingshu.world.recon.eval_recon import alignment_report
from lingshu.world.recon.reconstruct import sfm as SFM


def test_sfm_six_views_distorted_sequence_and_worldstate():
    sc = DR.make_distorted_scene(
        seed=7, size=(640, 360), f_rel=0.60, k1=0.10, k2=-0.02,
        views=6, scatter=40, big_planes=False,
    )
    imgs = [(DR.render_scene(sc, k) * 255).astype(np.uint8) for k in range(6)]
    h, w = imgs[0].shape[:2]
    f = sc["f"]
    K = T3.intrinsics(f, w, h)

    def und(p):
        xn, yn = DR.undistort_to_normalized(
            p[:, 0], p[:, 1], f, w / 2.0, h / 2.0, sc["k1"], sc["k2"]
        )
        return np.column_stack([f * xn + w / 2.0, h / 2.0 - f * yn])

    res = SFM.reconstruct_sequence(imgs, K, undistort_fn=und, image_size=(w, h), seed=0)
    assert res["ok"], res.get("reason")
    assert res["registered_views"] == [0, 1, 2, 3, 4, 5]
    assert res["n_points"] >= 100
    assert res["median_err_px"] <= 1.0

    gt_eyes = np.asarray([v["camera"]["extrinsics"]["eye"] for v in sc["views"]], float)
    sim = alignment_report(res["camera_centers"], gt_eyes, with_scale=True)
    assert sim["rmse_m"] is not None and sim["rmse_m"] <= 0.05

    ws = SFM.sfm_to_worldstate(res, K, (w, h), tick=5)
    assert len(ws.cameras) == 6
    assert ws.stats()["n_entities"] > 0
    doc = ws.to_doc()
    assert doc["tick"] == 5


def test_sfm_validates_inputs():
    with pytest.raises(SFM.SfMError):
        SFM.reconstruct_sequence([np.zeros((32, 32, 3), dtype=np.uint8)] * 2, np.eye(3))
    with pytest.raises(SFM.SfMError):
        SFM.sfm_to_worldstate({"ok": False, "reason": "fail"}, np.eye(3), (64, 64))
