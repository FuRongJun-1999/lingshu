# -*- coding: utf-8 -*-
"""entity_lift 测试：DBSCAN 空间聚类 + 多视角外观采样 + WorldState 实体建图。"""
import numpy as np
import pytest

from lingshu.world.recon import distort_render as DR, three_view as T3
from lingshu.world.recon.reconstruct import entity_lift as EL, sfm as SFM
from lingshu.world.recon.worldstate import WorldState


def test_dbscan_separates_clusters_and_filters_noise():
    rng = np.random.default_rng(0)
    c1 = rng.normal([0.0, 0.0, 5.0], 0.08, (20, 3))
    c2 = rng.normal([2.0, 0.0, 6.0], 0.08, (20, 3))
    c3 = rng.normal([-1.5, 1.0, 7.0], 0.08, (20, 3))
    noise = np.array([[10.0, 10.0, 20.0], [-10.0, -5.0, 15.0]])
    pts = np.vstack([c1, c2, c3, noise])
    res = EL.cluster_points_dbscan(pts, eps=0.5, min_samples=5)
    assert res["n_clusters"] == 3
    assert int((res["labels"] == -1).sum()) == 2


def test_lift_entities_and_populate_worldstate():
    rng = np.random.default_rng(1)
    c1 = rng.normal([-0.8, 0.0, 5.0], 0.08, (25, 3))
    c2 = rng.normal([0.8, 0.0, 5.0], 0.08, (25, 3))
    pts = np.vstack([c1, c2])
    K = T3.intrinsics(400.0, 320.0, 240.0)
    img = np.full((240, 320, 3), 200, dtype=np.uint8)
    img[:, :160] = [220, 40, 40]   # 左半屏红色
    img[:, 160:] = [40, 180, 60]   # 右半屏绿色
    sfm_mock = {
        "ok": True,
        "points_3d": pts,
        "poses": {
            0: (np.eye(3), np.zeros(3)),
            1: (np.eye(3), np.array([0.2, 0.0, 0.0])),
            2: (np.eye(3), np.array([0.4, 0.0, 0.0])),
        },
    }
    lifted = EL.lift_entities_from_sfm(sfm_mock, K, (320.0, 240.0), images=[img, img, img], eps=0.5)
    assert lifted["n_entities"] == 2
    colors = {e["eid"]: e["color"] for e in lifted["entities"]}
    # 验证两个实体分别采到了红/绿主色
    reds = [c[0] for c in colors.values() if c is not None]
    greens = [c[1] for c in colors.values() if c is not None]
    assert max(reds) > 180 and max(greens) > 150

    ws = WorldState(tick=1)
    EL.populate_worldstate_entities(ws, lifted, tick=1, adjacent_factor=10.0)
    assert ws.stats()["n_entities"] == 2
    assert len(ws.relations) == 1


def test_end_to_end_sfm_lift_to_worldstate():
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

    res = SFM.reconstruct_sequence(imgs, K, undistort_fn=und, image_size=(w, h), seed=0)
    assert res["ok"], res.get("reason")
    ws = SFM.sfm_to_worldstate(res, K, (w, h), images=imgs, lift_entities=True)
    assert len(ws.cameras) == 4
    assert ws.stats()["n_entities"] >= 1
    assert ws.entities[0]["appearance"]["color"] is not None


def test_entity_lift_validates_inputs():
    with pytest.raises(EL.EntityLiftError):
        EL.cluster_points_dbscan(np.zeros((3, 2)))
    with pytest.raises(EL.EntityLiftError):
        EL.lift_entities_from_sfm({"ok": False, "reason": "bad"}, np.eye(3), (64, 64))
