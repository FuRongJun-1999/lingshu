# -*- coding: utf-8 -*-
"""temporal_world 测试：4D 实体跨帧追踪、速度收敛与前向预测。"""
import numpy as np
import pytest

from lingshu.world.recon.reconstruct import temporal_world as TW
from lingshu.world.recon.worldstate import WorldState


def test_temporal_tracker_estimates_velocity_and_predicts_future():
    tracker = TW.TemporalWorldTracker(alpha=0.7, beta=0.45, max_match_dist=1.5)
    v_true = np.array([1.2, 0.0, -0.4])
    p0 = np.array([0.0, 0.0, 5.0])

    # 连续 5 帧匀速运动观测（dt = 0.2s）
    for k in range(5):
        t = k * 0.2
        ws = WorldState(tick=k, tick_hz=5.0, t=t)
        pos = p0 + v_true * t
        ws.add("object", (float(pos[0]), float(pos[1]), float(pos[2])),
               (0.4, 0.4, 0.4), eid="obs_0", kind="observed",
               provenance=[{"view_id": "cam_0"}],
               color=(200, 60, 60), confidence=0.8)
        state = tracker.update(ws)

    assert state.stats()["n_entities"] == 1
    ent = state.entities[0]
    assert ent["evidence"]["verification"] == "strong"
    v_est = np.asarray(ent["attrs"]["velocity"], float)
    assert float(np.linalg.norm(v_est - v_true)) <= 0.25

    # 前向预测 1.0 秒后位置
    fut = tracker.predict(1.0)
    assert fut.tick == 9
    c_fut = np.asarray(fut.entities[0]["geometry"]["center"], float)
    c_gt = p0 + v_true * (4 * 0.2 + 1.0)
    assert float(np.linalg.norm(c_fut - c_gt)) <= 0.30


def test_temporal_tracker_decays_missing_entities_and_validates():
    tracker = TW.TemporalWorldTracker(decay=0.3, min_confidence=0.2)
    with pytest.raises(TW.TemporalWorldError):
        tracker.predict(1.0)
    ws0 = WorldState(tick=0, t=0.0)
    ws0.add("object", (0.0, 0.0, 3.0), (0.3, 0.3, 0.3), kind="inferred", confidence=0.5)
    tracker.update(ws0)
    # 下一帧空观测，置信度 0.5*0.3=0.15 < 0.2 被淘汰
    ws1 = WorldState(tick=1, t=0.5)
    state = tracker.update(ws1)
    assert state.stats()["n_entities"] == 0
