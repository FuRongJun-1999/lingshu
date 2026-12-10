# -*- coding: utf-8 -*-
"""metric_scale 测试：多源尺度恢复、融合一致性检验与 WorldState 米制缩放。"""
import numpy as np
import pytest

from lingshu.world.recon import contracts as C
from lingshu.world.recon.reconstruct import metric_scale as MS
from lingshu.world.recon.worldstate import WorldState


def _sample_ws(scale_inv: float = 0.25) -> WorldState:
    ws = WorldState(tick=0)
    intr = {"fx": 400.0, "fy": 400.0, "cx": 320.0, "cy": 180.0, "image_size": [640.0, 360.0]}
    ws.add_camera("cam_0", {
        "schema": C.SCHEMA_CAM, "pose_source": "estimated", "residual_px": 0.4,
        "intrinsics": intr, "extrinsics": {"eye": [0.0, 0.0, 0.0]},
        "basis": np.eye(3).tolist(), "coordinate_frame": "ref_camera",
    })
    ws.add_camera("cam_1", {
        "schema": C.SCHEMA_CAM, "pose_source": "estimated", "residual_px": 0.4,
        "intrinsics": intr, "extrinsics": {"eye": [1.0, 0.0, 0.0]},
        "basis": np.eye(3).tolist(), "coordinate_frame": "ref_camera",
    })
    ws.add("object", (0.0, 0.0, 5.0 * scale_inv), (1.0 * scale_inv, 0.5 * scale_inv, 0.5 * scale_inv),
           eid="box_0", kind="inferred", confidence=0.8)
    ws.add("object", (2.0 * scale_inv, 0.0, 5.0 * scale_inv), (0.4 * scale_inv, 0.4 * scale_inv, 0.4 * scale_inv),
           eid="box_1", kind="inferred", confidence=0.8)
    ws.relate("box_0", "box_1", kind="adjacent", weight=0.7)
    return ws


def test_metric_scale_recovery_and_apply():
    # 真值尺度 s = 4.0（cam_0 到 cam_1 真实基线 4.0m，box_0 真实最大边 1.0m）
    ws = _sample_ws(scale_inv=0.25)
    s_base = MS.scale_from_baseline(ws, "cam_0", "cam_1", baseline_m=4.0)
    s_ent = MS.scale_from_entity_size(ws, "box_0", known_max_dim_m=1.0)
    assert abs(s_base - 4.0) < 1e-6
    assert abs(s_ent - 4.0) < 1e-6

    fused = MS.fuse_scale_estimates([("baseline", s_base, 2.0), ("entity", s_ent, 1.0)])
    assert fused["ok"] and fused["consistent"]
    assert abs(fused["scale"] - 4.0) < 1e-6

    ws_m = MS.apply_metric_scale(ws, fused["scale"])
    assert ws_m.cameras["cam_1"]["extrinsics"]["eye"] == pytest.approx([4.0, 0.0, 0.0])
    assert ws_m.entity("box_0")["attrs"]["metric_scale"] == pytest.approx(4.0)
    assert ws_m.entity("box_0")["geometry"]["size"] == pytest.approx([1.0, 0.5, 0.5])
    assert len(ws_m.relations) == 1


def test_metric_scale_detects_inconsistent_sources_and_bad_inputs():
    fused = MS.fuse_scale_estimates([("a", 1.0, 1.0), ("b", 5.0, 1.0)], max_spread_ratio=2.0)
    assert fused["ok"] and fused["consistent"] is False
    ws = _sample_ws()
    with pytest.raises(MS.MetricScaleError):
        MS.scale_from_baseline(ws, "cam_0", "cam_1", baseline_m=-1.0)
    with pytest.raises(MS.MetricScaleError):
        MS.apply_metric_scale(ws, 0.0)


@pytest.mark.parametrize(
    "bad_val",
    [float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), "1.0", None],
)
def test_metric_scale_rejects_non_finite_and_bool_scalars(bad_val):
    ws = _sample_ws()
    with pytest.raises(MS.MetricScaleError):
        MS.scale_from_baseline(ws, "cam_0", "cam_1", baseline_m=bad_val)
    with pytest.raises(MS.MetricScaleError):
        MS.scale_from_entity_size(ws, "box_0", known_max_dim_m=bad_val)
    with pytest.raises(MS.MetricScaleError):
        MS.apply_metric_scale(ws, bad_val)
    with pytest.raises(MS.MetricScaleError):
        MS.fuse_scale_estimates([("a", 1.0, 1.0)], max_spread_ratio=bad_val)


@pytest.mark.parametrize(
    "bad_val",
    [float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), "1.0", None],
)
def test_fuse_scale_estimates_excludes_non_finite_and_bool_entries(bad_val, recwarn):
    only_bad_scale = MS.fuse_scale_estimates([("bad_s", bad_val, 1.0)])
    assert only_bad_scale["ok"] is False

    only_bad_weight = MS.fuse_scale_estimates([("bad_w", 2.0, bad_val)])
    assert only_bad_weight["ok"] is False

    mixed = MS.fuse_scale_estimates([
        ("bad_s", bad_val, 1.0),
        ("bad_w", 2.0, bad_val),
        ("good", 4.0, 1.0),
    ])
    assert mixed["ok"] is True
    assert mixed["scale"] == pytest.approx(4.0)
    assert [src["name"] for src in mixed["sources"]] == ["good"]
    assert len(recwarn) == 0
