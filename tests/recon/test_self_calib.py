# -*- coding: utf-8 -*-
"""self_calib 测试：无先验内参下的焦距 f 与径向畸变 k1 自标定。"""
import numpy as np
import pytest

from lingshu.world.recon import distort_render as DR
from lingshu.world.recon.reconstruct import self_calib as SC


def test_self_calibrate_recovers_focal_and_k1_on_distorted_images():
    sc = DR.make_distorted_scene(
        seed=7, size=(640, 360), f_rel=0.60, k1=0.10, k2=-0.02,
        views=3, scatter=40, big_planes=False,
    )
    imgs = [(DR.render_scene(sc, k) * 255).astype(np.uint8) for k in range(3)]
    res = SC.self_calibrate_sequence(imgs, seed=0)
    assert res["ok"], res.get("reason")
    # 在无任何先验下，焦距与真值误差应在 15% 以内，k1 符号正确且重投影极低
    f_gt = float(sc["f"])
    assert abs(res["f_px"] - f_gt) / f_gt <= 0.15
    assert res["k1"] > 0.0
    assert res["rms_err_px"] <= 1.0


def test_self_calib_validates_inputs():
    with pytest.raises(SC.SelfCalibError):
        SC.self_calibrate_sequence([np.zeros((16, 16, 3), np.uint8)] * 2)



@pytest.fixture
def calibration_input(monkeypatch):
    from lingshu.world.recon.reconstruct.geometry import PinholeCamera

    width, height = 96, 72
    intrinsics = SC.T3.intrinsics(48.0, width, height)
    shifts = (np.zeros(3), np.array([-0.4, 0.0, 0.0]), np.array([0.0, -0.4, 0.0]))
    cameras = [
        PinholeCamera(K=intrinsics, R=np.eye(3), t=shift, image_size=(width, height))
        for shift in shifts
    ]
    points = np.random.default_rng(1541).uniform((-1, -1, 3), (1, 1, 5), (12, 3))
    tracks = [{i: camera.project(point)[:2] for i, camera in enumerate(cameras)} for point in points]
    initial = {
        "ok": True,
        "keep": np.ones(len(points), dtype=bool),
        "R2": np.eye(3), "R3": np.eye(3),
        "t2": shifts[1], "t3": shifts[2],
        "reproj": {"reproj_median_px": 0.0},
    }
    monkeypatch.setattr(SC, "build_feature_tracks", lambda *a, **kw: {"tracks": tracks})
    monkeypatch.setattr(SC, "joint_init_three_view", lambda *a, **kw: initial)
    return [np.zeros((height, width), dtype=np.uint8)] * 3


@pytest.mark.parametrize("rms", [None, float("inf")])
def test_self_calibration_requires_a_successful_finite_fit(calibration_input, monkeypatch, rms):
    def solve(intrinsics, rotations, translations, points, *args, **kwargs):
        if rms is None:
            return {"ok": False}
        return {"ok": True, "Rs": rotations, "ts": translations, "points_3d": points, "rms_err_px": rms}

    monkeypatch.setattr(SC, "sparse_bundle_adjust", solve)

    result = SC.self_calibrate_sequence(calibration_input, f_rel_grid=(0.5,), alt_iters=1)

    assert result["ok"] is False
    assert "K" not in result


def test_failed_calibration_iteration_keeps_last_verified_parameters(calibration_input, monkeypatch):
    iterations = iter(((50.0, 0.1, 0.1), (70.0, 0.3, 0.1)))
    monkeypatch.setattr(SC, "_refine_fk1_gn", lambda *a, **kw: next(iterations))
    attempts = []

    def solve(intrinsics, rotations, translations, points, *args, **kwargs):
        attempts.append(intrinsics[0, 0])
        if len(attempts) == 1:
            return {
                "ok": True, "Rs": rotations, "ts": translations, "points_3d": points,
                "rms_err_px": 0.25,
            }
        return {"ok": False}

    monkeypatch.setattr(SC, "sparse_bundle_adjust", solve)
    result = SC.self_calibrate_sequence(calibration_input, f_rel_grid=(0.5,), alt_iters=2)

    assert attempts == [50.0, 70.0]
    assert result["ok"]
    assert result["f_px"] == result["K"][0, 0] == 50.0
    assert result["k1"] == 0.1
    assert result["rms_err_px"] == 0.25
    points = np.array([[25.0, 50.0], [40.0, 10.0]])
    np.testing.assert_allclose(
        result["undistort_fn"](points),
        SC.make_radial_undistort(50.0, 48.0, 36.0, 0.1)(points),
    )
