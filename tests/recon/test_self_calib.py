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
