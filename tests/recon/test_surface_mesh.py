# -*- coding: utf-8 -*-
"""surface_mesh 测试：体素表面提取、体积/面积精度与 OBJ 导出。"""
import numpy as np
import pytest

from lingshu.world.recon.reconstruct import dense_voxel as DV, surface_mesh as SM
from lingshu.world.recon.reconstruct.geometry import PinholeCamera


def test_extract_sphere_mesh_volume_and_obj():
    # 构造半径 0.75m 球体体素网格
    res = 24
    xs = np.linspace(-1.0, 1.0, res)
    gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
    occ = (gx ** 2 + gy ** 2 + gz ** 2) <= 0.75 ** 2

    mesh = SM.extract_surface_mesh(occ, ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]), smooth_iters=2)
    assert mesh["ok"]
    assert mesh["n_vertices"] > 100
    assert mesh["n_faces"] > 200
    # 球体理论体积 4/3 * pi * 0.75^3 ≈ 1.767
    assert abs(mesh["volume"] - 1.767) / 1.767 <= 0.25
    assert mesh["surface_area"] > 4.0

    obj_txt = SM.to_obj_string(mesh["vertices"], mesh["faces"])
    assert obj_txt.startswith("# lingshu.world.recon")
    assert "\nv " in obj_txt and "\nf " in obj_txt


def test_surface_mesh_validates_inputs():
    with pytest.raises(SM.SurfaceMeshError):
        SM.extract_surface_mesh(np.zeros((4, 4), bool), ([0, 0, 0], [1, 1, 1]))
    empty = SM.extract_surface_mesh(np.zeros((4, 4, 4), bool), ([0, 0, 0], [1, 1, 1]))
    assert empty["ok"] is False
    assert empty["n_faces"] == 0
