# -*- coding: utf-8 -*-
"""Fail-closed guards for lingshu.world.world3d Camera3D and World3D screen bounds."""
from __future__ import annotations

import pytest

from lingshu.world.world3d import (
    MAX_SCREEN_DIM,
    Camera3D,
    CameraMetaError,
    World3D,
    _meta_number,
    _meta_positive_int,
)

_BASE_META = {
    "fov_deg": 60.0,
    "cx": 0.0,
    "cy": 1.2,
    "cz": -4.0,
    "yaw": 0.0,
    "pitch": 0.0,
}


def _det3(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _ortho_err(m):
    return max(
        abs(sum(m[i][k] * m[j][k] for k in range(3)) - (1.0 if i == j else 0.0))
        for i in range(3)
        for j in range(3)
    )


# ---------------------------------------------------------------------------
# Positive controls / roundtrips
# ---------------------------------------------------------------------------


def test_positive_from_meta_so3_basis_roundtrip():
    cam0 = Camera3D.from_look_at((2.0, 1.8, -3.5), (0.0, 0.5, 1.0), up=(0.0, 1.0, 0.0), fov_deg=55.0)
    assert abs(_det3(cam0.basis) - 1.0) < 1e-12
    assert _ortho_err(cam0.basis) < 1e-12

    restored = Camera3D.from_meta(cam0.to_meta(), strict=True)
    pt = (0.4, 0.7, 1.2)
    px = restored.project(pt, 800, 600)
    assert px is not None
    back = restored.unproject(px[0], px[1], restored.depth_of(pt), 800, 600)
    assert back == pytest.approx(pt, abs=1e-11)


def test_positive_frame_object_roundtrip():
    cam = Camera3D.frame_object(
        (0.5, 1.0, -0.5),
        1.2,
        fov_deg=45.0,
        azimuth_deg=35.0,
        elevation_deg=25.0,
        margin=1.35,
        screen=(640, 480),
    )
    assert cam.basis is not None
    assert abs(_det3(cam.basis) - 1.0) < 1e-12
    assert _ortho_err(cam.basis) < 1e-12
    px = cam.project((0.5, 1.0, -0.5), 640, 480)
    assert px == pytest.approx((320.0, 240.0), abs=1e-9)


def test_positive_screen_dim_boundaries():
    World3D._check_screen_dim(1, 1)
    World3D._check_screen_dim(800, 600)
    World3D._check_screen_dim(MAX_SCREEN_DIM, MAX_SCREEN_DIM)
    with pytest.raises(ValueError, match="#416"):
        World3D._check_screen_dim(MAX_SCREEN_DIM + 1, 1)


# ---------------------------------------------------------------------------
# Camera3D.from_meta SO(3) basis and overflow guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_basis",
    [
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],  # reflection (det=-1, R*R^T=I)
        [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],    # scaled
        [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],    # shear (det=1, non-orthogonal)
        [[1.0 + 2e-5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],    # swap rows (det=-1)
    ],
)
def test_from_meta_rejects_non_so3_basis(bad_basis):
    meta = dict(_BASE_META, basis=bad_basis)
    with pytest.raises(CameraMetaError):
        Camera3D.from_meta(meta, strict=True)


@pytest.mark.parametrize("bad_val", [10**400, -10**400, True, False, float("nan"), float("inf")])
def test_meta_helpers_reject_overflow_bool_and_nonfinite_with_camera_meta_error(bad_val):
    with pytest.raises(CameraMetaError):
        _meta_number(bad_val, "field")
    with pytest.raises(CameraMetaError):
        _meta_positive_int(bad_val, "screen_w")


def test_from_meta_rejects_overflow_int_without_bare_overflow_error():
    meta = dict(_BASE_META, cx=10**400)
    with pytest.raises(CameraMetaError):
        Camera3D.from_meta(meta, strict=True)
    meta_basis = dict(
        _BASE_META,
        basis=[[10**400, 0, 0], [0, 1, 0], [0, 0, 1]],
    )
    with pytest.raises(CameraMetaError):
        Camera3D.from_meta(meta_basis, strict=True)


# ---------------------------------------------------------------------------
# Camera3D.from_look_at guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_vec",
    [
        (float("nan"), 0.0, 0.0),
        (0.0, float("inf"), 0.0),
        (0.0, 0.0, float("-inf")),
        (True, 0.0, 0.0),
        (0.0, False, 0.0),
        (10**400, 0.0, 0.0),
        (0.0, 0.0),
        "123",
        123,
    ],
)
def test_from_look_at_rejects_invalid_vectors(bad_vec):
    with pytest.raises(ValueError):
        Camera3D.from_look_at(bad_vec, (0.0, 0.0, 1.0))
    with pytest.raises(ValueError):
        Camera3D.from_look_at((0.0, 0.0, 0.0), bad_vec)
    with pytest.raises(ValueError):
        Camera3D.from_look_at((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), up=bad_vec)


@pytest.mark.parametrize(
    "bad_fov",
    [0.0, -10.0, 180.0, 270.0, float("nan"), float("inf"), float("-inf"), True, False, 10**400],
)
def test_from_look_at_rejects_invalid_fov(bad_fov):
    with pytest.raises(ValueError):
        Camera3D.from_look_at((0.0, 0.0, -5.0), (0.0, 0.0, 0.0), fov_deg=bad_fov)


def test_from_look_at_rejects_overflowing_difference():
    with pytest.raises(ValueError):
        Camera3D.from_look_at((-1e308, 0.0, 0.0), (1e308, 0.0, 0.0))


# ---------------------------------------------------------------------------
# Camera3D.frame_object guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_fov",
    [0.0, -1.0, 180.0, 240.0, float("nan"), float("inf"), float("-inf"), True, False, 10**400],
)
def test_frame_object_rejects_invalid_fov_without_zero_division(bad_fov):
    with pytest.raises(ValueError) as exc_info:
        Camera3D.frame_object((0.0, 0.0, 0.0), 1.0, fov_deg=bad_fov)
    assert not isinstance(exc_info.value, ZeroDivisionError)


@pytest.mark.parametrize(
    "bad_pos",
    [0.0, -0.5, float("nan"), float("inf"), float("-inf"), True, False, 10**400],
)
def test_frame_object_rejects_invalid_radius_and_margin(bad_pos):
    with pytest.raises(ValueError):
        Camera3D.frame_object((0.0, 0.0, 0.0), bad_pos)
    with pytest.raises(ValueError):
        Camera3D.frame_object((0.0, 0.0, 0.0), 1.0, margin=bad_pos)


@pytest.mark.parametrize(
    "bad_angle",
    [float("nan"), float("inf"), float("-inf"), True, False, 10**400],
)
def test_frame_object_rejects_invalid_angles(bad_angle):
    with pytest.raises(ValueError):
        Camera3D.frame_object((0.0, 0.0, 0.0), 1.0, azimuth_deg=bad_angle)
    with pytest.raises(ValueError):
        Camera3D.frame_object((0.0, 0.0, 0.0), 1.0, elevation_deg=bad_angle)


@pytest.mark.parametrize(
    "bad_center",
    [(float("nan"), 0.0, 0.0), (True, 0.0, 0.0), (10**400, 0.0, 0.0), (0.0, 0.0)],
)
def test_frame_object_rejects_invalid_center(bad_center):
    with pytest.raises(ValueError):
        Camera3D.frame_object(bad_center, 1.0)


@pytest.mark.parametrize(
    "bad_screen",
    [(0, 100), (-1, 100), (True, 100), (float("nan"), 100), (100,)],
)
def test_frame_object_rejects_invalid_screen(bad_screen):
    with pytest.raises(ValueError):
        Camera3D.frame_object((0.0, 0.0, 0.0), 1.0, screen=bad_screen)


# ---------------------------------------------------------------------------
# World3D._check_screen_dim guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sw,sh",
    [
        (0, 100),
        (100, 0),
        (-1, 100),
        (100, -1),
        (True, 100),
        (100, False),
        (float("nan"), 100),
        (100, float("inf")),
        (100.5, 100),
        (100.0, 100),
        ("800", 600),
        (None, 600),
    ],
)
def test_check_screen_dim_rejects_invalid_dimensions(sw, sh):
    with pytest.raises(ValueError):
        World3D._check_screen_dim(sw, sh)
    w = World3D()
    with pytest.raises(ValueError):
        w.render(sw, sh)
    with pytest.raises(ValueError):
        w.render_svg(sw, sh)
