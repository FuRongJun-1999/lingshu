"""Tests for lingshu.world.recon.camera_spec positive roundtrips and fail-closed guards."""

import math

import pytest

from lingshu.world.recon import camera_spec
from lingshu.world.recon.camera_spec import SpecError


def test_self_check_fullframe_and_sensor_dims():
    check = camera_spec.self_check_fullframe()
    assert check["pass"] is True
    assert check["crop_factor"] == pytest.approx(1.0)
    assert check["focal35_of_50mm"] == pytest.approx(50.0)

    assert camera_spec.sensor_dims("fullframe") == (36.0, 24.0)
    assert camera_spec.sensor_dims("  APS-C_Sony ") == (23.5, 15.6)

    with pytest.raises(SpecError):
        camera_spec.sensor_dims("unknown_sensor")


def test_focal_and_hfov_roundtrips():
    w, h = camera_spec.sensor_dims("aps-c_sony")
    f35 = camera_spec.focal35(35.0, w, h)
    assert camera_spec.lens_from_focal35(f35, w, h) == pytest.approx(35.0)

    fov = camera_spec.hfov_deg(35.0, w)
    assert 0.0 < fov < 180.0
    assert camera_spec.lens_from_hfov(fov, w) == pytest.approx(35.0)


def test_from_camera_spec_roundtrip():
    cam = camera_spec.from_camera_spec(
        sensor="fullframe",
        lens_mm=36,
        resolution=(640, 480),
        eye=(1.0, 2.0, 3.0),
        yaw_deg=10.0,
        pitch_deg=-5.0,
        roll_deg=0.0,
        name="test_cam",
    )
    assert cam["schema"] == "camera/1"
    assert cam["pose_source"] == "given"
    assert cam["intrinsics"]["fx"] == pytest.approx(640.0)
    assert cam["intrinsics"]["fy"] == pytest.approx(640.0)
    assert cam["intrinsics"]["cx"] == pytest.approx(320.0)
    assert cam["intrinsics"]["cy"] == pytest.approx(240.0)
    assert cam["intrinsics"]["image_size"] == [640.0, 480.0]
    assert cam["attrs"]["lens_mm"] == pytest.approx(36.0)
    assert cam["attrs"]["crop_factor"] == pytest.approx(1.0)


def test_cross_check_focal35_and_hfov():
    w, h = camera_spec.sensor_dims("fullframe")
    expected_fov = camera_spec.hfov_deg(50.0, w)

    res_f35 = camera_spec.cross_check(
        sensor="fullframe",
        lens_mm=50.0,
        resolution=(1920, 1080),
        claim_focal35_mm=50.0,
    )
    assert res_f35["pass"] is True
    assert len(res_f35["checks"]) == 1
    assert res_f35["checks"][0]["what"] == "focal35"
    assert res_f35["checks"][0]["back_solved_lens_mm"] == pytest.approx(50.0)

    res_fov = camera_spec.cross_check(
        sensor="fullframe",
        lens_mm=50.0,
        resolution=(1920, 1080),
        claim_hfov_deg=expected_fov,
        tol_frac=0.0,
    )
    assert res_fov["pass"] is True
    assert res_fov["checks"][0]["what"] == "hfov"
    assert res_fov["checks"][0]["back_solved_lens_mm"] == pytest.approx(50.0)

    res_both = camera_spec.cross_check(
        sensor="fullframe",
        lens_mm=50.0,
        resolution=(1920, 1080),
        claim_focal35_mm=50.0,
        claim_hfov_deg=expected_fov,
    )
    assert res_both["pass"] is True
    assert len(res_both["checks"]) == 2

    res_mismatch = camera_spec.cross_check(
        sensor="fullframe",
        lens_mm=50.0,
        resolution=(1920, 1080),
        claim_focal35_mm=85.0,
    )
    assert res_mismatch["pass"] is False


@pytest.mark.parametrize(
    "bad",
    [float("nan"), float("inf"), float("-inf"), True, False, 0, 0.0, -1.0, "24"],
)
def test_numeric_helpers_reject_invalid_values(bad):
    with pytest.raises(SpecError):
        camera_spec.crop_factor(bad, 24.0)
    with pytest.raises(SpecError):
        camera_spec.crop_factor(36.0, bad)
    with pytest.raises(SpecError):
        camera_spec.focal35(bad, 36.0, 24.0)
    with pytest.raises(SpecError):
        camera_spec.hfov_deg(bad, 36.0)
    with pytest.raises(SpecError):
        camera_spec.hfov_deg(50.0, bad)
    with pytest.raises(SpecError):
        camera_spec.lens_from_focal35(bad, 36.0, 24.0)
    with pytest.raises(SpecError):
        camera_spec.lens_from_hfov(50.0, bad)


@pytest.mark.parametrize(
    "bad_fov",
    [float("nan"), float("inf"), float("-inf"), True, False, 0.0, -10.0, 180.0, 181.0, "60"],
)
def test_lens_from_hfov_rejects_invalid_fov(bad_fov):
    with pytest.raises(SpecError):
        camera_spec.lens_from_hfov(bad_fov, 36.0)


@pytest.mark.parametrize(
    "bad_lens",
    [float("nan"), float("inf"), float("-inf"), True, False, 0, -5.0, "50"],
)
def test_from_camera_spec_rejects_invalid_lens(bad_lens):
    with pytest.raises(SpecError):
        camera_spec.from_camera_spec(sensor="fullframe", lens_mm=bad_lens, resolution=(640, 480))


@pytest.mark.parametrize(
    "bad_res",
    [
        (True, 480),
        (640, False),
        (640.0, 480),
        (640, 480.0),
        (0, 480),
        (640, 0),
        (-640, 480),
        (640,),
        (640, 480, 3),
        "640x480",
        b"64",
        None,
        123,
        {640, 480},
    ],
)
def test_from_camera_spec_and_cross_check_reject_invalid_resolution(bad_res):
    with pytest.raises(SpecError):
        camera_spec.from_camera_spec(sensor="fullframe", lens_mm=50.0, resolution=bad_res)
    with pytest.raises(SpecError):
        camera_spec.cross_check(
            sensor="fullframe",
            lens_mm=50.0,
            resolution=bad_res,
            claim_focal35_mm=50.0,
        )


@pytest.mark.parametrize(
    "bad_claim",
    [0, 0.0, -50.0, float("nan"), float("inf"), float("-inf"), True, False, "50"],
)
def test_cross_check_rejects_invalid_claim_focal35(bad_claim):
    with pytest.raises(SpecError):
        camera_spec.cross_check(
            sensor="fullframe",
            lens_mm=50.0,
            resolution=(640, 480),
            claim_focal35_mm=bad_claim,
        )


@pytest.mark.parametrize(
    "bad_fov",
    [0, 0.0, -10.0, 180.0, 200.0, float("nan"), float("inf"), float("-inf"), True, False, "40"],
)
def test_cross_check_rejects_invalid_claim_hfov(bad_fov):
    with pytest.raises(SpecError):
        camera_spec.cross_check(
            sensor="fullframe",
            lens_mm=50.0,
            resolution=(640, 480),
            claim_hfov_deg=bad_fov,
        )


@pytest.mark.parametrize(
    "bad_tol",
    [True, False, -0.01, float("nan"), float("inf"), float("-inf"), "0.02"],
)
def test_cross_check_rejects_invalid_tol_frac(bad_tol):
    with pytest.raises(SpecError):
        camera_spec.cross_check(
            sensor="fullframe",
            lens_mm=50.0,
            resolution=(640, 480),
            claim_focal35_mm=50.0,
            tol_frac=bad_tol,
        )


def test_cross_check_requires_at_least_one_claim_and_valid_lens():
    with pytest.raises(SpecError):
        camera_spec.cross_check(sensor="fullframe", lens_mm=50.0, resolution=(640, 480))
    with pytest.raises(SpecError):
        camera_spec.cross_check(
            sensor="fullframe",
            lens_mm=float("nan"),
            resolution=(640, 480),
            claim_focal35_mm=50.0,
        )
