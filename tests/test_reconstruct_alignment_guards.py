"""Fail-closed input and numerical guards for depth/SfM alignment."""

import pytest

np = pytest.importorskip("numpy")

from lingshu.world.reconstruct.alignment import (
    AlignmentError,
    estimate_alignment,
    write_aligned_depths,
)


def _write_depth_npz(path, depth, confidence=None):
    if confidence is None:
        confidence = np.ones_like(depth, dtype=np.float32)
    np.savez(path, depth=depth, confidence=confidence)


def _grid_observations(depth, scale=2.0, shift=3.0, image="view.png"):
    h, w = depth.shape
    return [
        {
            "image": image,
            "pixel_xy": [x + 0.5, y + 0.5],
            "camera_z": scale * float(depth[y, x]) + shift,
        }
        for y in range(h)
        for x in range(w)
    ]


@pytest.mark.parametrize("bad_meters", [float("nan"), float("inf"), float("-inf"), True, False, 0.0, -1.0])
def test_write_aligned_depths_rejects_bad_meters_per_sfm_unit(tmp_path, bad_meters):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_depth_npz(raw / "view.npz", np.ones((2, 2), dtype=np.float32))
    fit = {"scale_sfm_units_per_da3_unit": 2.0, "shift_sfm_units": 1.0}
    with pytest.raises(ValueError, match="meters_per_sfm_unit"):
        write_aligned_depths(raw, tmp_path / "aligned", {"view.png": {}}, fit, meters_per_sfm_unit=bad_meters)


@pytest.mark.parametrize("bad_scale", [float("nan"), float("inf"), float("-inf"), True, False, 0.0, -2.0])
def test_write_aligned_depths_rejects_bad_scale(tmp_path, bad_scale):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_depth_npz(raw / "view.npz", np.ones((2, 2), dtype=np.float32))
    fit = {"scale_sfm_units_per_da3_unit": bad_scale, "shift_sfm_units": 1.0}
    with pytest.raises(ValueError, match="scale_sfm_units_per_da3_unit"):
        write_aligned_depths(raw, tmp_path / "aligned", {"view.png": {}}, fit)


@pytest.mark.parametrize("bad_shift", [float("nan"), float("inf"), float("-inf"), True, False])
def test_write_aligned_depths_rejects_bad_shift(tmp_path, bad_shift):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_depth_npz(raw / "view.npz", np.ones((2, 2), dtype=np.float32))
    fit = {"scale_sfm_units_per_da3_unit": 2.0, "shift_sfm_units": bad_shift}
    with pytest.raises(ValueError, match="shift_sfm_units"):
        write_aligned_depths(raw, tmp_path / "aligned", {"view.png": {}}, fit)


def test_estimate_alignment_ignores_nan_inf_and_oob_pixels_without_border_clamping(tmp_path):
    depth = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    _write_depth_npz(tmp_path / "view.npz", depth)
    valid_obs = _grid_observations(depth, scale=2.0, shift=3.0)
    bad_pixels = [
        [float("nan"), 1.0],
        [1.0, float("nan")],
        [float("inf"), 1.0],
        [1.0, float("-inf")],
        [-0.01, 1.0],
        [1.0, -1.0],
        [4.0, 1.0],
        [1.0, 4.0],
        [100.0, 100.0],
    ]
    poison_obs = [
        {"image": "view.png", "pixel_xy": xy, "camera_z": 1e6}
        for xy in bad_pixels
    ]
    fit = estimate_alignment(
        [{"observations": valid_obs + poison_obs}],
        tmp_path,
        {"view.png": {"width": 4, "height": 4}},
        min_samples=4,
    )
    assert fit["input_observations"] == 16
    assert fit["inlier_observations"] == 16
    assert fit["scale_sfm_units_per_da3_unit"] == pytest.approx(2.0)
    assert fit["shift_sfm_units"] == pytest.approx(3.0)


def test_estimate_alignment_all_bad_pixels_raises_alignment_error_without_index_error(tmp_path):
    depth = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    _write_depth_npz(tmp_path / "view.npz", depth)
    obs = [
        {"image": "view.png", "pixel_xy": [float("nan"), 1.0], "camera_z": 5.0},
        {"image": "view.png", "pixel_xy": [4.0, 2.0], "camera_z": 5.0},
        {"image": "view.png", "pixel_xy": [-1.0, 2.0], "camera_z": 5.0},
    ]
    with pytest.raises(AlignmentError, match="valid sparse/depth observations"):
        estimate_alignment(
            [{"observations": obs}],
            tmp_path,
            {"view.png": {"width": 4, "height": 4}},
            min_samples=2,
        )


@pytest.mark.parametrize("bad_min_samples", [0, 1, -3, True, False, 2.5])
def test_estimate_alignment_rejects_invalid_min_samples(tmp_path, bad_min_samples):
    with pytest.raises(ValueError, match="min_samples"):
        estimate_alignment([], tmp_path, {}, min_samples=bad_min_samples)


@pytest.mark.parametrize("bad_percentile", [True, False, float("nan"), float("inf"), -0.1, 100.1])
def test_estimate_alignment_rejects_invalid_confidence_percentile(tmp_path, bad_percentile):
    with pytest.raises(ValueError, match="confidence_percentile"):
        estimate_alignment([], tmp_path, {}, confidence_percentile=bad_percentile)


@pytest.mark.parametrize("bad_dim", [0, -4, float("nan"), float("inf"), True, False])
@pytest.mark.parametrize("field", ["width", "height"])
def test_estimate_alignment_rejects_invalid_pose_dimensions(tmp_path, field, bad_dim):
    depth = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    _write_depth_npz(tmp_path / "view.npz", depth)
    pose = {"width": 4, "height": 4}
    pose[field] = bad_dim
    with pytest.raises(ValueError, match=f"pose\\['{field}'\\]"):
        estimate_alignment(
            [{"observations": _grid_observations(depth)}],
            tmp_path,
            {"view.png": pose},
            min_samples=2,
        )


@pytest.mark.parametrize(
    "depth,confidence",
    [
        (np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32)),
        (np.ones((2, 2, 1), dtype=np.float32), np.ones((2, 2, 1), dtype=np.float32)),
        (np.empty((0, 4), dtype=np.float32), np.empty((0, 4), dtype=np.float32)),
        (np.ones((4, 4), dtype=np.float32), np.ones((2, 4), dtype=np.float32)),
    ],
)
def test_estimate_alignment_rejects_bad_depth_or_confidence_shape(tmp_path, depth, confidence):
    _write_depth_npz(tmp_path / "view.npz", depth, confidence)
    obs = [{"image": "view.png", "pixel_xy": [0.5, 0.5], "camera_z": 1.0}]
    with pytest.raises(ValueError, match="non-empty 2D arrays"):
        estimate_alignment(
            [{"observations": obs}],
            tmp_path,
            {"view.png": {"width": 4, "height": 4}},
            min_samples=2,
        )


def test_estimate_alignment_rejects_nonfinite_ransac_intercept(tmp_path):
    depth = np.array([[1e200, 1.000001e200], [1.000002e200, 1.000003e200]], dtype=np.float64)
    _write_depth_npz(tmp_path / "view.npz", depth)
    obs = [
        {"image": "view.png", "pixel_xy": [x + 0.5, y + 0.5], "camera_z": float(x + y * 2 + 1) * 1e305}
        for y in range(2)
        for x in range(2)
    ]
    with pytest.raises(AlignmentError, match="no stable positive depth scale"):
        estimate_alignment(
            [{"observations": obs}],
            tmp_path,
            {"view.png": {"width": 2, "height": 2}},
            min_samples=2,
        )


@pytest.mark.parametrize(
    "bad_pair",
    [
        (float("nan"), 1.0),
        (float("inf"), 1.0),
        (2.0, float("nan")),
        (2.0, float("inf")),
    ],
)
@pytest.mark.parametrize("fail_on_final", [False, True])
def test_estimate_alignment_rejects_nonfinite_lstsq_slope_or_intercept(
    tmp_path, monkeypatch, bad_pair, fail_on_final
):
    depth = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    _write_depth_npz(tmp_path / "view.npz", depth)
    obs = _grid_observations(depth, scale=2.0, shift=3.0)
    calls = 0

    def fake_lstsq(a, b, rcond=None):
        nonlocal calls
        calls += 1
        if fail_on_final and calls == 1:
            return (np.array([2.0, 3.0], dtype=np.float64), np.empty(0), 2, np.ones(2))
        return (np.array(bad_pair, dtype=np.float64), np.empty(0), 2, np.ones(2))

    monkeypatch.setattr(np.linalg, "lstsq", fake_lstsq)
    with pytest.raises(AlignmentError, match="non-positive scale"):
        estimate_alignment(
            [{"observations": obs}],
            tmp_path,
            {"view.png": {"width": 4, "height": 4}},
            min_samples=4,
        )


def test_alignment_positive_roundtrip_with_metric_conversion(tmp_path):
    raw = tmp_path / "raw"
    aligned = tmp_path / "aligned"
    raw.mkdir()
    depth = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    _write_depth_npz(raw / "view.npz", depth)
    poses = {"view.png": {"width": 4, "height": 4}}
    fit = estimate_alignment(
        [{"observations": _grid_observations(depth, scale=2.0, shift=3.0)}],
        raw,
        poses,
        confidence_percentile=0.0,
        min_samples=4,
    )
    assert fit["scale_sfm_units_per_da3_unit"] == pytest.approx(2.0)
    assert fit["shift_sfm_units"] == pytest.approx(3.0)
    conversion = write_aligned_depths(raw, aligned, poses, fit, meters_per_sfm_unit=0.5)
    assert conversion["output_units"] == "meters"
    assert conversion["meters_per_sfm_unit"] == pytest.approx(0.5)
    assert conversion["aligned_frames"] == 1
    with np.load(aligned / "view.npz") as record:
        np.testing.assert_allclose(record["depth"], (depth * 2.0 + 3.0) * 0.5, rtol=1e-5)
