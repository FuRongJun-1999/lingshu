from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from lingshu.world.reconstruct.verify import (
    dense_cross_view_report,
    reprojection_report,
    write_report,
)


def _valid_poses() -> dict:
    return {
        "000000.jpg": {
            "source_index": 0,
            "width": 8,
            "height": 8,
            "intrinsics": [[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]],
            "cam_from_world": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        },
        "000001.jpg": {
            "source_index": 1,
            "width": 8,
            "height": 8,
            "intrinsics": [[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]],
            "cam_from_world": [[1.0, 0.0, 0.0, -0.5], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        },
    }


def _write_depth_pair(
    depth_dir: Path,
    *,
    source_mask: np.ndarray | None = None,
    target_mask: np.ndarray | None = None,
) -> None:
    depth = np.full((8, 8), 4.0, dtype=np.float32)
    confidence = np.ones((8, 8), dtype=np.float32)
    source_extra = {"input_valid_mask": source_mask} if source_mask is not None else {}
    target_extra = {"input_valid_mask": target_mask} if target_mask is not None else {}
    np.savez_compressed(depth_dir / "000000.npz", depth=depth, confidence=confidence, **source_extra)
    np.savez_compressed(depth_dir / "000001.npz", depth=depth, confidence=confidence, **target_extra)


def test_positive_roundtrips(tmp_path: Path):
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    mask = np.ones((8, 8), dtype=np.uint8)
    _write_depth_pair(depth_dir, source_mask=mask, target_mask=mask)
    poses = _valid_poses()

    cross = dense_cross_view_report(poses, depth_dir, confidence_percentile=0, stride=2, coordinate_scale=2.0)
    assert cross["status"] == "measured"
    assert cross["tested_correspondences"] > 0
    assert cross["median_abs_rel"] == pytest.approx(0.0)

    tracks = [
        {
            "xyz": [0.0, 0.0, 2.0],
            "observations": [{"image": "000000.jpg", "pixel_xy": [3.5, 3.5]}],
        }
    ]
    reproj = reprojection_report(tracks, poses)
    assert reproj["observations"] == 1
    assert reproj["rmse_px"] == pytest.approx(0.0)

    out_path = tmp_path / "report.json"
    write_report(out_path, {"reprojection": reproj, "cross_view": cross})
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["reprojection"]["observations"] == 1
    assert loaded["cross_view"]["status"] == "measured"


def test_dense_cross_view_excludes_source_and_target_input_valid_mask(tmp_path: Path):
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    poses = _valid_poses()

    # Keep only (0, 0) unmasked in source (stride=2 samples odd indices), so 0 correspondences.
    src_only_zero = np.zeros((8, 8), dtype=np.uint8)
    src_only_zero[0, 0] = 1
    all_ones = np.ones((8, 8), dtype=np.uint8)
    _write_depth_pair(depth_dir, source_mask=src_only_zero, target_mask=all_ones)
    report_src = dense_cross_view_report(poses, depth_dir, confidence_percentile=0, stride=2)
    assert report_src["status"] == "no_valid_overlap"
    assert report_src["tested_correspondences"] == 0

    # Source valid at (1, 1) -> camera (-2.0, -2.0, 4.0), target projects to (projected_y=1, projected_x=1).
    src_one = np.zeros((8, 8), dtype=np.uint8)
    src_one[1, 1] = 1
    tgt_missing_projected = np.ones((8, 8), dtype=np.uint8)
    tgt_missing_projected[1, 1] = 0
    _write_depth_pair(depth_dir, source_mask=src_one, target_mask=tgt_missing_projected)
    report_tgt = dense_cross_view_report(poses, depth_dir, confidence_percentile=0, stride=2)
    assert report_tgt["status"] == "no_valid_overlap"
    assert report_tgt["tested_correspondences"] == 0

    # Unmasking the target pixel restores the single correspondence.
    tgt_missing_projected[1, 1] = 1
    _write_depth_pair(depth_dir, source_mask=src_one, target_mask=tgt_missing_projected)
    report_ok = dense_cross_view_report(poses, depth_dir, confidence_percentile=0, stride=2)
    assert report_ok["status"] == "measured"
    assert report_ok["tested_correspondences"] == 1


@pytest.mark.parametrize("stride", [0, -1, True, False, 1.5])
def test_dense_cross_view_rejects_invalid_stride(tmp_path: Path, stride):
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    _write_depth_pair(depth_dir)
    with pytest.raises(ValueError, match="stride"):
        dense_cross_view_report(_valid_poses(), depth_dir, stride=stride)


@pytest.mark.parametrize("coordinate_scale", [0.0, -1.0, float("nan"), float("inf"), True])
def test_dense_cross_view_rejects_invalid_coordinate_scale(tmp_path: Path, coordinate_scale):
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    _write_depth_pair(depth_dir)
    with pytest.raises(ValueError, match="coordinate_scale"):
        dense_cross_view_report(_valid_poses(), depth_dir, coordinate_scale=coordinate_scale)


@pytest.mark.parametrize("percentile", [-0.1, 100.1, float("nan"), float("inf"), True])
def test_dense_cross_view_rejects_invalid_confidence_percentile(tmp_path: Path, percentile):
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    _write_depth_pair(depth_dir)
    with pytest.raises(ValueError, match="confidence_percentile"):
        dense_cross_view_report(_valid_poses(), depth_dir, confidence_percentile=percentile)


@pytest.mark.parametrize("field,bad_value", [
    ("width", 0),
    ("width", -8),
    ("width", float("nan")),
    ("width", True),
    ("height", 0),
    ("height", float("inf")),
    ("height", False),
])
def test_dense_cross_view_rejects_invalid_dimensions(tmp_path: Path, field: str, bad_value):
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    _write_depth_pair(depth_dir)
    poses = _valid_poses()
    poses["000000.jpg"][field] = bad_value
    with pytest.raises(ValueError, match=field):
        dense_cross_view_report(poses, depth_dir)


@pytest.mark.parametrize("bad_extrinsic", [
    [[-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],  # det = -1 reflection
    [[2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],   # scaled
    [[1.0, 0.1, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],   # non-orthonormal
    [[1.0, 0.0, 0.0, float("nan")], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
    [[True, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],  # wrong shape
])
def test_rejects_invalid_cam_from_world_in_both_reports(tmp_path: Path, bad_extrinsic):
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    _write_depth_pair(depth_dir)
    poses = _valid_poses()
    poses["000000.jpg"]["cam_from_world"] = bad_extrinsic

    with pytest.raises(ValueError, match="cam_from_world"):
        dense_cross_view_report(poses, depth_dir, confidence_percentile=0, stride=2)
    with pytest.raises(ValueError, match="cam_from_world"):
        reprojection_report(
            [{"xyz": [0.0, 0.0, 2.0], "observations": [{"image": "000000.jpg", "pixel_xy": [3.5, 3.5]}]}],
            poses,
        )


@pytest.mark.parametrize("bad_intrinsics", [
    [[0.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]],
    [[4.0, 0.0, 3.5], [0.0, -4.0, 3.5], [0.0, 0.0, 1.0]],
    [[4.0, 0.0, 3.5], [1e-4, 4.0, 3.5], [0.0, 0.0, 1.0]],
    [[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 2.0]],
    [[4.0, 0.0, float("nan")], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]],
    [[True, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]],
    [[4.0, 0.0, 3.5], [0.0, 4.0, 3.5]],
])
def test_rejects_invalid_intrinsics_in_both_reports(tmp_path: Path, bad_intrinsics):
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    _write_depth_pair(depth_dir)
    poses = _valid_poses()
    poses["000000.jpg"]["intrinsics"] = bad_intrinsics

    with pytest.raises(ValueError, match="intrinsics"):
        dense_cross_view_report(poses, depth_dir, confidence_percentile=0, stride=2)
    with pytest.raises(ValueError, match="intrinsics"):
        reprojection_report(
            [{"xyz": [0.0, 0.0, 2.0], "observations": [{"image": "000000.jpg", "pixel_xy": [3.5, 3.5]}]}],
            poses,
        )


def test_dense_cross_view_rejects_invalid_depth_or_confidence_shapes(tmp_path: Path):
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    np.savez(depth_dir / "000000.npz", depth=np.ones((4,), dtype=np.float32), confidence=np.ones((4,), dtype=np.float32))
    np.savez(depth_dir / "000001.npz", depth=np.ones((8, 8), dtype=np.float32), confidence=np.ones((8, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="2D"):
        dense_cross_view_report(_valid_poses(), depth_dir)

    np.savez(depth_dir / "000000.npz", depth=np.ones((8, 8), dtype=np.float32), confidence=np.ones((8, 7), dtype=np.float32))
    with pytest.raises(ValueError, match="2D"):
        dense_cross_view_report(_valid_poses(), depth_dir)

    np.savez(depth_dir / "000000.npz", depth=np.empty((0, 8), dtype=np.float32), confidence=np.empty((0, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="2D"):
        dense_cross_view_report(_valid_poses(), depth_dir)


@pytest.mark.parametrize("xyz,pixel_xy", [
    ([float("nan"), 0.0, 2.0], [3.5, 3.5]),
    ([0.0, float("inf"), 2.0], [3.5, 3.5]),
    ([0.0, 0.0, 2.0], [float("nan"), 3.5]),
    ([0.0, 0.0, 2.0], [3.5, float("-inf")]),
    ([True, 0.0, 2.0], [3.5, 3.5]),
])
def test_reprojection_report_rejects_nonfinite_points_or_pixels(xyz, pixel_xy):
    poses = {"a.jpg": _valid_poses()["000000.jpg"]}
    tracks = [{"xyz": xyz, "observations": [{"image": "a.jpg", "pixel_xy": pixel_xy}]}]
    with pytest.raises(ValueError):
        reprojection_report(tracks, poses)


def test_reprojection_report_excludes_behind_camera_points():
    poses = {"a.jpg": _valid_poses()["000000.jpg"]}
    behind = [
        {"xyz": [0.0, 0.0, -2.0], "observations": [{"image": "a.jpg", "pixel_xy": [3.5, 3.5]}]},
        {"xyz": [0.0, 0.0, 0.0], "observations": [{"image": "a.jpg", "pixel_xy": [3.5, 3.5]}]},
    ]
    report = reprojection_report(behind, poses)
    assert report == {
        "observations": 0,
        "mean_px": None,
        "median_px": None,
        "p95_px": None,
        "rmse_px": None,
    }

    mixed = behind + [
        {"xyz": [0.0, 0.0, 2.0], "observations": [{"image": "a.jpg", "pixel_xy": [3.5, 3.5]}]},
    ]
    mixed_report = reprojection_report(mixed, poses)
    assert mixed_report["observations"] == 1
    assert mixed_report["rmse_px"] == pytest.approx(0.0)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_write_report_rejects_nonfinite_json(tmp_path: Path, bad_value: float):
    out = tmp_path / "report.json"
    with pytest.raises(ValueError):
        write_report(out, {"rmse_px": bad_value})
    assert not out.exists()
