"""Geometry, alpha-domain and native-index contracts for short photo sets."""

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
pc = pytest.importorskip("pycolmap")

from lingshu.world.reconstruct import photometric
from lingshu.world.reconstruct.images import normalize_images


def test_capture_uses_lossless_rgb_and_matches_normalized_mask(tmp_path):
    source = tmp_path / "photos"
    source.mkdir()
    pixels = np.random.default_rng(91).integers(0, 256, (40, 60, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    pixels[:10, :, 3] = 0
    for i in range(3):
        assert cv2.imwrite(str(source / f"{i}.png"), pixels)
    buffers = {}
    manifest = normalize_images(source, tmp_path / "input/images", 30, refinement_images=buffers)
    for item in manifest:
        rgb, mask = buffers[item["name"]]
        np.testing.assert_array_equal(rgb, cv2.resize(pixels[:, :, :3], (30, 20), interpolation=cv2.INTER_AREA))
        expected = cv2.imread(str(tmp_path / "input" / item["valid_mask"]), cv2.IMREAD_GRAYSCALE)
        np.testing.assert_array_equal(mask, expected)
    for i in range(3, 9):
        (source / f"{i}.png").write_bytes((source / "0.png").read_bytes())
    oversized = {}
    normalize_images(source, tmp_path / "long/images", 30, refinement_images=oversized)
    assert not oversized


def test_partner_mask_suppresses_otherwise_matching_patches():
    rng = np.random.default_rng(10)
    image = rng.integers(0, 255, (96, 100, 3), dtype=np.uint8)
    support = np.array([(x, y) for x in range(10, 90, 12) for y in range(10, 85, 12)], np.float32)
    corners = np.array([[25., 35.], [67., 43.]], np.float32)
    mask = np.full(image.shape[:2], 255, np.uint8)
    mask[:, 62:70] = 0
    matches = photometric._match_corners(image, image, mask, support, support, corners)
    np.testing.assert_allclose(matches[0], corners[0], atol=.05)
    assert np.isnan(matches[1]).all()


def _native(tmp_path):
    options = pc.SyntheticDatasetOptions(num_rigs=1, num_frames_per_rig=4, num_points3D=120,
                                         camera_width=128, camera_height=96,
                                         camera_params=[120., 64., 48., 0.])
    model = pc.synthesize_dataset(options)
    native = tmp_path / "native"
    native.mkdir()
    model.write(native)
    buffers = {im.name: (np.zeros((96, 128, 3), np.uint8), None) for im in model.images.values()}
    return model, native, buffers


def test_weak_texture_falls_back_to_the_untouched_native_model(tmp_path):
    _, native, buffers = _native(tmp_path)
    original = {p.name: p.read_bytes() for p in native.iterdir()}
    dest = tmp_path / "refined"
    path, result = photometric.refine_component(native, dest, buffers, 1)
    assert path == native and result["status"] == "insufficient_photometric_support"
    assert result["auxiliary_tracks"] == 0
    assert not dest.exists()
    assert original == {p.name: p.read_bytes() for p in native.iterdir()}


def test_refined_model_keeps_native_point_ids_observations_and_feature_indices(tmp_path, monkeypatch):
    baseline, native, buffers = _native(tmp_path)
    original = {p.name: p.read_bytes() for p in native.iterdir()}
    # Exercise native BA with geometrically exact auxiliary observations.
    def observations(images, _buffers, cameras, poses):
        ids = np.arange(len(images))
        for point in baseline.points3D.values():
            cam_xyz = [pose @ np.r_[point.xyz, 1.] for pose in poses]
            if all(p[2] > 0 for p in cam_xyz):
                yield ids, np.array([cam.img_from_cam(v) for cam, v in zip(cameras, cam_xyz)]), point.xyz

    monkeypatch.setattr(photometric, "_auxiliary_tracks", observations)
    path, result = photometric.refine_component(native, tmp_path / "refined", buffers, 1)
    assert result["status"] == "refined" and result["auxiliary_tracks"] >= 30
    after = pc.Reconstruction(path)
    assert after.is_valid() and set(after.points3D) == set(baseline.points3D)
    for key, image in baseline.images.items():
        before = image.points2D
        updated = after.image(key).points2D
        assert len(before) == len(updated)
        assert [p.point3D_id for p in updated] == [p.point3D_id for p in before]
        np.testing.assert_array_equal([p.xy for p in updated], [p.xy for p in before])
    assert original == {p.name: p.read_bytes() for p in native.iterdir()}


def test_missing_capture_skips_native_io(tmp_path):
    native = Path("unused")
    path, record = photometric.refine_component(native, tmp_path / "unused", {}, 1)
    assert path == native and record["status"] == "outside_capture_budget_or_disabled"
