"""Guard tests for lingshu.world.reconstruct.images."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from lingshu.world.reconstruct import images


def _pinhole_stub(width: int = 3, height: int = 3, fx: float = 1.0, fy: float = 1.0, cx: float = 1.5, cy: float = 1.5):
    def cam_from_img(pixels):
        pts = np.asarray(pixels, dtype=np.float64)
        return np.column_stack(((pts[:, 0] - cx) / fx, (pts[:, 1] - cy) / fy))

    def img_from_cam(rays):
        pts = np.asarray(rays, dtype=np.float64)
        return np.column_stack((fx * (pts[:, 0] / pts[:, 2]) + cx, fy * (pts[:, 1] / pts[:, 2]) + cy))

    return SimpleNamespace(width=width, height=height, cam_from_img=cam_from_img, img_from_cam=img_from_cam)


def test_copy_manifest_image_roundtrip(tmp_path):
    source_dir = tmp_path / "src"
    target_dir = tmp_path / "dst"
    source_dir.mkdir()
    (source_dir / "000000.jpg").write_bytes(b"frame-bytes")

    copied = images.copy_manifest_image({"name": "000000.jpg"}, source_dir, target_dir)

    assert copied == (target_dir / "000000.jpg").resolve()
    assert copied.read_bytes() == b"frame-bytes"


@pytest.mark.parametrize(
    "bad_name",
    ["../escape.jpg", "nested/000000.jpg", ".", "./", "", "/abs.jpg", "C:\\abs.jpg"],
)
def test_copy_manifest_image_rejects_escape_and_non_filename(tmp_path, bad_name):
    source_dir = tmp_path / "src"
    target_dir = tmp_path / "sub" / "dst"
    source_dir.mkdir()
    (tmp_path / "escape.jpg").write_bytes(b"outside")

    with pytest.raises(ValueError):
        images.copy_manifest_image({"name": bad_name}, source_dir, target_dir)

    assert not target_dir.exists()
    assert not (tmp_path / "sub" / "escape.jpg").exists()


def test_confined_relative_accepts_valid_paths(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    assert images._confined_relative(root, "000000.jpg", filename=True) == (root / "000000.jpg").resolve()
    assert images._confined_relative(root, "masks/000000.png") == (root / "masks" / "000000.png").resolve()


@pytest.mark.parametrize("bad_value", [".", "./", "", "..", "masks/../..", "C:\\abs.png", "/abs.png"])
def test_confined_relative_rejects_root_or_escape(tmp_path, bad_value):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ValueError):
        images._confined_relative(root, bad_value)


def test_confined_relative_rejects_resolved_equal_to_root(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    target = root / "alias.png"
    original_resolve = type(root).resolve

    def fake_resolve(path, *args, **kwargs):
        if path == target:
            return original_resolve(root, *args, **kwargs)
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(type(root), "resolve", fake_resolve)
    with pytest.raises(ValueError, match="outside.*escape"):
        images._confined_relative(root, "alias.png")


def test_normalize_images_valid_max_image_size_roundtrip(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    pixels = np.full((8, 12, 3), 120, dtype=np.uint8)
    for name in ("a.png", "b.png"):
        ok, encoded = cv2.imencode(".png", pixels)
        assert ok
        encoded.tofile(source / name)

    dest = tmp_path / "00_input" / "images"
    manifest = images.normalize_images(source, dest, 6)

    assert len(manifest) == 2
    assert all((item["width"], item["height"]) == (6, 4) for item in manifest)
    assert (dest.parent / "input_manifest.json").is_file()


@pytest.mark.parametrize("bad_size", [0, -1, -100, True, False, float("nan"), float("inf"), 4.5, "4"])
def test_normalize_images_rejects_bad_max_image_size(tmp_path, bad_size):
    source = tmp_path / "src"
    source.mkdir()
    for name in ("a.png", "b.png"):
        ok, encoded = cv2.imencode(".png", np.zeros((10, 12, 3), dtype=np.uint8))
        assert ok
        encoded.tofile(source / name)

    dest = tmp_path / "00_input" / "images"
    with pytest.raises(ValueError, match="max_image_size"):
        images.normalize_images(source, dest, bad_size)

    assert not dest.exists()


def test_remap_mask_accepts_proper_rotations_including_180_flip():
    cam = _pinhole_stub()
    mask = np.array([[255, 0, 0], [255, 255, 0], [0, 0, 255]], dtype=np.uint8)
    identity = np.column_stack((np.eye(3), np.zeros(3)))
    rot90 = np.column_stack((np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), np.zeros(3)))
    flip180 = np.column_stack((np.diag([-1.0, 1.0, -1.0]), np.zeros(3)))

    warped = images._remap_mask(mask, cam, cam, identity, rot90)
    np.testing.assert_array_equal(warped, np.rot90(mask, -1))

    behind = images._remap_mask(np.full((3, 3), 255, dtype=np.uint8), cam, cam, identity, flip180)
    assert not np.any(behind)


@pytest.mark.parametrize(
    "bad_rotation",
    [
        np.diag([-1.0, 1.0, 1.0]),
        np.diag([1.0, -1.0, 1.0]),
        2.0 * np.eye(3),
        np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    ],
)
@pytest.mark.parametrize("side", ["source", "target"])
def test_remap_mask_rejects_reflection_scaled_and_sheared_poses(bad_rotation, side):
    cam = _pinhole_stub()
    mask = np.full((3, 3), 255, dtype=np.uint8)
    good_pose = np.column_stack((np.eye(3), np.zeros(3)))
    bad_pose = np.column_stack((bad_rotation, np.zeros(3)))
    src_pose, tgt_pose = (bad_pose, good_pose) if side == "source" else (good_pose, bad_pose)

    with pytest.raises(ValueError, match="orthonormal proper rotation"):
        images._remap_mask(mask, cam, cam, src_pose, tgt_pose)


@pytest.mark.parametrize(
    "bad_pose",
    [
        np.eye(3),
        np.column_stack((np.eye(3), np.array([np.nan, 0.0, 0.0]))),
        np.column_stack((np.eye(3), np.array([np.inf, 0.0, 0.0]))),
    ],
)
def test_remap_mask_rejects_non_finite_or_wrong_shape_poses(bad_pose):
    cam = _pinhole_stub()
    mask = np.full((3, 3), 255, dtype=np.uint8)
    good_pose = np.column_stack((np.eye(3), np.zeros(3)))

    with pytest.raises(ValueError, match="finite \\(3, 4\\)"):
        images._remap_mask(mask, cam, cam, bad_pose, good_pose)
    with pytest.raises(ValueError, match="finite \\(3, 4\\)"):
        images._remap_mask(mask, cam, cam, good_pose, bad_pose)
