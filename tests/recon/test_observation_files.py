import hashlib
import subprocess
import sys

import pytest

from lingshu.world.recon import contracts, observation


def _document(path, content):
    return {
        "schema": contracts.SCHEMA_OBS,
        "view_id": "cam0",
        "frame_id": 1,
        "tick": 1,
        "ts": 0.1,
        "image": {
            "path": path,
            "sha256": "sha256:" + hashlib.sha256(content).hexdigest(),
            "width": 64,
            "height": 48,
        },
        "camera": contracts.camera_from_fov((64, 48), 60, (0, 0, 0)),
    }


def test_manifest_accepts_local_assets_and_rejects_hash_mismatch(tmp_path):
    nested = tmp_path / "images"
    nested.mkdir()
    asset = nested / "frame.png"
    asset.write_bytes(b"image bytes")
    frames = observation.ObservationSet()

    assert frames.add(_document("images/frame.png", b"image bytes"),
                      verify_hash=True, base_dir=tmp_path) is not None
    assert frames.add(_document("images/frame.png", b"wrong byte content"),
                      verify_hash=True, base_dir=tmp_path) is None
    assert len(frames.frames) == 1
    assert "image.sha256" in frames.rejected[-1].reason
    assert hashlib.sha256(asset.read_bytes()).hexdigest()[:8] not in frames.rejected[-1].reason


def test_manifest_rejects_nonlocal_resource_before_hashing(monkeypatch):
    frames = observation.ObservationSet()
    doc = _document(str(__file__), b"image bytes")

    def unexpected_access(*args):
        pytest.fail("Rejected manifest must not reach file verification")

    monkeypatch.setattr(observation, "open_regular_file", unexpected_access)
    assert frames.add(doc, verify_hash=True) is None
    assert "image.path" in frames.rejected[-1].reason


def test_manifest_rejects_linked_resource_directory(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    (folder / "frame.png").write_bytes(b"image bytes")
    linked = tmp_path / "linked"
    if sys.platform == "win32":
        subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(linked), str(folder)],
                       check=True, capture_output=True)
    else:
        linked.symlink_to(folder, target_is_directory=True)
    frames = observation.ObservationSet()
    assert frames.add(_document("linked/frame.png", b"image bytes"),
                      verify_hash=True, base_dir=tmp_path) is None
    assert "image.path" in frames.rejected[-1].reason
