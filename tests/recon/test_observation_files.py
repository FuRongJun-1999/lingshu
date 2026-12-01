import json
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



@pytest.mark.parametrize("wrapped", [False, True])
def test_json_manifest_reports_rejected_entries_in_source_order(tmp_path, wrapped):
    frames = [[], _document("frame.png", b"frame"), {}, None]
    manifest = tmp_path / "frames.json"
    manifest.write_text(json.dumps({"frames": frames} if wrapped else frames), encoding="utf-8")

    result = observation.load_manifest(manifest)

    assert [frame.frame_id for frame in result.frames] == [1]
    assert [entry.index for entry in result.rejected] == [0, 2, 3]
    prefix = f"{manifest}.frames" if wrapped else str(manifest)
    assert [entry.source for entry in result.rejected] == [
        f"{prefix}[0]", f"{prefix}[2]", f"{prefix}[3]",
    ]


def test_jsonl_manifest_counts_every_entry_and_preserves_physical_lines(tmp_path):
    document = _document("frame.png", b"frame")
    last_document = {**document, "frame_id": 2}
    manifest = tmp_path / "frames.jsonl"
    manifest.write_text(
        "\n".join([json.dumps(document), "", "[]", "{", "{}", "[", json.dumps(last_document)]),
        encoding="utf-8",
    )

    result = observation.load_manifest(manifest)

    assert [frame.frame_id for frame in result.frames] == [1, 2]
    assert [(entry.index, entry.source) for entry in result.rejected] == [
        (1, f"{manifest}:3"), (2, f"{manifest}:4"),
        (3, f"{manifest}:5"), (4, f"{manifest}:6"),
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("depth", 1),
        ("depth", [["kind", "gt"]]),
        ("quality", 1),
        ("quality", []),
        ("detections", {}),
        ("ts", 10 ** 400),
    ],
    ids=["depth-scalar", "depth-array", "quality-scalar", "quality-array",
         "detections-object", "timestamp-overflow"],
)
def test_manifest_keeps_valid_frames_when_an_entry_has_invalid_fields(tmp_path, field, value):
    first = _document("frame.png", b"frame")
    invalid = {**first, "frame_id": 2, field: value}
    last = {**first, "frame_id": 3}
    manifest = tmp_path / "frames.json"
    manifest.write_text(json.dumps([first, invalid, last]), encoding="utf-8")

    result = observation.load_manifest(manifest)

    assert [frame.frame_id for frame in result.frames] == [1, 3]
    assert [entry.index for entry in result.rejected] == [1]
    assert field in result.rejected[0].reason


def test_manifest_normalizes_numeric_camera_dimensions_before_checking_bounds(tmp_path):
    document = _document("frame.png", b"frame")
    document["camera"]["intrinsics"]["image_size"] = ["64", "48"]
    manifest = tmp_path / "frames.json"
    manifest.write_text(json.dumps([document]), encoding="utf-8")

    result = observation.load_manifest(manifest)

    assert result.rejected == []
    assert result.frames[0].camera["intrinsics"]["image_size"] == [64.0, 48.0]
