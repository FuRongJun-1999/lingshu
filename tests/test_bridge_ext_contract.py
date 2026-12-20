"""Offline bridge contracts. No model, GPU or network access in these tests."""
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    path = ROOT / "bridges" / "recon_ext" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bridge = load("panorama")
worker = load("_jepa_worker")


def test_strict_raw_grid_round_trip_and_invalid_payloads():
    a = np.arange(512 * 1024, dtype="<f4").reshape(1, 16, 32, 1024)
    raw = a.tobytes()
    np.testing.assert_array_equal(bridge.decode(raw, 1), a)
    a[0, 0, 1, 0] = np.inf
    for data in [raw[:-1], raw + b"\x00", a.tobytes(), b"PK\x03\x04"]:
        with pytest.raises(ValueError):
            bridge.decode(data, 1)


def test_worker_frame_boundaries_and_no_partial_success():
    a = bytes(256 * 512 * 3)
    b = bytes([9]) * len(a)
    out = BytesIO()
    worker._stream(BytesIO(a + b), out, lambda data: data[:1], 2)
    assert out.getvalue() == b"\0\t"
    for data in [a, a + b[:-1], a + b + b"X"]:
        with pytest.raises(ValueError):
            worker._stream(BytesIO(data), BytesIO(), lambda data: b"", 2)


def test_explicit_subprocess_with_known_fixture_preserves_order(tmp_path, monkeypatch):
    # This child only tests the transport. It contains no learned parameters.
    program = tmp_path / "test child.py"
    program.write_text(
        "import sys, struct\n"
        "for _ in range(2):\n"
        "    raw = sys.stdin.buffer.read(256 * 512 * 3)\n"
        "    sys.stdout.buffer.write(struct.pack('<f', raw[0]) * (512 * 1024))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(bridge, "_WORKER", program)
    camera = np.zeros((256, 512, 3), dtype=np.uint8)
    args = dict(interpreter=sys.executable, upstream=tmp_path, checkpoint=tmp_path / "unused")
    out = bridge.encode([camera + 11, camera + 32], **args)
    assert out.shape == (2, 16, 32, 1024)
    np.testing.assert_array_equal(out[:, 0, 0, 0], [11., 32.])
    for images in ([], [camera[:, :-1]], [camera.astype(float)], [camera] * 9):
        with pytest.raises(ValueError):
            bridge.encode(images, **args)
    with pytest.raises(ValueError):
        bridge.encode([camera], dino_dir=tmp_path, **args)
    program.write_text("raise SystemExit('encoder unavailable')", encoding="utf-8")
    with pytest.raises(RuntimeError, match="encoder unavailable"):
        bridge.encode([camera], **args)


def test_unavailable_runtime_rejected_before_use(tmp_path):
    cmd = [sys.executable, "-I", "-S", str(bridge._WORKER), "--upstream", str(tmp_path),
           "--checkpoint", str(tmp_path / "missing"), "--device", "cpu", "--count", "1"]
    bad = subprocess.run(cmd, capture_output=True, timeout=20)
    assert bad.returncode and not bad.stdout and b"Install torch" in bad.stderr
    source = tmp_path / "pano_jepa"
    source.mkdir()
    (source / "models.py").write_text("raise AssertionError('must not execute')", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected upstream"):
        worker._module(tmp_path, "models")


def test_rejects_non_erp_and_grayscale(tmp_path):
    path = tmp_path / "in.png"
    for mode, size in [("RGB", (64, 64)), ("L", (64, 32)), ("RGB", (16, 8))]:
        Image.new(mode, size).save(path)
        with pytest.raises(ValueError):
            bridge._read_image(path)
    Image.new("RGB", (64, 32)).save(path)
    assert bridge._read_image(path).shape == (256, 512, 3)


def test_offline_cli_estimate_is_independent_of_scoring_truth(tmp_path, capsys):
    ref = np.random.default_rng(7).normal(size=(16, 32, 1024)).astype("<f4")
    query = np.roll(ref, -8, axis=1)
    a, b = tmp_path / "ref.f32", tmp_path / "query.f32"
    a.write_bytes(ref.tobytes())
    b.write_bytes(query.tobytes())
    base = ["grids", str(a), str(b)]
    assert bridge.main(base) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["source"] == "provided" and not result["observed"]
    assert result["estimate"]["status"] == "candidate" and "evaluation" not in result
    assert bridge.main(base + ["--rotation", *map(str, np.eye(3).ravel())]) == 0
    off = json.loads(capsys.readouterr().out)
    assert off["estimate"] == result["estimate"]
    assert off["evaluation"]["all_rays"]["median_deg"] > 60.
    a.write_bytes(b"truncated")
    assert bridge.main(base) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_native_cli_works_without_external_model(tmp_path):
    ref = np.random.default_rng(6).integers(0, 256, (256, 512, 3), dtype=np.uint8)
    a, b = tmp_path / "first.png", tmp_path / "next.png"
    Image.fromarray(ref).save(a)
    Image.fromarray(np.roll(ref, -128, axis=1)).save(b)
    run = subprocess.run([sys.executable, "-m", "bridges.recon_ext.panorama", "rings", str(a), str(b)],
                         cwd=ROOT, check=True, capture_output=True, timeout=30)
    out = json.loads(run.stdout)
    assert out["source"] == "rings" and out["estimate"]["status"] == "candidate"
    np.testing.assert_allclose(out["estimate"]["rotation"],
                               [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-6)
