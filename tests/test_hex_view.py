"""Algebraic and end-to-end checks independent of external images or weights."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from lingshu.nn import hex_view
from lingshu.world.recon import spherical as sp


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native_view", ROOT / "bridges/recon_ext/native_view.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


def test_tangent_lattice_is_centered_and_even_stacking_does_not_mix_images():
    offsets = hex_view.offsets(4)
    assert offsets.shape == (12, 12, 2)
    rays = sp.tangent_rays(offsets)
    np.testing.assert_allclose(rays[:, 6, 6], sp.directions().reshape(512, 3))
    angles = np.arccos(np.clip((rays * rays[:, 6:7, 6:7]).sum(axis=-1), -1, 1))
    assert (np.isclose(angles, np.deg2rad(4)).sum(axis=(1, 2)) == 6).all()
    rng = np.random.default_rng(7)
    patches = rng.random((3, 12, 12, 3))
    together = hex_view.pool(patches)
    assert together.shape == (3, 60)
    for i in range(3):
        np.testing.assert_allclose(hex_view.pool(patches[i:i+1]), together[i:i+1], atol=1e-6)
    np.testing.assert_allclose(hex_view.pool(np.full_like(patches, .5)), 0.)


def test_projection_preserves_shared_signal_and_suppresses_unpredictable_channels():
    rng = np.random.default_rng(10)
    shared = rng.normal(size=(1000, 2))
    x = np.column_stack([shared, rng.normal(size=(1000, 6))])
    y = np.column_stack([shared, rng.normal(size=(1000, 6))])
    w = np.ones(len(x))
    head = hex_view.fit([(x, y, w)], width=2)
    assert head.matrix.shape == (8, 2)
    # The last six channels vary independently in the two views.
    assert np.linalg.norm(head.matrix[2:]) < .001
    assert np.linalg.norm(head.matrix[:2]) > 1.
    np.testing.assert_allclose(head(x), head(y), atol=.001)
    with pytest.raises(ValueError):
        head.matrix[0, 0] = 0.
    # A zero-area input must not influence the covariance.
    extended = hex_view.fit([(np.vstack([x, y[-1]]), np.vstack([y, x[-1]]), np.r_[w, 0])], 2)
    np.testing.assert_allclose(extended.matrix @ extended.matrix.T,
                               head.matrix @ head.matrix.T, atol=1e-8)


def test_pairing_uses_the_pose_only_for_training():
    r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    ref = np.random.default_rng(15).normal(size=(16, 32, 144))
    query = np.roll(ref, -8, axis=1)
    a, b, w = native.training_pair(ref, query, r)
    np.testing.assert_array_equal(a, b)
    assert w.sum() == pytest.approx(1.)
    bad, _, _ = native.training_pair(ref, query, np.eye(3))
    assert np.linalg.norm(bad - b) > 100
    head = hex_view.fit([(a, b, w)])
    result = sp.estimate_turn(head(ref), head(query))
    assert result["status"] == "candidate" and not result["observed"]
    np.testing.assert_allclose(result["rotation"], r, atol=1e-8)
    with pytest.raises(ValueError):
        native.training_pair(ref, query, -r)


def test_corrupt_or_empty_training_data_cannot_be_frozen():
    x = np.zeros((20, 4))
    w = np.ones(20)
    for pairs in [[], [(x, x, w)], [(x, x, -w)], [(x, x, 0*w)], [(x, x[:10], w)],
                  [(x, x + np.nan, w)], [(x, x, w[:10])], [(x, x, w.astype(bool))]]:
        with pytest.raises(ValueError):
            hex_view.fit(pairs, 2)
    for offset in [np.ones((1, 2)), np.full((3, 3, 2), np.nan), np.full((3, 3, 2), 4.)]:
        with pytest.raises(ValueError):
            sp.tangent_rays(offset)
    for step in (0, np.nan, -1, True):
        with pytest.raises(ValueError):
            hex_view.offsets(step)
    with pytest.raises(ValueError):
        hex_view.pool(np.zeros((1, 12, 12, 3), np.uint8))
    with pytest.raises(ValueError):
        native.describe(np.zeros((512, 256, 3), np.uint8))


def test_artifact_round_trip_and_rejection(tmp_path):
    head = hex_view.Projection(np.zeros(144), np.eye(144, 32))
    path = tmp_path / "head.json"
    native.save(path, head, ["a" * 64])
    restored, sources = native.load(path)
    np.testing.assert_array_equal(restored.matrix, head.matrix)
    assert sources == ["a" * 64]
    with pytest.raises(FileExistsError):
        native.save(path, head, sources)
    with pytest.raises(ValueError):
        native.save(tmp_path / "duplicate", head, sources * 2)
    content = json.loads(path.read_bytes())
    content["matrix"][0][0] += .5
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        native.load(path)
    path.write_bytes(b" " * 262145)
    with pytest.raises(ValueError, match="oversized"):
        native.load(path)


def test_cli_frozen_head_two_images(tmp_path):
    rgb = np.random.default_rng(9).integers(256, size=(256, 512, 3), dtype=np.uint8)
    ref = native.describe(rgb)
    rotated = native.describe(np.roll(rgb, -128, 1))
    np.testing.assert_allclose(rotated, np.roll(ref, -8, axis=1), atol=1e-6)
    head = hex_view.Projection(np.zeros(144), np.eye(144, 32))
    path = tmp_path / "head.json"
    native.save(path, head, ["b" * 64])
    a, b = tmp_path / "first.png", tmp_path / "second.png"
    Image.fromarray(rgb).save(a)
    Image.fromarray(np.roll(rgb, -128, 1)).save(b)
    run = subprocess.run([sys.executable, "-m", "bridges.recon_ext.panorama", "hex",
                          str(a), str(b), "--projection", str(path)],
                         cwd=ROOT, capture_output=True, check=True, timeout=30)
    out = json.loads(run.stdout)
    assert out["source"] == "hex-projected" and not out["observed"]
    np.testing.assert_allclose(out["estimate"]["rotation"],
                               [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-7)


@pytest.mark.parametrize("lon,lat", [(-179, 5), (35, 68)])
def test_withheld_target_cannot_confirm_or_change_its_own_turn(lon, lat):
    ref = np.random.default_rng(8).integers(0, 256, (256, 512, 3), dtype=np.uint8)
    clean = np.roll(ref, -128, axis=1)
    a, b = np.deg2rad([lon, lat])
    axis = [np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)]
    mask = sp.directions(256) @ axis > np.cos(np.deg2rad(23))
    cap = [lon, lat, 23]
    _, _, estimate, status = native.compare(ref, clean, cap=cap)
    assert status["status"] == "supported" and status["correlation"] > .99
    assert estimate["status"] == "candidate"
    damaged = clean.copy()
    damaged[mask] = 255 - clean[mask]
    _, _, changed, check = native.compare(ref, damaged, cap=cap)
    assert check["status"] == "conflict" and not check["observed"]
    assert changed == estimate
    damaged[mask] = 0
    _, _, missing, check = native.compare(ref, damaged, cap=cap)
    assert check["status"] == "deferred" and check["reason"] == "low_texture"
    assert missing == estimate


def test_regional_failure_and_input_contract():
    a = np.zeros((256, 512, 3), dtype=np.uint8)
    _, _, estimate, local = native.compare(a, a, cap=[0, 0, 30])
    assert estimate["status"] == "deferred" and local["reason"] == "no_alignment"
    for cap in ([0, 91, 23], [0, 0, 1], [0, 0, 41], [0, 0], [True, 0, 23], [0, np.nan, 15]):
        with pytest.raises(ValueError):
            native.compare(a, a, cap=cap)


def test_evaluation_rejects_a_training_source_even_after_renaming():
    training = ["a" * 64, "b" * 64]
    with pytest.raises(ValueError, match="overlap"):
        native.check_split(training, ["c" * 64, "b" * 64])
    native.check_split(training, ["c" * 64])
    with pytest.raises(ValueError):
        native.check_split(training, [])


def test_cli_rejects_training_set_overlap(tmp_path):
    pytest.importorskip("cv2", reason="the offline HDR benchmark requires the video extra")
    import csv

    with (ROOT / "bench" / "cross_view_scenes.csv").open(encoding="utf-8") as f:
        asset = next(row for row in csv.DictReader(f) if row["split"] == "test")
    head = hex_view.Projection(np.zeros(144), np.eye(144, 32))
    checkpoint = tmp_path / "overlap.json"
    native.save(checkpoint, head, [asset["sha256"]])
    run = subprocess.run([sys.executable, "-m", "bench.bench_hex_view", str(tmp_path),
                          "--load-head", str(checkpoint), "--split", "test"],
                         cwd=ROOT, capture_output=True, timeout=30)
    assert run.returncode and b"overlap between training and evaluation" in run.stderr


def test_fixed_grids_match_dynamic_geometry_and_explicit_per_channel_smoothing():
    from lingshu.nn.hex_cnn import hex_conv, kernel_smooth

    rng = np.random.default_rng(329)
    for shape in ((1, 1, 1), (5, 4, 3), (2, 3, 11), (39, 12, 3)):
        inp = rng.normal(size=shape).astype(np.float32)
        for kernel in (kernel_smooth(), rng.normal(size=7).astype(np.float32)):
            expanded = np.repeat(kernel[None], shape[2], axis=0)
            np.testing.assert_array_equal(hex_conv(inp, kernel), hex_conv(inp, expanded))

    image = rng.integers(0, 256, (256, 512, 3), dtype=np.uint8)[:, ::-1]
    stats = []
    for rays in sp._rings():
        sample = sp.sample_erp(image, rays) / 255.
        stats.extend([sample.mean(axis=2) - .5, sample.std(axis=2)])
    blocks = [np.concatenate(stats, axis=-1).astype(np.float32)]
    for step in (4, 8):
        cells = sp.sample_erp(image, sp.tangent_rays(hex_view.offsets(step)))
        blocks.append(hex_view.pool(np.clip(cells / 255., 0., 1.)).reshape(16, 32, -1))
    np.testing.assert_array_equal(native.describe(image), np.concatenate(blocks, axis=-1))


@pytest.mark.parametrize("cap", [(-180, 0, 10), (179, -12, 23), (13, 89, 40)])
def test_cap_samples_only_complete_blocks_with_identical_report(cap, monkeypatch):
    rng = np.random.default_rng(973)
    ref = rng.integers(0, 256, (256, 512, 3), dtype=np.uint8)
    query = np.roll(ref, -128, axis=1)
    geometry = native._cap_geometry(cap)
    estimate = dict(rotation=[[0, -1, 0], [1, 0, 0], [0, 0, 1]],
                    photometric=dict(gain=.92, bias=8.1))
    rotate = sp.rotate_erp
    seen = []

    def full(source, rotation, *, mask):
        seen.append(mask.copy())
        return rotate(source, rotation)[mask]

    result = native._regional_check(ref, query, estimate, *geometry)
    monkeypatch.setattr(sp, "rotate_erp", full)
    assert native._regional_check(ref, query, estimate, *geometry) == result
    assert len(seen) == 1
    assert 0 < seen[0].sum() == result["blocks"] * 16 < 256 * 512
    axis, radius = geometry
    inside = sp.directions(256) @ axis >= np.cos(np.deg2rad(radius))
    assert not (seen[0] & ~inside).any()
    groups = seen[0].reshape(64, 4, 128, 4)
    np.testing.assert_array_equal(groups.any(axis=(1, 3)), groups.all(axis=(1, 3)))
