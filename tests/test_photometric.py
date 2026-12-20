"""Known analytic directions and counterexamples for the optional direct fit."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from lingshu.world.recon import spherical as sp


ROOT = Path(__file__).resolve().parents[1]
# Source-only bridge, independent of cwd and test collection order.
with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(ROOT))
    from bridges.recon_ext import _photometric as direct, native_view as native


def _texture(rays):
    # A continuous field sampled separately in each camera, including at
    # the longitude seam. No image warp or known pose goes to the matcher.
    k = np.random.default_rng(409).normal(size=(3, 25)) * 9.
    x = np.sin(rays @ k) @ np.random.default_rng(12).normal(size=(25, 3))
    return np.rint(120 + 88 * np.tanh(x / 4.)).astype(np.uint8)


def _axis(cap):
    a, b, _ = np.deg2rad(cap)
    return np.array([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)])


def _assert_turn(result, expected, tol):
    assert result["status"] == "candidate" and result["observed"] is False
    r = np.asarray(result["rotation"])
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-10)
    assert np.linalg.det(r) == pytest.approx(1.)
    assert np.trace(r.T @ expected) > 1 + 2 * np.cos(np.deg2rad(tol))


def test_gain_offset_transform_matches_the_actual_descriptor_without_clipping():
    x = 2 * np.random.default_rng(4).integers(10, 104, size=(256, 512, 3), dtype=np.uint8)
    y = x // 2 + 9
    original = native.describe(y)
    snapshot = original.copy()
    adjusted = direct.normalize(x, y, original, None)
    np.testing.assert_allclose(adjusted, native.describe(x), atol=2e-6)
    np.testing.assert_array_equal(snapshot, original)


def test_analytic_rotation_and_exposure_no_cap_preserves_single_view_grids():
    c, s = np.cos(.913), np.sin(.913)
    v, u = np.cos(.325), np.sin(.325)
    pose = np.array([[c, -s*v, s*u], [s, c*v, -c*u], [0, u, v]])
    rays = sp.directions(256)
    x = _texture(rays)
    y = np.rint(.7 * _texture(rays @ pose.T) + 17).astype(np.uint8)
    a, b, result, local = native.compare(x, y, refine=True)
    assert local is None
    _assert_turn(result, pose, .06)
    quality = result["photometric"]
    assert quality["refined_mae"] < quality["seed_mae"]
    assert quality["gain"] == pytest.approx(.7, abs=.02)
    assert quality["bias"] == pytest.approx(17, abs=2)
    np.testing.assert_array_equal(a, native.describe(x))
    np.testing.assert_array_equal(b, native.describe(y))
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("cap", [(-179, 5, 23), (35, 68, 23), (155, -89, 40), (0, 0, 10)])
def test_region_cannot_affect_either_rotation_or_exposure(cap):
    rgb = np.random.default_rng(8).integers(20, 235, size=(256, 512, 3), dtype=np.uint8)
    query = np.rint(.66 * np.roll(rgb, -128, axis=1) + 15.).astype(np.uint8)
    rays = sp.directions(256)
    zone = rays @ _axis(cap) >= np.cos(np.deg2rad(cap[2]))
    _, _, result, clean = native.compare(rgb, query, cap=cap, refine=True)
    _assert_turn(result, np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), .03)
    assert clean["status"] == "supported"
    assert not clean["observed"] and clean["outlier_area"] == 0.
    for case in ("missing", "inverted", "partial", "local_offset"):
        changed = query.copy()
        if case == "missing":
            changed[zone] = 0
        elif case == "inverted":
            changed[zone] = 255 - query[zone]
        elif case == "local_offset":
            changed[zone] += 25
        else:
            core = rays @ _axis(cap) >= np.cos(np.deg2rad(cap[2] * .58))
            changed[core] = 255 - query[core]
        _, _, after, local = native.compare(rgb, changed, cap=cap, refine=True)
        assert after == result
        assert local["status"] != "supported" and not local["observed"]
        if case == "missing":
            assert local["reason"] == "low_texture"
        if case == "inverted":
            assert local["status"] == "conflict"


def test_held_out_tiles_cannot_drive_the_direct_fit():
    image = _texture(sp.directions(256))
    modified = image.copy()
    y, x = np.indices((256, 512))
    held = (y // 32 + x // 32) % 2 == 1
    modified[held] = 255 - modified[held]
    seed = dict(rotation=np.eye(3).tolist(), status="candidate", observed=False)
    mismatch = direct.refine(image, modified, seed, None)
    assert mismatch["status"] == "deferred" and mismatch["rotation"] is None
    assert mismatch["reason"] == "photometric_disagreement"
    assert mismatch["photometric"]["change_deg"] < .001
    assert mismatch["photometric"]["gain"] == pytest.approx(1.)
    assert seed["rotation"] == np.eye(3).tolist()


def test_no_seed_no_texture_rank_deficiency_and_input_contract():
    image = np.zeros((256, 512, 3), dtype=np.uint8)
    blank = native.compare(image, image, cap=(0, 0, 20), refine=True)
    assert blank[2]["rotation"] is None and blank[3]["status"] == "deferred"
    seed = dict(rotation=np.eye(3).tolist(), status="candidate", observed=False)
    for rgb in (image, image + np.arange(256, dtype=np.uint8)[:, None, None]):
        bad = direct.refine(rgb, rgb, seed, None)
        assert bad["status"] == "deferred" and bad["reason"] == "ill_conditioned_fit"
        assert bad["rotation"] is None
    with pytest.raises(ValueError, match="boolean"):
        native.compare(image, image, refine=1)


def test_refined_cli_never_uses_evaluation_pose(tmp_path):
    ref = np.random.default_rng(77).integers(0, 256, size=(256, 512, 3), dtype=np.uint8)
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.fromarray(ref).save(a)
    Image.fromarray(np.roll(ref, -128, axis=1)).save(b)
    cmd = [sys.executable, "-m", "bridges.recon_ext.panorama", "hex", str(a), str(b),
           "--refine", "--cap", "-179", "5", "23"]

    def run(extra):
        raw = subprocess.run(cmd + extra, cwd=ROOT, capture_output=True, check=True, timeout=30)
        return json.loads(raw.stdout)

    normal = run([])
    wrong = run(["--rotation", *map(str, np.eye(3).ravel())])
    assert normal["refinement"] == "photometric" and not normal["observed"]
    assert normal["region"]["status"] == "supported"
    assert wrong.pop("evaluation")["all_rays"]["median_deg"] > 60.
    assert wrong == normal


def test_global_agreement_cannot_hide_a_quiet_patch_with_a_changed_center():
    cap = (-179, 5, 23)
    rays = sp.directions(256)
    dots = rays @ _axis(cap)
    shared = 110 + np.rint(50 * np.sin(24 * rays[..., 2]))
    rgb = np.repeat(shared[..., None], 3, axis=2).astype(np.uint8)
    center = dots > np.cos(np.deg2rad(13.5))
    rgb[center] = 130
    after = rgb.copy()
    after[center] = 141
    estimate = dict(rotation=np.eye(3), photometric=dict(gain=1., bias=0.))
    region = native._regional_check(rgb, after, estimate, _axis(cap), cap[2])
    assert region["correlation"] > .95 and region["mean_abs_rgb"] < 8.
    assert region["outlier_area"] == 0. and region["max_local_mae"] > 8.
    assert region["status"] == "deferred" and not region["observed"]


def test_bad_exposure_scale_cannot_be_used_for_validation():
    image = _texture(sp.directions(256))
    dark = np.rint(.3 * image).astype(np.uint8)
    seed = dict(rotation=np.eye(3).tolist(), status="candidate", observed=False)
    bad = direct.refine(image, dark, seed, None)
    assert bad["status"] == "deferred" and bad["reason"] == "excessive_correction"
    assert bad["rotation"] is None


def test_benchmark_rejects_overlap_before_reading_images(tmp_path):
    pytest.importorskip("cv2", reason="offline HDR benchmark only")
    import csv
    from lingshu.nn.hex_view import Projection

    with (ROOT / "bench" / "cross_view_scenes.csv").open(encoding="utf-8") as stream:
        held = next(row for row in csv.DictReader(stream) if row["split"] == "confirm")
    path = tmp_path / "trained.json"
    native.save(path, Projection(np.zeros(144), np.eye(144, 32)), [held["sha256"]])
    cmd = [sys.executable, "-m", "bench.bench_photometric", str(tmp_path), "--projection", str(path),
           "--split", "confirm", "--all-donors"]
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=30)
    assert run.returncode and b"overlap between training and evaluation" in run.stderr
