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


@pytest.mark.parametrize("module, split, extra", [
    ("bench_photometric", "confirm", ["--all-donors"]),
    ("bench_highlights", "highlight", ["--details"]),
])
def test_benchmark_rejects_overlap_before_reading_images(tmp_path, module, split, extra):
    pytest.importorskip("cv2", reason="offline HDR benchmark only")
    import csv
    from lingshu.nn.hex_view import Projection

    with (ROOT / "bench" / "cross_view_scenes.csv").open(encoding="utf-8") as stream:
        held = next(row for row in csv.DictReader(stream) if row["split"] == split)
    path = tmp_path / "trained.json"
    native.save(path, Projection(np.zeros(144), np.eye(144, 32)), [held["sha256"]])
    cmd = [sys.executable, "-m", f"bench.{module}", str(tmp_path), "--projection", str(path),
           "--split", split, *extra]
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=30)
    assert run.returncode and b"overlap between training and evaluation" in run.stderr


@pytest.mark.parametrize("mount", [(180, 0, 30), (10, 90, 10), (-70, -81, 40)])
def test_mount_is_excluded_from_both_views_without_changing_the_grids(mount):
    rays = sp.directions(256)
    zone = rays @ _axis(mount) >= np.cos(np.deg2rad(mount[2]))
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    x = _texture(rays)
    y = np.rint(.72 * np.roll(x, -128, axis=1) + 12.).astype(np.uint8)

    def estimate(a, b):
        first, second, result, local = native.compare(a, b, refine=True, mount_mask=mount)
        assert local is None and result["mount_mask"] == list(mount)
        np.testing.assert_array_equal(first, native.describe(a))
        np.testing.assert_array_equal(second, native.describe(b))
        _assert_turn(result, rotation, .05)
        assert result["photometric"]["residual_flow_deg"] < .05
        return result

    clean = estimate(x, y)
    a, b = x.copy(), y.copy()
    a[zone] = 255
    b[zone] = 0
    assert estimate(a, y) == estimate(x, b) == estimate(a, b) == clean


def test_mount_on_an_oblique_turn_checks_the_inverse_too(monkeypatch):
    mount = (-170, 33, 22)
    rays = sp.directions(256)
    c, s = np.cos(.91), np.sin(.91)
    v, u = np.cos(.37), np.sin(.37)
    rotation = np.array([[c, -s*v, s*u], [s, c*v, -c*u], [0, u, v]])
    x = _texture(rays)
    y = _texture(rays @ rotation.T)

    def estimate():
        return native.compare(x, y, refine=True, mount_mask=mount)[2]

    clean = estimate()
    _assert_turn(clean, rotation, .06)
    zone = rays @ _axis(mount) >= np.cos(np.deg2rad(mount[2]))
    x[zone], y[zone] = 0, 255
    assert estimate() == clean

    def flow(ref, cur, geometry, turn, gain, bias):
        return .26 if turn[0, 1] > 0. else 0.

    monkeypatch.setattr(direct, "_residual_flow", flow)
    rejected = estimate()
    assert rejected["reason"] == "inconsistent_motion" and rejected["rotation"] is None
    assert rejected["photometric"]["residual_flow_deg"] == .26


def test_mount_rejects_coherent_nonrotational_motion_on_the_sphere():
    rays = sp.directions(256)
    # Identical angular texture on a sphere at unit range, viewed from a
    # displaced optical center. Intersect each new ray with that sphere.
    offset = np.array([.009, .006, -.007])
    c = rays @ offset
    distance = np.sqrt(1 - offset @ offset + c * c) - c
    x = _texture(rays)
    y = _texture(offset + distance[..., None] * rays)
    plain = native.compare(x, y, refine=True)[2]
    assert plain["status"] == "candidate"
    result = native.compare(x, y, refine=True, mount_mask=(180, 0, 30))[2]
    assert result["status"] == "deferred" and result["rotation"] is None
    assert result["reason"] == "inconsistent_motion" and result["observed"] is False
    assert result["photometric"]["residual_flow_deg"] > .25


def test_mount_requires_explicit_fit_valid_geometry_and_independent_texture():
    x = np.zeros((256, 512, 3), np.uint8)
    mount = (180, 0, 30)
    with pytest.raises(ValueError, match="requires refinement"):
        native.compare(x, x, mount_mask=mount)
    with pytest.raises(ValueError, match="combined with cap"):
        native.compare(x, x, refine=True, cap=mount, mount_mask=mount)
    for invalid in ((), (0, 0, True), (np.nan, 0, 20), (181, 0, 20), (1, 2, 41)):
        with pytest.raises(ValueError):
            native.compare(x, x, refine=True, mount_mask=invalid)
    x[sp.directions(256) @ _axis(mount) > np.cos(np.deg2rad(30))] = 255
    estimate, local = native.compare(x, x, refine=True, mount_mask=mount)[2:]
    assert estimate["status"] == "deferred" and estimate["rotation"] is None
    assert local is None and estimate["observed"] is False
    blank = np.zeros((64, 128))
    assert direct._residual_flow(blank, blank, native._cap_geometry(mount), np.eye(3), 1., 0.) is None


def test_mount_cli_has_no_local_claim_and_never_uses_the_evaluation_pose(tmp_path):
    x = _texture(sp.directions(256))
    source = tmp_path / "ref.png"
    other = tmp_path / "cur.png"
    Image.fromarray(x).save(source)
    Image.fromarray(np.roll(x, -128, axis=1)).save(other)
    args = [sys.executable, "-m", "bridges.recon_ext.panorama", "hex", str(source), str(other),
            "--mount-mask", "180", "0", "30"]

    def run(extra, code):
        proc = subprocess.run(args + extra, cwd=ROOT, capture_output=True, timeout=30)
        assert proc.returncode == code
        return json.loads(proc.stdout)

    assert run([], 2)["status"] == "error"
    result = run(["--refine"], 0)
    assert "region" not in result and result["observed"] is False
    estimate = result["estimate"]
    assert estimate["mount_mask"] == [180, 0, 30]
    _assert_turn(estimate, np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), .03)
    scored = run(["--refine", "--rotation", *map(str, np.eye(3).ravel())], 0)
    scored.pop("evaluation")
    assert scored == result


def test_offline_robot_plan_keeps_fresh_frames_apart_and_counts_all_translations(tmp_path):
    pytest.importorskip("cv2", reason="optional robot benchmark")
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(ROOT))
        from bench import bench_mount_mask as bench

    groups = dict(bench._groups(3))
    selected = [i for pair in groups["same"] for i in pair]
    diagnostic = {i for g in ("diag3", "pilot", "pilot_shift") for pair in groups[g] for i in pair}
    diagnostic.update(k + offset for k in range(0, 720, 144) for offset in (75, 77, 83, 113))
    assert len(selected) == len(set(selected)) == 280
    assert diagnostic.isdisjoint(selected)
    assert all(a // 144 == b // 144 for a, b in groups["same"])
    assert groups["reverse"] == [(b, a) for a, b in groups["same"]]
    assert len(groups["translated"]) == 224 and len(groups["extra"]) == 896
    shifted = groups["translated"] + groups["extra"]
    assert len(set(shifted)) == len(shifted)
    assert all(a // 144 != b // 144 and a in selected and b in selected for a, b in shifted)
    (tmp_path / "Sequence3.zip").write_bytes(b"no data")
    with pytest.raises(ValueError, match="wrong size"):
        bench.evaluate(tmp_path, 3, None)

    pose = np.zeros((3, 6))
    pose[1:, 5] = np.pi / 2
    pose[2, 1] = .04
    r = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    rows = [dict(first=0, second=i, group="same" if i == 1 else "translated",
                 estimate=dict(rotation=r), method="masked") for i in (1, 2)]
    bench._score(rows, pose)
    result = bench.summarize(rows)
    assert result["same"]["masked"]["within_5"] == 1
    assert result["shift_40mm"]["masked"]["candidates"] == 1
    assert "within_5" not in result["shift_40mm"]["masked"]


@pytest.mark.parametrize("saturated", [0, 255])
def test_clipping_can_hide_a_replacement_even_with_perfect_global_agreement(saturated):
    cap = (-179, 5, 23)
    rays = sp.directions(256)
    axis = _axis(cap)
    core = rays @ axis >= np.cos(np.deg2rad(15.))
    ref = _texture(rays)
    ref[core] = 245 if saturated else 9
    gain, bias = (1.2, 4.) if saturated else (1., -25.)
    alternative = ref.copy()
    alternative[core] = 219 if saturated else 17

    def expose(x):
        return np.rint(np.clip(gain * x + bias, 0., 255.)).astype(np.uint8)

    # Two different center patches produce the very same 8-bit input.
    assert np.all(ref[core] != alternative[core])
    query = expose(alternative)
    np.testing.assert_array_equal(query, expose(ref))
    estimate = dict(rotation=np.eye(3), photometric=dict(gain=gain, bias=bias))
    local = native._regional_check(ref, query, estimate, axis, cap[2])
    assert local["correlation"] > .99 and local["min_structure"] > .99
    assert local["min_usable_blocks"] == 0
    assert local["status"] == "deferred" and local["reason"] == "clipped_subregion"
    assert not local["observed"]


def test_shared_color_channels_count_before_averaging_clipped_blocks():
    cap = (0, 0, 23)
    rays = sp.directions(256)
    axis = _axis(cap)
    core = rays @ axis >= np.cos(np.deg2rad(15.))
    ref = _texture(rays)
    i, j = np.indices(core.shape)
    # Black/white endpoint samples look like usable gray after pooling.
    ref[core] = (255 * ((i + j) % 2))[core, None]
    est = dict(rotation=np.eye(3), photometric=dict(gain=1., bias=0.))
    local = native._regional_check(ref, ref, est, axis, cap[2])
    assert local["reason"] == "clipped_subregion" and local["min_usable_blocks"] == 0
    # One jointly measurable channel suffices when all checks still pass.
    ref[core, 1] = 140
    supported = native._regional_check(ref, ref, est, axis, cap[2])
    assert supported["status"] == "supported" and not supported["observed"]


def test_clipped_exposure_refit_cannot_use_the_held_out_target():
    cap = (-179, 5, 23)
    rays = sp.directions(256)
    x = _texture(rays) + 25
    y = np.rint(np.clip(1.2 * np.roll(x, -128, axis=1) + 4., 0., 255.)).astype(np.uint8)
    _, _, estimate, clean = native.compare(x, y, refine=True, cap=cap)
    _assert_turn(estimate, np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), .15)
    light = estimate["photometric"]
    assert light["gain"] == pytest.approx(1.2, abs=.01)
    assert light["bias"] == pytest.approx(4., abs=1.)
    assert light["clipped_fraction"] > .02 and light["rgb_mae_reduction"] >= .25
    assert clean["status"] == "supported"
    y[rays @ _axis(cap) >= np.cos(np.deg2rad(23))] = 255
    after, local = native.compare(x, y, refine=True, cap=cap)[2:]
    assert estimate == after
    assert local["status"] == "deferred"
    json.dumps(after, allow_nan=False)


def test_no_clipping_or_no_contrast_yields_no_response_override():
    x = _texture(sp.directions(256))
    flat = np.full_like(x, 110)
    geometry = native._cap_geometry((0, 0, 23))
    for source, target in ((x, x), (x, np.full_like(x, 255)), (flat, x + 47)):
        assert direct._highlight_fit(source, target, geometry, np.eye(3), 1., 0.) is None


def test_response_fitted_to_clipped_tiles_must_also_help_on_unseen_tiles():
    x = _texture(sp.directions(256)) + 25
    y = np.rint(np.clip(1.2 * x + 4., 0., 255.)).astype(np.uint8)
    geometry = native._cap_geometry((35, 68, 23))
    assert direct._highlight_fit(x, y, geometry, np.eye(3), 1., 0.) is not None
    # Keep the exact same fit samples. Only the separate check tiles now
    # favor the initial model. A fit on its own cannot override it.
    i, j = np.indices(y.shape[:2])
    check = (i // 32 + j // 32) % 2 == 1
    y[check] = x[check]
    assert direct._highlight_fit(x, y, geometry, np.eye(3), 1., 0.) is None


def test_substitution_benchmark_counts_invisible_changes_and_reuses_noise():
    pytest.importorskip("cv2", reason="offline HDR benchmark only")
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(ROOT))
        from bench import bench_highlights as bench

    cap = (-179, 5, 23)
    rays = sp.directions(256)
    x = np.full(rays.shape, 219, dtype=np.uint8)
    donor = np.full_like(x, 245)

    def checks(other, noise):
        responses = bench._responses(x, noise)
        estimates = {key: dict(rotation=None) for key in responses}
        rows = list(bench._replacements(x, x, other, cap, rays, estimates, responses, noise))
        assert all(r["status"] == "deferred" and r["reason"] == "no_alignment" for r in rows)
        return rows

    rows = checks(donor, None)
    assert len(rows) == 9
    assert all((r["changed_pixels"] > 0) == (r["case"] == "clean") for r in rows)
    rows = checks(x, np.random.default_rng(71).normal(0., 2., x.shape))
    assert len(rows) == 12 and all(r["changed_pixels"] == 0 for r in rows)
