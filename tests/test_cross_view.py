"""Synthetic geometry is used for scoring only. No pose is given to match_views."""
import json
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from lingshu.world.recon import cross_view as cv


def texture(seed=1, size=(256, 192)):
    rng = np.random.default_rng(seed)
    planes = [np.asarray(Image.fromarray(rng.integers(256, size=(size[1]//s, size[0]//s),
                                                  dtype=np.uint8)).resize(size, Image.Resampling.BICUBIC))
              for s in (3, 6, 12)]
    return np.mean(planes, axis=0).astype(np.uint8)


def rotated(a):
    # Independent rotation and inverse pixel-center convention via Pillow.
    return np.asarray(Image.fromarray(a).rotate(16, resample=Image.Resampling.BILINEAR))


def test_matches_in_original_image_and_no_observation_side_effects():
    ref = texture()
    cur = rotated(ref)
    before = ref.copy()
    out = cv.match_views(ref, cur, regions=[[60, 50, 78, 85]])
    assert out["status"] == "candidate" and out["observed"] is False
    assert out["metrics"]["held_out_inliers"] >= 8
    assert out["regions"][0]["status"] == "supported"
    pairs = np.array(out["pairs"])
    assert len(pairs) > 50
    angle = np.deg2rad(16)
    c, s = np.cos(angle), np.sin(angle)
    center = (np.array(ref.shape[::-1]) - 1) / 2
    true = (pairs[:, :2] - center) @ [[c, -s], [s, c]] + center
    assert np.mean(np.linalg.norm(pairs[:, 2:] - true, axis=1) <= 2.) > .95
    np.testing.assert_array_equal(ref, before)
    json.dumps(out, allow_nan=False)


def test_translation_at_two_depths_conflicts_with_background():
    ref = texture()
    # Focal length 240 px, 0.2 m translation. Far plane at 6 m shifts
    # by 8 px, near plane at 2 m by 24 px. Both are static in the world.
    cur = np.roll(ref, -8, axis=1)
    cur[55:135, 56:136] = ref[55:135, 80:160]
    out = cv.match_views(ref, cur, regions=[[80, 55, 80, 80]])
    assert out["status"] == "candidate"
    assert out["regions"][0]["status"] == "conflict"
    assert abs(out["transform"][0][2] + 8) < .2
    assert not any(80 <= u < 160 and 55 <= v < 135 for u, v, _, _ in out["pairs"])


@pytest.mark.parametrize("case", ["occluded", "moving", "both", "repeat"])
def test_foreground_is_checked_even_when_background_is_stable(case):
    ref = texture(4)
    if case == "repeat":
        ref[56:128, 152:224] = ref[56:128, 32:104]
    cur = ref.copy()
    if case == "occluded":
        cur[56:128, 32:104] = 0
    if case in ("moving", "both"):
        cur[56:128, 32:104] = np.roll(ref[56:128, 32:104], 20, axis=1)
    if case == "both":
        cur = rotated(cur)
    out = cv.match_views(ref, cur, regions=[[32, 56, 72, 72]])
    assert out["status"] == "candidate"
    assert out["regions"][0]["status"] in ("deferred", "conflict")
    assert not any(32 <= u < 104 and 56 <= v < 128 for u, v, _, _ in out["pairs"])


def test_out_of_view_and_uninformative_targets():
    ref = texture()
    out = cv.match_views(ref, np.roll(ref, -30, 1), regions=[[0, 70, 40, 40], [40, 60, 8, 8]])
    assert out["status"] == "candidate"
    assert [r["reason"] for r in out["regions"]] == ["out_of_view", "too_small"]


def test_weak_input_or_no_independent_background_defers():
    ref = texture()
    for cur, boxes in [(ref * 0, []), (texture(93), []), (ref, [[0, 0, 256, 192]])]:
        out = cv.match_views(ref, cur, regions=boxes)
        assert out["status"] == "deferred" and out["reason"]
        assert out["transform"] is None and out["pairs"] == []
        assert not out["observed"]


def test_held_out_failure_cannot_be_rescued_by_perfect_fit():
    p = np.array([[x, y] for x in range(10, 300, 20) for y in range(10, 220, 20)], float)
    q = p.copy()
    withheld = (p // 40).sum(axis=1) % 2 == 1
    q[withheld] += [20., 0.]
    metrics = {}
    h, reason = cv._estimate(p, q, (320, 240), [], metrics)
    assert metrics["fit_inliers"] == metrics["fit"]
    assert h is None and reason == "held_out_disagreement"
    assert metrics["held_out_inliers"] == 0


def test_no_extrapolating_from_small_patch_or_reflected_or_folded_map():
    small = np.array([[x, y] for x in range(24) for y in range(24)])
    assert not cv._spans_frame(small, (320, 240))
    assert not cv._stable(np.diag([-1., 1., 1.]), (320, 240))
    assert not cv._stable(np.array([[1.,0,0],[0,1.,0],[-.02,0,1.]]), (320,240))


def test_dynamic_range_geometry_and_roi_contracts():
    ref = texture()
    for img in [ref.astype(bool), ref.astype(float), ref * np.nan, ref[:, :-1],
                ref[:, :, None], ref[:20], np.zeros((240, 320, 4), np.uint8)]:
        with pytest.raises(ValueError):
            cv.match_views(ref, img)
    for box in [[0, 0, 257, 12], [0, 0, True, 20], [1, 2, -1, 3], [1, 2, 3, np.nan], [4, 5]]:
        with pytest.raises(ValueError):
            cv.match_views(ref, ref, regions=[box])


def test_cli_native_scale_and_failure(tmp_path):
    a = np.repeat(texture(size=(864, 640))[..., None], 3, axis=2)
    b = np.roll(a, 27, axis=1)
    left, right = tmp_path/"left.png", tmp_path/"right.png"
    Image.fromarray(a).save(left)
    Image.fromarray(b).save(right)
    cmd = [sys.executable, "-m", "lingshu.world.recon.cross_view", str(left), str(right)]
    ok = subprocess.run(cmd + ["--pairs"], check=True, capture_output=True)
    out = json.loads(ok.stdout)
    assert out["working_size"][0] == 640
    assert abs(out["transform"][0][2] - 27.) < .2
    pairs = np.array(out["pairs"])
    assert np.max(pairs[:, 0]) > 640 and np.median(pairs[:, 2] - pairs[:, 0]) == pytest.approx(27., abs=.2)
    fail = subprocess.run(cmd + ["--roi", "0", "0", "0", "20"], capture_output=True)
    assert fail.returncode == 2 and json.loads(fail.stdout)["status"] == "error"


def test_returning_target_must_pass_a_new_local_check():
    ref = texture(4)
    box = [32, 56, 72, 72]
    cur = ref.copy()
    cur[56:128, 32:104] = 0
    uncertain = cv.match_views(ref, cur, regions=[box])
    assert uncertain["regions"][0]["reason"] == "low_texture"
    returned = cv.match_views(ref, ref, regions=[box])
    assert returned["regions"][0]["status"] == "supported"
    assert not returned["observed"] and not uncertain["observed"]


def test_overlap_mask_includes_gradient_support_and_never_wraps():
    y, x = np.mgrid[:48, :64]
    aligned, valid = cv._resample(x, np.array([[1., 0., -5.5], [0., 1., 0.], [0., 0., 1.]]))
    assert not valid[:, :6].any() and valid[:, 6:].all()
    assert np.all(aligned[:, 6] == .5)
    points = np.array([[14, 9], [15, 9], [54, 38]])
    assert cv._supported(points, valid).tolist() == [False, True, True]


def test_scene_manifest_keeps_each_source_in_one_split():
    import csv
    from collections import Counter
    from pathlib import Path

    manifest = Path(__file__).resolve().parents[1] / "bench" / "cross_view_scenes.csv"
    with manifest.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(set(r["asset"] for r in rows)) == len(set(r["sha256"] for r in rows)) == len(rows)
    assert Counter((r["group"], r["split"]) for r in rows) == {
        (group, split): count for group in ("indoor", "outdoor")
        for split, count in (("train", 12), ("dev", 4), ("test", 8), ("unseen", 12), ("confirm", 8),
                             ("highlight", 12))}
