"""Known rectified shifts, ambiguous scenes and the independent scoring path."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageFilter
import pytest

from lingshu.world.recon import _rectified, cross_view


ROOT = Path(__file__).resolve().parents[1]


def _pair(seed=73, disparity=12, shape=(144, 224)):
    rng = np.random.default_rng(seed)
    a = rng.integers(24, 230, size=shape, dtype=np.uint8)
    b = rng.integers(24, 230, size=shape, dtype=np.uint8)
    b[:, :-disparity] = a[:, disparity:]
    return a, b


def _points(a, b, limit=48):
    result = cross_view.match_rectified(a, b, max_disparity=limit)
    assert result["schema"] == "lingshu.rectified-pairs/1"
    assert result["status"] == "candidate" and not result["observed"]
    assert result["metrics"]["supported"] == len(result["pairs"])
    assert "transform" not in result and "depth" not in result
    json.dumps(result, allow_nan=False)
    points = np.asarray(result["pairs"])
    x, y, u, v = points.T
    np.testing.assert_array_equal(y, v)
    assert np.all((0 <= u) & (u < x) & (x < a.shape[1]) & (x - u < limit))
    return points


def test_rectified_exposure_and_coordinate_convention():
    a, b = _pair()
    b = np.rint(.52 * b + 15.).astype(np.uint8)
    x, y, u, v = _points(a, b).T
    assert len(x) > 240
    assert np.max(np.abs(x - u - 12.)) < .1
    assert np.unique(np.column_stack([x, y]), axis=0).shape[0] == len(x)
    # Work at half scale and map back to native pixel centres.
    a, b = _pair(shape=(144, 1024))
    a, b = [np.repeat(np.repeat(img, 2, axis=1), 2, axis=0) for img in (a, b)]
    x, y, u, v = _points(a, b, limit=92).T
    assert np.median(np.abs(x - u - 24.)) < .1
    np.testing.assert_allclose(np.mod(x, 2), .5)
    np.testing.assert_allclose(np.mod(y, 2), .5)


def test_subpixel_disparity_on_band_limited_texture():
    a, _ = _pair()
    a = np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(1.2)))
    b = np.rint(.5 * np.roll(a, -12, 1) + .5 * np.roll(a, -13, 1)).astype(np.uint8)
    x, _, u, _ = _points(a, b).T
    assert len(x) > 200
    assert np.percentile(abs(x - u - 12.5), 95) < .1


def test_correlation_matches_unmodified_patch_arithmetic():
    rng = np.random.default_rng(634)
    a = rng.random((7, 1, 81), dtype=np.float32) * 255.
    b = rng.random((7, 129, 81), dtype=np.float32) * 255.
    a[1] = 128.
    b[2, 0] = 0.
    b[4, 1] = a[4, 0]
    b[5, 2] = 255. - a[5, 0]
    b[6, 3] *= 1e-8

    def standard(patch):
        diff = patch - patch.mean(axis=-1, keepdims=True)
        std = np.sqrt((diff * diff).mean(axis=-1))
        return diff / np.maximum(std[..., None], 1e-5), std

    x, first_std = standard(a)
    y, second_std = standard(b)
    expected = (x * y).mean(axis=-1)
    normalized = a.copy()
    np.testing.assert_array_equal(_rectified._normalize_inplace(normalized), first_std)
    normalized.flags.writeable = False
    corr, std = _rectified._correlate(normalized, b.copy())
    np.testing.assert_array_equal(std, second_std)
    np.testing.assert_array_equal(corr, expected)


@pytest.mark.parametrize("limit", [8, 64, 192, 256])
def test_other_batch_boundaries_match_and_leave_inputs_untouched(monkeypatch, limit):
    a, b = _pair(seed=limit, disparity=5, shape=(136, 336))
    a, b = a[::-1], b[::-1]
    saved = (a.copy(), b.copy())
    a.flags.writeable = b.flags.writeable = False
    for width in (limit + 1, 2 * limit + 1):
        indices = np.arange(499)
        groups = [indices[s] for s in _rectified._batches(len(indices), width)]
        np.testing.assert_array_equal(np.concatenate(groups), indices)
        assert max(map(len, groups)) * width <= 2048

    def check():
        return cross_view.match_rectified(a, b, max_disparity=limit, ranked=True)

    actual = check()
    assert actual["status"] == "candidate"

    def fixed_batches(count, width):
        return (slice(i, i + 11) for i in range(0, count, 11))

    monkeypatch.setattr(_rectified, "_batches", fixed_batches)
    assert actual == check()
    np.testing.assert_array_equal(a, saved[0])
    np.testing.assert_array_equal(b, saved[1])


def test_two_depths_stay_separate_and_invalid_right_strip_has_no_support():
    # Distinct constant disparities above/below a horizontal boundary.
    a1, b1 = _pair(61, 8)
    a2, b2 = _pair(62, 24)
    a = np.vstack([a1, a2])
    b = np.vstack([b1, b2])
    b[:, 90:145] = 0
    x, y, u, _ = _points(a, b).T
    assert not np.any((u > 95) & (u < 140))
    for zone, disparity in [(y < 135, 8.), (y > 153, 24.)]:
        assert zone.sum() > 70
        assert np.max(abs((x - u)[zone] - disparity)) < .1


@pytest.mark.parametrize("variant", [
    "flat", "repeat", "identical", "swapped", "different", "up", "down", "too_far", "limit"
])
def test_wrong_or_ambiguous_pairs_supply_no_3d_evidence(variant):
    a, b = _pair()
    limit = 40
    if variant == "flat":
        b[:] = 128
    elif variant == "repeat":
        a = np.tile(a[:, :16], (1, 14))
        b = np.roll(a, -4, axis=1)
    elif variant == "identical":
        b = a.copy()
    elif variant == "swapped":
        a, b = b, a
    elif variant == "different":
        b = _pair(123)[1]
    elif variant in ("up", "down"):
        b = np.roll(b, -1 if variant == "up" else 1, axis=0)
    elif variant == "too_far":
        limit = 8
    else:
        limit = 12
    result = cross_view.match_rectified(a, b, max_disparity=limit)
    assert result["status"] == "deferred" and result["pairs"] == []
    assert not result["observed"]
    if variant in ("up", "down"):
        assert result["reason"] == "row_disagreement"
        assert result["metrics"]["row_votes"] >= 12


def test_isolated_region_cannot_cover_the_frame():
    a, b = _pair()
    a[65:] = b[65:] = 0
    a[:, 65:] = b[:, 65:] = 0
    result = cross_view.match_rectified(a, b, max_disparity=32)
    assert result["reason"] == "limited_coverage"
    assert result["status"] == "deferred" and not result["pairs"]


def test_candidate_budget_and_input_validation():
    a, b = _pair(shape=(300, 600))
    pts = _rectified._corners(a.astype(float))
    x, y = pts.T
    assert len(pts) <= 500
    assert np.bincount((y * 8 // 300) * 12 + x * 12 // 600).max() <= 20
    for limit in (True, 3, 0, -8, 8., np.nan, 257, 600):
        with pytest.raises(ValueError):
            cross_view.match_rectified(a, b, max_disparity=limit)
    for image in (b[:-1], b.astype(float), np.zeros((300, 600, 4), np.uint8)):
        with pytest.raises(ValueError):
            cross_view.match_rectified(a, image, max_disparity=64)


def test_rectified_cli_is_explicit_and_does_not_ignore_roi(tmp_path, capsys):
    a, b = _pair()
    files = [str(tmp_path / name) for name in ("a.png", "b.png")]
    for frame, file in zip((a, b), files):
        Image.fromarray(frame).convert("RGB").save(file)
    assert cross_view.main(files + ["--rectified", "32"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["pair_count"] >= 200 and "pairs" not in result
    assert cross_view.main(files + ["--rectified", "32", "--pairs"]) == 0
    full = json.loads(capsys.readouterr().out)
    assert len(full.pop("pairs")) == result["pair_count"] and full == result
    with pytest.raises(SystemExit) as exc:
        cross_view.main(files + ["--rectified", "32", "--roi", "0", "0", "64", "64"])
    assert exc.value.code == 2
    assert cross_view.main(files + ["--rectified", "-2"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_benchmark_rejects_modified_inputs_before_decoding(tmp_path):
    base = [sys.executable, "-m", "bench.bench_rectified", str(tmp_path)]
    (tmp_path / "MiddEval3-data-Q.zip").write_bytes(b"invalid")
    folder = tmp_path / "Backpack-perfect"
    folder.mkdir()
    (folder / "im0.png").write_bytes(b"not an image")
    for split in ("dev", "extra"):
        run = subprocess.run([*base, "--split", split], cwd=ROOT, capture_output=True, timeout=30)
        assert run.returncode and b"unexpected Middlebury" in run.stderr


def test_benchmark_respects_ground_truth_mask_and_byte_order():
    # Import this source-only benchmark by its exact path, independent of cwd.
    import importlib.util

    spec = importlib.util.spec_from_file_location("stereo_bench", ROOT / "bench" / "bench_rectified.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    bottom_up = np.array([[8, 9, 10, 11], [np.inf, 1, 2, 3]], dtype="<f4")
    data = b"Pf\n4 2\n-0.003922\n" + bottom_up.tobytes()
    d = bench._pfm(data)
    assert d[1, 0] == 8 and d[0, 3] == 3
    mask = np.array([[255, 0, 128, 255], [255] * 4])
    pairs = [[i, 0, 0, 0] for i in range(4)]
    scores = bench.score(pairs, d, mask)
    assert scores["within_1"] == scores["scored"] == scores["occluded"] == 1
    assert scores["unscored"] == 3 and "occluded" not in bench.score(pairs, d, None)
    assert bench.score([], d, mask)["median_px"] is None
    with pytest.raises(ValueError):
        bench.score([[.5, 0, 0, 0]], d, mask)
    with pytest.raises(ValueError):
        bench._pfm(data.replace(b"Pf", b"PF"))


def _scalar_order(a, b, pairs):
    # Independent, one patch at a time in the original (unscaled) images.
    patches = []
    ratios = []
    for x, y, u, _ in pairs:
        left = np.asarray([[a[int(y)+i, int(x)+j] for j in range(-4, 5)] for i in range(-4, 5)], float)
        right = np.asarray([np.interp(u + np.arange(-4, 5), np.arange(b.shape[1]), b[int(y)+i])
                            for i in range(-4, 5)])
        ratios.append(max(1., left.std()) / max(1., right.std()))
        patches.append((left[2:-2, 2:-2], right[2:-2, 2:-2]))
    gain = min(2.5, max(.4, np.median(ratios)))
    scores = []
    for left, right in patches:
        right = gain * right
        delta = left - right
        error = np.abs(delta - delta.mean()).mean()
        average = (left + right) / 2.
        dx = average[:, 1:] - average[:, :-1]
        scores.append((error + 1.) / (np.sqrt((dx * dx).mean()) + 3.))
    return np.argsort(scores, kind="stable")


def test_ranked_is_a_permutation_of_the_same_checked_subpixel_points():
    a, b = _pair()
    b = np.rint(.7 * b + 18).astype(np.uint8)
    original = cross_view.match_rectified(a, b, max_disparity=48)
    ranked = cross_view.match_rectified(a, b, max_disparity=48, ranked=True)
    first, prioritized = original.pop("pairs"), ranked.pop("pairs")
    assert original == ranked and original["status"] == "candidate"
    assert first != prioritized and sorted(first) == sorted(prioritized)
    order = _scalar_order(a, b, first)
    np.testing.assert_array_equal(np.asarray(first)[order], prioritized)
    assert ranked["observed"] is False


def test_order_uses_working_pixels_and_preserves_native_centers():
    a, b = _pair(shape=(123, 1024))

    def ranked(x, y, bound):
        result = cross_view.match_rectified(x, y, max_disparity=bound, ranked=True)
        assert result["status"] == "candidate"
        return np.asarray(result["pairs"])

    big = [np.repeat(np.repeat(im, 2, axis=0), 2, axis=1) for im in (a, b)]
    expected = 2 * ranked(a, b, 48) + .5
    np.testing.assert_array_equal(ranked(*big, 96), expected)


def test_local_stability_penalizes_noise_and_preserves_ties():
    # Identical horizontal ramps with different constant offsets tie.
    # Centre corruption alone must demote the first proposal.
    left = np.broadcast_to(np.arange(48, dtype=float) * 3., (32, 48))
    right = left + 17.
    points = np.array([[12, 10], [25, 10], [38, 10], [12, 22], [25, 22], [38, 22]])
    target = points - [6.5, 0.]
    np.testing.assert_array_equal(_rectified.rank_order(left, right, points, target), np.arange(6))
    right[10, 5] += 60.
    np.testing.assert_array_equal(_rectified.rank_order(left, right, points, target), [1, 2, 3, 4, 5, 0])


def test_rank_flag_never_recovers_a_rejected_pair(monkeypatch):
    a, b = _pair()

    def forbidden(*_):
        pytest.fail("a deferred frame cannot be ranked")

    monkeypatch.setattr(_rectified, "rank_order", forbidden)
    for bad in (a, np.roll(b, -1, axis=0), np.zeros_like(b), _pair(991)[1]):
        plain = cross_view.match_rectified(a, bad, max_disparity=48)
        assert plain["status"] == "deferred"
        assert cross_view.match_rectified(a, bad, max_disparity=48, ranked=True) == plain
    for flag in (1, None, "True", np.bool_(False)):
        with pytest.raises(ValueError, match="ranked"):
            cross_view.match_rectified(a, b, max_disparity=48, ranked=flag)


def test_cli_ranking_is_opt_in_for_rectified_pair_output(tmp_path, capsys):
    a, b = _pair()
    files = [str(tmp_path / name) for name in ("a.png", "b.png")]
    for image, path in zip((a, b), files):
        Image.fromarray(image).save(path)
    for args in (["--ranked", "--pairs"], ["--ranked", "--rectified", "48"]):
        with pytest.raises(SystemExit) as exc:
            cross_view.main(files + args)
        assert exc.value.code == 2
        assert "--ranked requires" in capsys.readouterr().err
    assert cross_view.main(files + ["--rectified", "48", "--pairs", "--ranked"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result.pop("pair_count") == len(result["pairs"])
    assert result == cross_view.match_rectified(a, b, max_disparity=48, ranked=True)


def test_ranking_benchmark_checks_sources_and_applies_budget_before_mask(tmp_path):
    # Exercise the public benchmark in a source checkout, with no downloads.
    script = """
import numpy as np
from bench.bench_rectified_order import _score
p = np.array([[x, 0, 0, 0] for x in range(1, 5)], float)
d = np.array([[0, np.nan, 1, 1, 1]], float)
s = _score(p, d)
assert s['50']['scored'] == 1 and s['50']['unscored'] == 1
assert s['50']['over_1'] == 0
assert s['75']['over_1'] == 1 and s['75']['over_2'] == 0
assert s['100']['over_2'] == 1 and s['100']['over_half'] == 3
assert np.isclose(s['curve'], (0. + .5 + 2./3) / 3)
assert _score(p, d * np.nan)['curve'] is None
"""
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True, timeout=30)
    for split, file in (("eth", "delivery_area_1l/im0.png"), ("mobile", "artroom1/im0.png"),
                        ("lamps", "Aloe-2views-3illum-3exp.zip")):
        path = tmp_path / file
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"invalid")
        run = subprocess.run([sys.executable, "-m", "bench.bench_rectified_order", str(tmp_path),
                              "--split", split], cwd=ROOT, capture_output=True, timeout=30)
        assert run.returncode and b"unexpected benchmark file digest" in run.stderr


def test_runtime_benchmark_separates_warmup_and_allocation_tracking():
    script = """
from hashlib import sha256
import json
import numpy as np
from bench.bench_rectified_runtime import _run
from lingshu.world.recon.cross_view import match_rectified

a = np.random.default_rng(91).integers(0, 256, size=(90, 160), dtype=np.uint8)
b = np.roll(a, -8, axis=1)
inputs = [('synthetic', 'shift', 'same', 24, a, b)]
for memory in (False, True):
    report = _run(inputs, 1, memory)
    assert report['initial']['iteration'] == 0
    assert report['initial']['checksum'] == report['cases'][0]['checksum']
    assert [r['ranked'] for r in report['cases']] == [False, True]
    for r in report['cases']:
        assert r['iteration'] == 1 and r['status'] == 'candidate'
        assert ('peak_bytes' in r) == memory and ('ms' in r) != memory
        actual = match_rectified(a, b, max_disparity=24, ranked=r['ranked'])
        data = json.dumps(actual, sort_keys=True, allow_nan=False).encode()
        assert r['checksum'] == sha256(data).hexdigest()
"""
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True, timeout=30)
