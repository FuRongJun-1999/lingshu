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
