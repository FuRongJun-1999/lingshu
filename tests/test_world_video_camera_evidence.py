"""Evidence checks for global camera motion in the presence of foreground motion."""

import json

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
from lingshu.world_video.perception import CameraMotionEstimator, _balanced_similarity


def _texture(seed):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, size=(224, 320), dtype=np.uint8)
    return cv2.GaussianBlur(image, (5, 5), 0.75)


def test_fully_excluded_motion_is_not_camera_motion_and_checkpoint_advances():
    prev = _texture(19)
    current = np.roll(prev, -8, axis=1)
    camera = CameraMotionEstimator()
    assert camera.update(prev)["evidence"]["reason"] == "first_or_resized"
    bad = camera.update(current, exclude_boxes=[(0, 0, 161, 224), (161, 0, 159, 224)])
    assert not bad["valid"] and bad["evidence"]["reason"] == "no_background"
    assert bad["evidence"]["background_fraction"] == 0
    assert bad["matrix"] == [1, 0, 0, 0, 1, 0]
    resumed = CameraMotionEstimator(json.loads(json.dumps(camera.state())))
    following = np.roll(current, 4, axis=1)
    good = camera.update(following)
    assert good == resumed.update(following)
    assert good["valid"] and good["dx"] == pytest.approx(4, abs=0.4)


def test_excluded_object_does_not_override_remaining_background_strip():
    left, right = _texture(16), _texture(23)
    prev = left.copy()
    current = np.roll(left, 6, axis=1)
    prev[:, :256] = right[:, :256]
    current[:, :248] = right[:, 8:256]
    camera = CameraMotionEstimator()
    camera.update(prev)
    motion = camera.update(current, exclude_boxes=[[0, 0, 256, 224]])
    data = motion["evidence"]
    assert 0 < data["background_fraction"] < 0.25
    assert motion["valid"] and motion["dx"] == pytest.approx(6, abs=0.8)
    assert data["reason"] == "estimated"
    assert data["corners"] >= data["tracks"] >= data["ransac_inliers"] >= motion["inliers"]
    assert data["corner_support"] >= camera.MIN_CORNER_SUPPORT
    assert data["median_error_small_px"] < 1
    json.dumps(motion, allow_nan=False)


def test_unmarked_patch_has_local_motion_but_no_global_support():
    frame = np.full((224, 320), 128, dtype=np.uint8)
    frame[60:140, 112:200] = _texture(4)[60:140, 112:200]
    camera = CameraMotionEstimator()
    camera.update(frame)
    motion = camera.update(np.roll(frame, -8, axis=1))
    assert not motion["valid"] and motion["dx"] == 0
    assert motion["evidence"]["reason"] == "local_support"
    assert motion["inliers"] >= camera.MIN_INLIERS
    assert motion["confidence"] > 0.8


def test_low_corner_survival_cannot_be_hidden_by_perfect_round_trip(monkeypatch):
    # Ten perfect correspondences spaced across the frame, out of 60 original corners.
    points = np.array([(10 + 14 * x, 10 + 17 * y) for y in range(6) for x in range(10)], dtype=np.float32)
    points = points.reshape(-1, 1, 2)
    status = np.zeros((len(points), 1), dtype=np.uint8)
    status[::6] = 1
    monkeypatch.setattr(cv2, "goodFeaturesToTrack", lambda *a, **kw: points.copy())
    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", lambda a, b, pts, *args, **kw: (pts, status, None))
    camera = CameraMotionEstimator()
    camera.update(_texture(2))
    motion = camera.update(_texture(3))
    assert not motion["valid"] and motion["confidence"] == 1
    assert motion["evidence"]["reason"] == "few_survivors"
    assert motion["evidence"]["corner_support"] == pytest.approx(10 / 60, abs=1e-5)


def test_region_weighting_limits_texture_density_bias_and_respects_similarity():
    # Four sparse regions agree on the shift. One textured region contains
    # many more votes, all shifted one extra pixel to the right.
    sparse = np.array([[20, 10], [140, 10], [20, 90], [140, 90]], float)
    dense = np.array([[50 + i, 45 + j] for i in range(6) for j in range(6)], float)
    start = np.vstack((sparse, dense))
    end = start + [2.0, 1.0]
    end[len(sparse) :, 0] += 1.0
    initial = np.array([[1.0, 0.0, 2.5], [0.0, 1.0, 1.0]])
    result = _balanced_similarity(initial, start, end, 160, 112)
    center = np.array([80.0, 56.0, 1.0])
    assert abs((result @ center)[0] - 82.0) < 0.25
    exact = np.array([[0.99, -0.1, 2.0], [0.1, 0.99, 1.0]])
    expected = start @ exact[:, :2].T + exact[:, 2]
    assert _balanced_similarity(initial, start, expected, 160, 112) == pytest.approx(exact)
    assert _balanced_similarity(initial, np.ones_like(start), end, 160, 112) is None


def test_dominant_detection_compared_on_exterior_tracks_even_at_startup():
    from lingshu.world_video.engine import VideoWorld
    from lingshu.world_video.session import _camera_motion

    background, plate = _texture(16), _texture(23)
    prev = background.copy()
    prev[:, :256] = plate[:, :256]
    current = np.roll(background, 6, axis=1)
    current[:, :248] = plate[:, 8:256]
    world = VideoWorld(320, 224)
    world.step(0, 0.0, [{"label": "book", "box": [0, 0, 256, 224]}])
    camera = CameraMotionEstimator()
    camera.update(prev)
    state = json.loads(json.dumps(camera.state()))
    motion = _camera_motion(camera, current, world.tracks, 1, "objects")
    assert motion["valid"] and motion["dx"] == pytest.approx(6, abs=0.8)
    comparison = motion["evidence"]["comparison"]
    assert comparison["track"] == "T00001"
    assert comparison["choice"] == "exterior"
    assert comparison["global_inliers"] > comparison["exterior_inliers"]
    assert comparison["exterior_error_small_px"] < comparison["global_error_small_px"] / 2
    # The same detected "book" can also be part of the static scene.
    static = _camera_motion(CameraMotionEstimator(state), np.roll(prev, 6, axis=1), world.tracks, 1, "objects")
    assert static["valid"] and static["evidence"]["comparison"]["choice"] == "global"
    # A latent box is not a current detection and cannot trigger a comparison.
    world.step(1, 1 / 30, [])
    stale = _camera_motion(CameraMotionEstimator(state), current, world.tracks, 2, "objects")
    assert "comparison" not in stale["evidence"]


def test_dominant_foreground_needs_exterior_evidence_and_explicit_masks_are_hard():
    from lingshu.world_video.session import _camera_motion

    prev = _texture(12)
    current = np.roll(prev, 4, axis=1)
    camera = CameraMotionEstimator()
    camera.update(prev)
    state = camera.state()
    unknown = camera.update(current, foreground_box=(0, 0, 320, 224))
    assert not unknown["valid"] and unknown["evidence"]["comparison"]["choice"] == "abstain"
    assert unknown["evidence"]["reason"] == "no_background"
    # A single-use iterable must apply to both fits.
    explicit = iter([(256, 0, 64, 224)])
    motion = CameraMotionEstimator(state).update(current, exclude_boxes=explicit, foreground_box=[0, 0, 256, 224])
    assert not motion["valid"] and motion["evidence"]["reason"] == "no_background"
    tracks = {
        "A": {"box": [0, 0, 160, 224], "path": [[0, 80, 112]]},
        "B": {"box": [160, 0, 160, 224], "path": [[0, 240, 112]]},
    }
    for mode in ("target", "shapes"):
        motion = _camera_motion(CameraMotionEstimator(state), current, tracks, 1, mode)
        assert not motion["valid"] and motion["evidence"]["reason"] == "no_background"
    auto = _camera_motion(CameraMotionEstimator(state), current, tracks, 1, "objects")
    assert auto["valid"] and auto["dx"] == pytest.approx(4, abs=0.4)


def test_retry_preserves_the_exclusion_mask(monkeypatch):
    masks = []
    detect = cv2.goodFeaturesToTrack

    def observe(*args, **kwargs):
        masks.append(kwargs["mask"].copy())
        return None if len(masks) == 1 else detect(*args, **kwargs)

    monkeypatch.setattr(cv2, "goodFeaturesToTrack", observe)
    camera = CameraMotionEstimator()
    image = _texture(1)
    camera.update(image)
    motion = camera.update(np.roll(image, 4, axis=1), exclude_boxes=[[0, 0, 112, 224]])
    assert motion["valid"] and motion["evidence"]["retried"]
    assert len(masks) == 2 and np.array_equal(*masks)
    assert np.count_nonzero(masks[1][:, :56]) == 0
    assert camera.update(image[:180])["evidence"]["reason"] == "first_or_resized"


def test_rgbd_scorer_moves_static_pixels_opposite_to_camera_and_counts_abstentions():
    import runpy
    from pathlib import Path

    scorer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bench" / "bench_video_rgbd.py"))
    pixels, projections = scorer["PIXELS"], scorer["_projections"]

    k = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=float)
    poses = [(np.eye(3), np.zeros(3)), (np.eye(3), np.array([0.02, 0, 0]))]
    times = np.array([0.0, 0.033])
    depths = np.full(len(pixels), 2.0)
    depths[:3] = [0, 9, np.nan]
    pairs = list(projections((times, k, times, poses, times[:1], [depths])))
    assert len(pairs) == 1
    i, visible, uv = pairs[0]
    assert i == 1 and not visible[:3].any()
    assert uv == pytest.approx(pixels[visible] - [5, 0])
    assert not list(projections((times, k, times + 0.2, poses, times[:1], [depths])))
    assert not list(projections((times, k, times, poses, times[:1] + 0.1, [depths])))
    stats = scorer["summary"]([(1, 0, 5, 5), (2, 1, 0, 5)])
    assert stats["pairs"] == 2 and stats["valid"] == 1
    assert stats["mean_px"] == 2.5 and stats["over_3px"] == 1
