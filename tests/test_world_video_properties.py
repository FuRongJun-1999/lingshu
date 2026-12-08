"""Property-based regression and invariant tests for lingshu.world_video (v1..v11 + v12 HexTrackV2)."""
import json
import math

import pytest

np = pytest.importorskip("numpy")
from lingshu.world.time_core import cred_blend, cred_factor, cred_step
from lingshu.world_video import session
from lingshu.world_video.engine import VideoWorld, _error_radius
from lingshu.world_video.geometry import MIN_TARGET_SIDE, MIN_VERIFIED_TARGET_SIDE, center, clip_box, iou
from lingshu.world_video.identity import AppearanceMemory, _histogram, color_bins


@pytest.fixture
def video_backend():
    pytest.importorskip("cv2")


# ---------------------------------------------------------------------------
# 1. Geometry properties (clip_box, center, iou)
# ---------------------------------------------------------------------------

def test_property_clip_box_types_bounds_and_idempotence():
    rng = np.random.default_rng(1001)
    for _ in range(1000):
        w = int(rng.integers(1, 2048))
        h = int(rng.integers(1, 2048))
        dtype = np.float32 if rng.integers(0, 2) else np.float64
        box = rng.uniform(-500.0, 2500.0, size=4).astype(dtype)
        clipped = clip_box(box, w, h)
        assert len(clipped) == 4
        assert all(type(v) is int for v in clipped)
        left, top, bw, bh = clipped
        assert left >= 0 and top >= 0 and bw >= 0 and bh >= 0
        if bw > 0:
            assert left + bw <= w
        if bh > 0:
            assert top + bh <= h
        assert clip_box(clipped, w, h) == clipped


def test_property_iou_metric_axioms():
    rng = np.random.default_rng(1002)
    for _ in range(1000):
        a = [float(rng.uniform(-100, 300)), float(rng.uniform(-100, 300)),
             float(rng.uniform(0, 120)), float(rng.uniform(0, 120))]
        b = [float(rng.uniform(-100, 300)), float(rng.uniform(-100, 300)),
             float(rng.uniform(0, 120)), float(rng.uniform(0, 120))]
        ab, ba = iou(a, b), iou(b, a)
        assert 0.0 <= ab <= 1.0
        assert math.isclose(ab, ba, rel_tol=1e-12, abs_tol=1e-12)
        dx, dy = float(rng.uniform(-500, 500)), float(rng.uniform(-500, 500))
        a_s = [a[0] + dx, a[1] + dy, a[2], a[3]]
        b_s = [b[0] + dx, b[1] + dy, b[2], b[3]]
        assert math.isclose(ab, iou(a_s, b_s), rel_tol=1e-9, abs_tol=1e-9)
        if a[2] * a[3] >= 1.0:
            assert math.isclose(iou(a, a), 1.0, rel_tol=1e-12)
        if a[2] == 0 or a[3] == 0:
            assert ab == 0.0
        disjoint = [a[0] + a[2] + 5.0, a[1], max(1.0, b[2]), max(1.0, b[3])]
        assert iou(a, disjoint) == 0.0


def test_property_center_reflection_symmetry():
    rng = np.random.default_rng(1003)
    for _ in range(500):
        w, h = float(rng.uniform(20, 1000)), float(rng.uniform(20, 1000))
        x, y = float(rng.uniform(0, w - 5)), float(rng.uniform(0, h - 5))
        bw, bh = float(rng.uniform(1, w - x)), float(rng.uniform(1, h - y))
        cx, cy = center([x, y, bw, bh])
        rx, ry = center([w - (x + bw), h - (y + bh), bw, bh])
        assert math.isclose(cx + rx, w, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(cy + ry, h, rel_tol=1e-12, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. Time-core & security properties
# ---------------------------------------------------------------------------

def test_property_time_core_velocity_contraction_and_fail_closed():
    rng = np.random.default_rng(1004)
    for _ in range(500):
        v = float(rng.uniform(-1e4, 1e4))
        decay = float(rng.uniform(0.0, 1.0))
        assert abs(cred_step(v, decay)) <= abs(v) + 1e-12
        a, b = float(rng.uniform(-1e3, 1e3)), float(rng.uniform(-1e3, 1e3))
        retain = float(rng.uniform(0.0, 1.0))
        blended = cred_blend(a, (1.0 - retain) * b, retain=retain)
        assert min(a, b) - 1e-9 <= blended <= max(a, b) + 1e-9
        gamma, dt = float(rng.uniform(0.0, 5.0)), float(rng.uniform(0.0, 5.0))
        assert 0.0 <= cred_factor(gamma, dt) <= 1.0
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert cred_step(42.0, bad) == 0.0
        assert cred_step(bad, 0.45) == 0.0
        assert cred_blend(42.0, 1.0, bad) == 0.0
        assert cred_factor(bad, 1.0) == 0.0


def test_property_csv_cell_neutralizes_all_spreadsheet_formulas():
    formula_triggers = ("=", "+", "-", "@", "＝", "＋", "－", "＠")
    leading_controls = ("\t", "\r", "\n")
    rng = np.random.default_rng(1005)
    for prefix in formula_triggers:
        for pad in ("", " ", "  ", "\t"):
            payload = pad + prefix + f"CMD({int(rng.integers(0, 999))})"
            assert session._csv_cell(payload) == "'" + payload
    for ctrl in leading_controls:
        payload = ctrl + f"cell_{int(rng.integers(0, 999))}"
        assert session._csv_cell(payload) == "'" + payload
    for safe in (0, -1, 3.14, "T00001", "person", "0.55", "target_1"):
        assert session._csv_cell(safe) == safe


# ---------------------------------------------------------------------------
# 3. Identity & AppearanceMemory properties
# ---------------------------------------------------------------------------

def test_property_color_bins_and_hellinger_histogram_norm():
    rng = np.random.default_rng(1006)
    for _ in range(250):
        h_sz, w_sz = int(rng.integers(2, 40)), int(rng.integers(2, 40))
        patch = rng.integers(0, 256, (h_sz, w_sz, 3), dtype=np.uint8)
        bins = color_bins(patch)
        assert bins.dtype == np.int32 and bins.shape == (h_sz, w_sz)
        assert int(bins.min()) >= 0 and int(bins.max()) <= 511
        hist = _histogram(bins)
        assert hist.shape == (512,) and np.all(hist >= 0)
        assert math.isclose(float(hist @ hist), 1.0, rel_tol=1e-5, abs_tol=1e-5)


def test_property_appearance_memory_bounded_monotonic_and_anchor_immutable():
    rng = np.random.default_rng(1007)
    for use_margin in (False, True):
        anchor = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
        mem = AppearanceMemory(anchor, use_foreground_margin=use_margin)
        anchor_tile = mem.anchor.tile.copy()
        for frame in range(2, 160):
            grid = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
            mem.accepts(grid, color_bins(grid), frame, bool(rng.integers(0, 2)))
            assert 1 <= len(mem.samples) <= AppearanceMemory.MAX_SAMPLES
            frames = [s.frame for s in mem.samples]
            assert all(b - a >= AppearanceMemory.SAMPLE_INTERVAL for a, b in zip(frames, frames[1:]))
            assert np.array_equal(mem.anchor.tile, anchor_tile)


# ---------------------------------------------------------------------------
# 4. Native tracker v1..v11 & v12 HexTrackV2 invariants
# ---------------------------------------------------------------------------

def test_property_v2_norm_lut_bit_exact_with_blob_from_image(video_backend):
    import cv2
    from lingshu.world_video.native_tracker import _v2_blob

    rng = np.random.default_rng(1020)
    for side in (128, 256):
        img = rng.integers(0, 256, (side, side, 3), dtype=np.uint8)
        ref = cv2.dnn.blobFromImage(img, 1 / 127.5, mean=(127.5,) * 3)
        got = _v2_blob(img)
        assert got.dtype == np.float32 and got.shape == ref.shape
        np.testing.assert_array_equal(got, ref)


def test_property_scene_features_fast_shapes_types_and_normalization(video_backend):
    from lingshu.world_video.native_tracker import scene_features_fast

    rng = np.random.default_rng(1021)
    for _ in range(40):
        h, w = int(rng.integers(24, 360)), int(rng.integers(32, 480))
        frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        scene, bg = scene_features_fast(frame)
        assert scene.shape == (512,) and scene.dtype == np.float32
        assert math.isclose(float(scene @ scene), 1.0, rel_tol=1e-5, abs_tol=1e-5)
        assert bg.shape == (24, 32) and bg.dtype == np.uint8


def test_property_v2_blend_keys_unit_norm_and_finite(video_backend):
    from lingshu.world_video.native_tracker import _V2_KEYS_SHAPE, _v2_blend_keys

    rng = np.random.default_rng(1025)
    for _ in range(30):
        a = rng.standard_normal(_V2_KEYS_SHAPE).astype(np.float32)
        b = rng.standard_normal(_V2_KEYS_SHAPE).astype(np.float32)
        a /= np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-5)
        b /= np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-5)
        out = _v2_blend_keys(a, b)
        assert out.shape == _V2_KEYS_SHAPE and out.dtype == np.float32
        assert np.isfinite(out).all()
        norms = np.linalg.norm(out, axis=-1)
        np.testing.assert_allclose(norms, 1.0, rtol=1e-4, atol=1e-4)


def test_property_encode_restore_bit_exact_and_rejects_corruption(video_backend):
    from lingshu.world_video.native_tracker import _V2_KEYS_SHAPE, _encode, _restore

    rng = np.random.default_rng(1011)
    for dtype, shape in (("<f4", _V2_KEYS_SHAPE), ("u1", (24, 32)), ("<c8", (12, 32, 17))):
        if dtype == "u1":
            arr = rng.integers(0, 256, shape, dtype=np.uint8)
        elif dtype == "<c8":
            arr = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
        else:
            arr = rng.standard_normal(shape).astype(np.float32)
        token = _encode(arr, dtype)
        np.testing.assert_array_equal(_restore(token, dtype, shape), arr)
        with pytest.raises(ValueError, match="尺寸"):
            _restore(token[:-4], dtype, shape)
        with pytest.raises(ValueError, match="尺寸"):
            _restore(12345, dtype, shape)
        if dtype != "u1":
            bad = arr.copy()
            bad.ravel()[0] = np.nan
            with pytest.raises(ValueError, match="非有限"):
                _restore(_encode(bad, dtype), dtype, shape)


def test_property_small_target_minimum_side_thresholds(video_backend):
    from lingshu.world_video.native_tracker import NativeTracker

    pytest.importorskip("onnxruntime")
    rng = np.random.default_rng(1014)
    frame = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    for side in range(1, 10):
        roi = [20, 20, side, 12]
        if side < MIN_VERIFIED_TARGET_SIDE:
            with pytest.raises(ValueError, match=f"至少 {MIN_VERIFIED_TARGET_SIDE} 像素"):
                NativeTracker(roi, verify_identity=True).observe(frame)
        else:
            obs = NativeTracker(roi, verify_identity=True).observe(frame)
            assert obs and obs[0]["box"] == roi
        if side < MIN_TARGET_SIDE:
            with pytest.raises(ValueError, match=f"至少 {MIN_TARGET_SIDE} 像素"):
                NativeTracker(roi, longterm=True).observe(frame)
        else:
            obs = NativeTracker(roi, longterm=True).observe(frame)
            assert obs and obs[0]["box"] == roi


def test_property_v11_and_v12_pause_resume_exact_on_moving_target(video_backend):
    import cv2
    from lingshu.world_video.native_tracker import NativeTracker, V11_MODEL_VERSION, VERIFIED_MODEL_VERSION

    pytest.importorskip("onnxruntime")
    rng = np.random.default_rng(1023)
    bg = rng.integers(35, 70, (128, 160, 3), dtype=np.uint8)
    patch = cv2.resize(rng.integers(20, 255, (6, 6, 3), dtype=np.uint8), (24, 24), interpolation=cv2.INTER_NEAREST)
    frames = []
    for k in range(14):
        f = bg.copy()
        if k not in (6, 7):
            x = 24 + 4 * k
            y = 48 + (k % 3)
            f[y : y + 24, x : x + 24] = patch
        frames.append(f)
    roi = [24, 48, 24, 24]
    for model_ver in (VERIFIED_MODEL_VERSION, V11_MODEL_VERSION):
        live = NativeTracker(roi, model=model_ver)
        assert live.observe(frames[0])[0]["box"] == roi
        outputs = []
        checkpoints = {}
        for idx in range(1, len(frames)):
            outputs.append(live.observe(frames[idx]))
            if idx in (3, 7, 10):
                checkpoints[idx] = json.loads(json.dumps(live.state()))
        for split, cp in checkpoints.items():
            resumed = NativeTracker(roi, cp)
            tail = [resumed.observe(frames[j]) for j in range(split + 1, len(frames))]
            assert tail == outputs[split:]
            assert resumed.state() == live.state()


# ---------------------------------------------------------------------------
# 5. VideoWorld & session guards
# ---------------------------------------------------------------------------

def test_property_videoworld_explicit_template_id_never_stolen():
    rng = np.random.default_rng(1019)
    world = VideoWorld(200, 150)
    for n in range(30):
        tx, ty = int(rng.integers(20, 140)), int(rng.integers(20, 100))
        reserved = {"label": "person", "box": [tx, ty, 16, 16], "score": 0.9, "template_id": "T00001"}
        anon_same = {"label": "person", "box": [tx, ty, 16, 16], "score": 0.95}
        row = world.step(n, n / 10.0, [anon_same, reserved])
        ids = [o["id"] for o in row["objects"]]
        assert ids[1] == "T00001" and ids[0] != "T00001"


def test_property_videoworld_gap_isolation_and_bounded_state():
    rng = np.random.default_rng(1015)
    world = VideoWorld(320, 240)
    present_prev = False
    gap_len = 0
    for n in range(120):
        visible = bool(rng.random() > 0.25)
        if visible:
            box = [int(rng.integers(10, 260)), int(rng.integers(10, 180)), 20, 20]
            row = world.step(n, n / 30.0, [{"label": "target", "box": box, "score": 0.9, "template_id": "T00001"}])
            assert len(row["objects"]) == 1
            obj = row["objects"][0]
            assert (obj["verified"] is not None) == present_prev
            t = world.tracks["T00001"]
            assert len(t["path"]) <= 8 and len(t["residuals"]) <= 32
            assert 0 <= obj["next_xy"][0] <= 319 and 0 <= obj["next_xy"][1] <= 239
            gap_len = 0
            present_prev = True
        else:
            row = world.step(n, n / 30.0, [])
            assert row["objects"] == []
            gap_len += 1
            if gap_len > VideoWorld.MAX_GAP:
                assert "T00001" not in world.tracks and "T00001" not in row["unseen"]
            present_prev = False


def test_property_error_radius_monotonic_and_lower_bounded():
    rng = np.random.default_rng(1016)
    for _ in range(300):
        n = int(rng.integers(0, 33))
        residuals = rng.uniform(0.0, 80.0, size=n).tolist()
        box = [0, 0, int(rng.integers(5, 80)), int(rng.integers(5, 80))]
        r1 = _error_radius(residuals, box)
        assert r1 >= 2.0
        if n > 0:
            assert _error_radius([2.0 * v for v in residuals], box) >= r1 - 1e-12


def test_property_session_guards_reject_self_overwrite_and_bad_modes(tmp_path, video_backend):
    from lingshu.world_video.demo import make_demo

    video = make_demo(tmp_path / "prop.avi", 6, 8, True)
    with pytest.raises(ValueError):
        session.analyze(video, video, "shapes")
    with pytest.raises(ValueError):
        session.analyze(video, tmp_path / "badmode.sqlite", "invalid-mode")
    for bad_roi in (None, [1, 2, 3], [0, 0, float("nan"), 10], [0, 0, float("inf"), 10]):
        with pytest.raises(ValueError):
            session.analyze(video, tmp_path / "badroi.sqlite", "native-verified", bad_roi)
    db = tmp_path / "ok.sqlite"
    assert session.analyze(video, db, "shapes")["complete"]
    with pytest.raises(ValueError):
        session.export(db, db)
    with pytest.raises(ValueError):
        session.export(db, video)
    with pytest.raises(ValueError):
        session.export(db, tmp_path / "out.txt")
