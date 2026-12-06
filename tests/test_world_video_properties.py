"""Property-based regression and invariant tests for lingshu.world_video.

Every historical bug fix in lingshu/world_video (commits 4845c23..e323a94 + v13-v15)
and every formal mathematical invariant is verified over seeded randomized inputs
and adversarial boundary cases.
"""
import json
import math

import pytest

np = pytest.importorskip("numpy")
from lingshu.world.time_core import cred_blend, cred_factor, cred_step
from lingshu.world_video import session
from lingshu.world_video.engine import VideoWorld, _error_radius
from lingshu.world_video.geometry import center, clip_box, iou
from lingshu.world_video.identity import AppearanceMemory, _histogram, color_bins


@pytest.fixture
def video_backend():
    pytest.importorskip("cv2")


# ---------------------------------------------------------------------------
# 1. Geometry properties (clip_box, center, iou)
# ---------------------------------------------------------------------------

def test_property_clip_box_types_bounds_and_idempotence():
    """clip_box always returns non-negative Python ints, stays in-frame when non-empty, and is idempotent."""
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
    """iou satisfies [0, 1] range, symmetry, translation invariance, disjoint=0, and self=1 for area >= 1."""
    rng = np.random.default_rng(1002)
    for _ in range(1000):
        a = [float(rng.uniform(-100, 300)), float(rng.uniform(-100, 300)),
             float(rng.uniform(0, 120)), float(rng.uniform(0, 120))]
        b = [float(rng.uniform(-100, 300)), float(rng.uniform(-100, 300)),
             float(rng.uniform(0, 120)), float(rng.uniform(0, 120))]
        ab = iou(a, b)
        ba = iou(b, a)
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
    """Half-open box center commutes with horizontal and vertical frame reflections."""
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
# 2. Time-core & security properties (commits 7dbef5f, 2cff942)
# ---------------------------------------------------------------------------

def test_property_time_core_velocity_contraction_and_fail_closed():
    """Regression property (7dbef5f): cred_step contracts velocity and non-finite inputs fail closed."""
    rng = np.random.default_rng(1004)
    for _ in range(500):
        v = float(rng.uniform(-1e4, 1e4))
        decay = float(rng.uniform(0.0, 1.0))
        stepped = cred_step(v, decay)
        assert abs(stepped) <= abs(v) + 1e-12
        a, b = float(rng.uniform(-1e3, 1e3)), float(rng.uniform(-1e3, 1e3))
        retain = float(rng.uniform(0.0, 1.0))
        blended = cred_blend(a, (1.0 - retain) * b, retain=retain)
        assert min(a, b) - 1e-9 <= blended <= max(a, b) + 1e-9
        gamma, dt = float(rng.uniform(0.0, 5.0)), float(rng.uniform(0.0, 5.0))
        f = cred_factor(gamma, dt)
        assert 0.0 <= f <= 1.0
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert cred_step(42.0, bad) == 0.0
        assert cred_step(bad, 0.45) == 0.0
        assert cred_blend(42.0, 1.0, bad) == 0.0
        assert cred_factor(bad, 1.0) == 0.0


def test_property_csv_cell_neutralizes_all_spreadsheet_formulas():
    """Regression property (2cff942): formula prefixes (even after whitespace) and leading control chars are quoted."""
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
# 3. Identity & AppearanceMemory properties (commits f438711, 0c73874, b7999a6)
# ---------------------------------------------------------------------------

def test_property_color_bins_and_hellinger_histogram_norm():
    """color_bins stays strictly in [0, 511] and _histogram returns exact unit L2 norm."""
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
    """Regression property (f438711/0c73874): AppearanceMemory stays bounded, spaced >=4, and never mutates anchor."""
    rng = np.random.default_rng(1007)
    for use_margin in (False, True):
        anchor = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
        mem = AppearanceMemory(anchor, use_foreground_margin=use_margin)
        anchor_tile = mem.anchor.tile.copy()
        for frame in range(2, 160):
            grid = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
            verified = bool(rng.integers(0, 2))
            mem.accepts(grid, color_bins(grid), frame, verified)
            assert 1 <= len(mem.samples) <= AppearanceMemory.MAX_SAMPLES
            frames = [s.frame for s in mem.samples]
            assert all(b - a >= AppearanceMemory.SAMPLE_INTERVAL for a, b in zip(frames, frames[1:]))
            assert np.array_equal(mem.anchor.tile, anchor_tile)


# ---------------------------------------------------------------------------
# 4. Native tracker mathematical, performance & checkpoint invariants (v1..v15)
# ---------------------------------------------------------------------------

def test_property_observer_units_preserves_area_and_damps_aspect(video_backend):
    """_Observer._units strictly preserves bounding-box area and contracts extreme aspect ratios toward 1."""
    from lingshu.world_video.native_tracker import _Observer

    obs = object.__new__(_Observer)
    obs.name = "native-shape"
    rng = np.random.default_rng(1017)
    for _ in range(500):
        sz = np.exp(rng.uniform(math.log(5.0), math.log(1000.0), size=2))
        u = obs._units(sz)
        assert math.isclose(float(u[0] * u[1]), float(sz[0] * sz[1]), rel_tol=1e-9)
        orig_ar = sz[0] / sz[1]
        new_ar = u[0] / u[1]
        if orig_ar >= 1.0:
            assert 1.0 - 1e-9 <= new_ar <= orig_ar + 1e-9
        else:
            assert orig_ar - 1e-9 <= new_ar <= 1.0 + 1e-9


def test_property_region_vote_scale_invariant_and_convex_hull(video_backend):
    """_region_vote is invariant under positive rank scaling and stays within the 3x3 neighborhood convex hull."""
    from lingshu.world_video.native_tracker import _region_vote

    rng = np.random.default_rng(1018)
    for _ in range(100):
        rank = rng.uniform(0.01, 1.0, (32, 32)).astype(np.float32)
        gx = rng.uniform(-64.0, 64.0, (32, 32)).astype(np.float32)
        gy = rng.uniform(-64.0, 64.0, (32, 32)).astype(np.float32)
        log_size = rng.uniform(-1.5, 1.5, (2, 32, 32)).astype(np.float32)
        scale = float(rng.uniform(0.1, 50.0))
        r1, c1, p1, m1 = _region_vote(rank, gx, gy, log_size, True)
        r2, c2, p2, m2 = _region_vote(rank * scale, gx, gy, log_size, True)
        assert (r1, c1) == (r2, c2)
        np.testing.assert_allclose(p1, p2, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(m1, m2, rtol=1e-5, atol=1e-5)
        rows = slice(max(0, r1 - 1), r1 + 2)
        cols = slice(max(0, c1 - 1), c1 + 2)
        assert gx[rows, cols].min() - 1e-5 <= p1[0] <= gx[rows, cols].max() + 1e-5
        assert gy[rows, cols].min() - 1e-5 <= p1[1] <= gy[rows, cols].max() + 1e-5
        for ax in (0, 1):
            assert log_size[ax, rows, cols].min() - 1e-5 <= m1[ax] <= log_size[ax, rows, cols].max() + 1e-5


def test_property_norm_color_lut_bit_exact_with_blob_from_image(video_backend):
    """v15 precomputed NORM_COLOR lookup table is bit-exact with cv2.dnn.blobFromImage."""
    import cv2
    from lingshu.world_video.native_tracker import NORM_COLOR

    rng = np.random.default_rng(1020)
    for side in (64, 128):
        img = rng.integers(0, 256, (side, side, 3), dtype=np.uint8)
        ref = cv2.dnn.blobFromImage(img, 1 / 127.5, mean=(127.5,) * 3)
        got = np.ascontiguousarray(cv2.LUT(img, NORM_COLOR).transpose(2, 0, 1))[None]
        assert got.dtype == np.float32 and got.shape == ref.shape
        np.testing.assert_array_equal(got, ref)


def test_property_scene_features_fast_shapes_types_and_normalization(video_backend):
    """scene_features_fast always returns a normalized 512-d float32 scene vector and (24, 32) uint8 gray thumbnail."""
    from lingshu.world_video.native_tracker import scene_features_fast

    rng = np.random.default_rng(1021)
    for _ in range(40):
        h, w = int(rng.integers(24, 360)), int(rng.integers(32, 480))
        frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        scene, bg = scene_features_fast(frame)
        assert scene.shape == (512,) and scene.dtype == np.float32
        assert math.isclose(float(scene @ scene), 1.0, rel_tol=1e-5, abs_tol=1e-5)
        assert bg.shape == (24, 32) and bg.dtype == np.uint8


def test_property_minimum_extent_never_enlarges_and_preserves_floor(video_backend):
    """Regression property (e323a94): _minimum_extent never exceeds initial_size and stays >= 5 for init >= 5."""
    from lingshu.world_video.native_tracker import _minimum_extent

    rng = np.random.default_rng(1008)
    for _ in range(500):
        sz = np.exp(rng.uniform(math.log(0.5), math.log(4000.0), size=2))
        floor = _minimum_extent(sz)
        assert np.all(floor > 0)
        assert np.all(floor <= sz + 1e-12)
        if np.all(sz >= 5.0):
            assert np.all(floor >= 5.0 - 1e-12)


def test_property_crop_center_alignment_within_opencv_fixed_point_bound(video_backend):
    """_crop maps (cx, cy) to crop center within OpenCV warpAffine INTER_BITS=5 bound (1/64 px)."""
    from lingshu.world_video.native_tracker import _crop

    h, w = 128, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = np.stack([xx, yy, np.zeros_like(xx)], axis=-1)
    rng = np.random.default_rng(1009)
    for _ in range(150):
        cx, cy = float(rng.uniform(44, w - 44)), float(rng.uniform(44, h - 44))
        sx, sy = float(rng.uniform(0.25, 0.6)), float(rng.uniform(0.25, 0.6))
        side = int(rng.choice([32, 64, 128]))
        crop = _crop(ramp, (cx, cy), (sx, sy), side)
        mid = side // 2
        center_val = crop[mid - 1 : mid + 1, mid - 1 : mid + 1, :2].mean(axis=(0, 1))
        assert float(np.abs(center_val - np.array([cx - 0.5, cy - 0.5])).max()) <= 1.0 / 64.0 + 1e-4


def test_property_filter_support_reversal_exact_index_identity(video_backend):
    """Spatial support reversal maps index (i, j) exactly to ((-i) % 32, (-j) % 32)."""
    from lingshu.world_video.native_tracker import GRID

    rng = np.random.default_rng(1010)
    support = rng.uniform(0.0, 1.0, (GRID, GRID)).astype(np.float32)
    reversed_s = np.roll(support[::-1, ::-1], (1, 1), axis=(0, 1))
    idx = (-np.arange(GRID)) % GRID
    np.testing.assert_array_equal(reversed_s, support[np.ix_(idx, idx)])


def test_property_encode_restore_bit_exact_and_rejects_corruption(video_backend):
    """_encode/_restore roundtrips bit-identically and rejects NaN, Inf, wrong size, and wrong types."""
    from lingshu.world_video.native_tracker import _encode, _restore

    rng = np.random.default_rng(1011)
    for dtype, shape in (("<f4", (1, 16, 32)), ("u1", (32, 32, 3)), ("<c8", (12, 32, 17))):
        if dtype == "u1":
            arr = rng.integers(0, 256, shape, dtype=np.uint8)
        elif dtype == "<c8":
            arr = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
        else:
            arr = rng.standard_normal(shape).astype(np.float32)
        token = _encode(arr, dtype)
        restored = _restore(token, dtype, shape)
        np.testing.assert_array_equal(restored, arr)
        with pytest.raises(ValueError, match="尺寸"):
            _restore(token[:-4], dtype, shape)
        with pytest.raises(ValueError, match="尺寸"):
            _restore(12345, dtype, shape)
        if dtype != "u1":
            bad = arr.copy()
            bad.ravel()[0] = np.nan
            with pytest.raises(ValueError, match="非有限"):
                _restore(_encode(bad, dtype), dtype, shape)


def test_property_secondary_peaks_immutability_cardinality_threshold_and_nms(video_backend):
    """Regression property (v14): _secondary_peaks never mutates input, returns <=2 separated peaks >= 0.45."""
    from lingshu.world_video.native_tracker import _secondary_peaks

    rng = np.random.default_rng(1012)
    for _ in range(250):
        h, w = int(rng.integers(8, 45)), int(rng.integers(8, 45))
        sim = rng.uniform(-1.0, 1.0, (h, w)).astype(np.float32)
        original = sim.copy()
        pixels = rng.integers(2, 14, size=2)
        dx, dy = np.maximum(1, pixels // 2)
        pr, pc = np.unravel_index(sim.argmax(), sim.shape)
        peaks = list(_secondary_peaks(sim, pixels))
        np.testing.assert_array_equal(sim, original)
        assert len(peaks) <= 2
        seen = [(pc, pr)]
        for (x, y), score in peaks:
            assert score >= 0.45
            for sx, sy in seen:
                assert abs(x - sx) > dx or abs(y - sy) > dy
            seen.append((x, y))


def test_property_v15_decode_anchor_scale_finite_positive_and_bounded(video_backend):
    """v15 _decode_anchor_scale always produces finite [0, 1] score, finite position, and positive bounded size."""
    from lingshu.world_video.native_tracker import _Observer

    obs = object.__new__(_Observer)
    obs.name = "native-shape"
    obs.size_bias = np.array([1.0, 1.0], dtype=np.float32)
    obs.center_bias = np.array([0.0, 0.0], dtype=np.float32)
    obs.pool_votes = True
    rng = np.random.default_rng(1022)
    for _ in range(80):
        raw = rng.normal(0.0, 5.0, (6, 32, 32)).astype(np.float32)
        origin = rng.uniform(0.0, 640.0, size=2)
        extent = np.exp(rng.uniform(math.log(5.0), math.log(300.0), size=2))
        sc, pos, measured = obs._decode_anchor_scale(raw, origin, extent)
        assert 0.0 <= sc <= 1.0 and math.isfinite(sc)
        assert np.isfinite(pos).all()
        assert np.isfinite(measured).all() and (measured > 0).all()
        units = obs._units(extent)
        assert np.all(measured >= units * math.exp(-1.8) - 1e-6)
        assert np.all(measured <= units * math.exp(1.8) + 1e-6)


def test_property_checkpoint_rejects_booleans_negatives_and_nonfinite_fields(video_backend):
    """Regression property (56bdd6d/23203e5/604ba1e/v15): malformed checkpoints always fail closed with ValueError."""
    from lingshu.world_video.native_tracker import NativeTracker

    rng = np.random.default_rng(1013)
    roi = [20, 16, 24, 22]
    frame = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)
    tracker = NativeTracker(roi, verify_identity=True)
    for _ in range(4):
        assert tracker.observe(frame)
    valid = json.loads(json.dumps(tracker.state()))

    bad_states = [
        dict(valid, model="hex-region-999-invalid"),
        dict(valid, backend="gpu-fake"),
        dict(valid, frames=0),
        dict(valid, frames=True),
        dict(valid, misses=-1),
        dict(valid, misses=False),
        dict(valid, divergence=[0, 0]),
        dict(valid, divergence=[0, -1, 0]),
        dict(valid, divergence=[0, True, 0]),
        dict(valid, unobserved=True),
        dict(valid, unobserved=valid["frames"]),
        dict(valid, unobserved=0, contrast_box=[1, 1, 5, 5]),
        dict(valid, edge_search=[1, 2, 0, 10]),
        dict(valid, edge_search=[1, 2, -3, 10]),
        dict(valid, identity_samples=[]),
        dict(valid, output_size=[0, 10]),
        dict(valid, output_size=[float("nan"), 10]),
        dict(valid, output_size=[float("inf"), 10]),
        dict(valid, output_size=[True, 10]),
        dict(valid, output_trust=-0.1),
        dict(valid, output_trust=1.1),
        dict(valid, output_trust=float("nan")),
        dict(valid, output_trust=False),
    ]
    for mutated in bad_states:
        with pytest.raises(ValueError):
            NativeTracker(roi, mutated)

    for field in ("xy", "size", "velocity", "size_bias", "center_bias"):
        corrupt = json.loads(json.dumps(valid))
        corrupt["observers"]["native"][field] = [float("nan"), 1.0]
        with pytest.raises(ValueError):
            NativeTracker(roi, corrupt)
    for bad_size in ([0.0, 10.0], [-5.0, 10.0]):
        corrupt = json.loads(json.dumps(valid))
        corrupt["observers"]["native"]["size"] = bad_size
        with pytest.raises(ValueError):
            NativeTracker(roi, corrupt)


def test_property_small_target_minimum_side_thresholds(video_backend):
    """Regression property (e323a94): 5..7px accepted ONLY by verified/small-target models, <=4px always rejected."""
    from lingshu.world_video.native_tracker import NativeTracker

    rng = np.random.default_rng(1014)
    frame = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    for side in range(1, 10):
        roi = [20, 20, side, 12]
        if side < 5:
            with pytest.raises(ValueError, match="至少 5 像素"):
                NativeTracker(roi, verify_identity=True).observe(frame)
        else:
            obs = NativeTracker(roi, verify_identity=True).observe(frame)
            assert obs and obs[0]["box"] == roi
        if side < 8:
            with pytest.raises(ValueError, match="至少 8 像素"):
                NativeTracker(roi, longterm=True).observe(frame)
        else:
            obs = NativeTracker(roi, longterm=True).observe(frame)
            assert obs and obs[0]["box"] == roi


def test_property_v14_and_v15_pause_resume_exact_on_moving_target(video_backend):
    """Resuming at arbitrary frame boundaries is bit-exact for both historical v14 and production v15."""
    import cv2
    from lingshu.world_video.native_tracker import NativeTracker, V14_MODEL_VERSION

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
    for historical in (False, True):
        live = NativeTracker(roi, verify_identity=True)
        assert live.observe(frames[0])
        if historical:
            live = NativeTracker(roi, dict(live.state(), model=V14_MODEL_VERSION))
        outputs = []
        checkpoints = {}
        for idx in range(1, len(frames)):
            outputs.append(live.observe(frames[idx]))
            if idx in (3, 4, 8):
                checkpoints[idx] = json.loads(json.dumps(live.state()))
        for split, cp in checkpoints.items():
            resumed = NativeTracker(roi, cp)
            tail = [resumed.observe(frames[j]) for j in range(split + 1, len(frames))]
            assert tail == outputs[split:]
            assert resumed.state() == live.state()


# ---------------------------------------------------------------------------
# 5. VideoWorld & session properties (commits 371690f, 9416bb6, 374a406)
# ---------------------------------------------------------------------------

def test_property_videoworld_explicit_template_id_never_stolen():
    """Regression property (371690f): anonymous detections never steal a reserved template_id."""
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
    """Regression property (9416bb6/371690f): verified is None after any gap, buffers bounded, expired after MAX_GAP."""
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
            if present_prev:
                assert obj["verified"] is not None
            else:
                assert obj["verified"] is None
            t = world.tracks["T00001"]
            assert len(t["path"]) <= 8
            assert len(t["residuals"]) <= 32
            assert 0 <= obj["next_xy"][0] <= 319 and 0 <= obj["next_xy"][1] <= 239
            gap_len = 0
            present_prev = True
        else:
            row = world.step(n, n / 30.0, [])
            assert row["objects"] == []
            gap_len += 1
            if gap_len > VideoWorld.MAX_GAP:
                assert "T00001" not in world.tracks
                assert "T00001" not in row["unseen"]
            present_prev = False


def test_property_error_radius_monotonic_and_lower_bounded():
    """_error_radius is always >= 2.0 and scale-monotonic on non-empty residual lists."""
    rng = np.random.default_rng(1016)
    for _ in range(300):
        n = int(rng.integers(0, 33))
        residuals = rng.uniform(0.0, 80.0, size=n).tolist()
        box = [0, 0, int(rng.integers(5, 80)), int(rng.integers(5, 80))]
        r1 = _error_radius(residuals, box)
        assert r1 >= 2.0
        if n > 0:
            r2 = _error_radius([2.0 * v for v in residuals], box)
            assert r2 >= r1 - 1e-12


def test_property_session_guards_reject_self_overwrite_and_bad_modes(tmp_path, video_backend):
    """Regression property (2cff942/8343ad0): session.analyze and export reject unsafe paths and non-finite ROIs."""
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
