"""Regression checks for identity memory, ambiguous returns and search feedback."""

import base64
import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from lingshu.world_video.hextrack import LiteTracker, _recovery
from lingshu.world_video.hextrack._control import IdentityMemory
from lingshu.world_video.hextrack._visibility import Visibility

BOX = [24, 32, 40, 40]
MOVED = [132, 72, 40, 40]


def _scene(*boxes):
    rng = np.random.default_rng(149)
    frame = np.full((144, 240, 3), 40, np.uint8)
    patch = cv2.resize(rng.integers(0, 256, (10, 10, 3), dtype=np.uint8),
                       (40, 40), interpolation=cv2.INTER_NEAREST)
    for x, y, w, h in boxes:
        frame[y:y+h, x:x+w] = patch
    return frame


def _tracker():
    pytest.importorskip("onnxruntime")
    tracker = LiteTracker(BOX, "hex65-lite")
    tracker.observe(_scene(BOX))
    return tracker


def test_disjoint_twins_do_not_form_a_unique_hypothesis():
    template = _recovery._template(_scene(BOX), BOX)
    only = _recovery._gray(_scene(MOVED))
    box, ambiguous = _recovery._unique(only, template, (40, 40))
    assert not ambiguous and box.tolist() == MOVED
    twins = _recovery._gray(_scene(BOX, MOVED))
    assert _recovery._unique(twins, template, (40, 40))[1]
    assert _recovery._unique(_recovery._gray(_scene()), template, (40, 40)) == (None, False)


def test_isolated_contrast_requires_change():
    gray = _recovery._gray(_scene(MOVED))
    assert _recovery._motion(gray, gray.copy(), (40, 40)) is None
    assert _recovery._motion(gray, _recovery._gray(_scene()), (40, 40)) is not None


def test_memory_only_learns_the_corroborated_route():
    seed = np.eye(1, 160, dtype="f")[0]
    a, b = [SimpleNamespace(seed=np.float32(BOX), memory_net=IdentityMemory(seed))
            for _ in range(2)]
    memory = _recovery.Recovery(_scene(BOX), BOX, a)
    for arm in a, b:
        arm.memory_net.time = 8
    a.memory_net.v[4] = -seed
    b.memory_net.v[4, :2] = [.8, .6]
    ev = np.ones((1, 10), dtype="f")
    pair = SimpleNamespace(index=8, a=a, b=b, policy=SimpleNamespace(evidence=ev))
    frame = _scene(BOX)
    gate = Visibility(frame, BOX)
    memory.step(frame, pair, None, None, BOX, .95, None, gate)
    expected = b.memory_net.v[4].copy()
    b.memory_net.v[4] = -seed
    ev[0, 4] = 0
    memory.step(frame, pair, None, None, BOX, .95, None, gate)
    memory.step(frame, pair, None, None, BOX, .95, {"reason": "texture_change"}, gate)
    np.testing.assert_array_equal(memory.prototype, expected)
    np.testing.assert_array_equal(a.memory_net.v[0], seed)


def test_persistent_split_required_and_first_view_can_clear_it():
    tracker = _tracker()
    gate = tracker.visibility
    ev = np.ones((16, 10), dtype="f")
    pair = tracker.obj
    pair.policy.evidence = ev
    recovery = tracker.recovery
    recovery.gap = 20
    ev[-11:, 7] = .10

    def check():
        return recovery.step(_scene(), pair, tracker.e, None, BOX, .45, None, gate)

    assert check() == (None, False)
    ev[-12, 7] = .10
    assert check() == (None, True)
    ev[-1, 7] = .9
    assert check() == (None, False)
    assert recovery.gap == 0 and recovery.pending is None and recovery.previous is None


def test_pending_requires_two_measurements_and_resume_replays_both_arms():
    tracker = _tracker()
    # Exercise real descriptor matching and writeback. The original local
    # route was rejected for a substitution and cannot unblock this probe.
    for _ in range(15):
        tracker.observe(_scene())
    recovery = tracker.recovery
    assert recovery.gap >= 12
    recovery.substitution = True
    from lingshu.world_video.hextrack import img

    def probe(t, frame):
        return t.recovery.step(frame, t.obj, t.e, img, None, 0., None, t.visibility)

    keys = [arm.anchor.copy() for arm in (tracker.obj.a, tracker.obj.b)]
    before = tracker.obj.state()
    assert probe(tracker, _scene(MOVED))[0] is None
    assert recovery.pending is not None and tracker.obj.state() == before
    # Align the artificial test step with its clock before checking a restore.
    recovery.gap = tracker.obj.index
    checkpoint = json.loads(json.dumps(tracker.state()))
    restored = LiteTracker(BOX, "hex65-lite", checkpoint)
    for current in (tracker, restored):
        result, hold = probe(current, _scene(MOVED))
        box, similarity = result
        assert not hold and similarity > .8 and box.tolist() == MOVED
        for arm, key in zip((current.obj.a, current.obj.b), keys):
            assert arm.index == current.obj.policy.index == checkpoint["step"]
            assert arm.lost == 0 and arm.pending is None
            np.testing.assert_array_equal(arm.anchor, key)
            np.testing.assert_array_equal(arm.memory, key)
            np.testing.assert_array_equal(arm.c, [152, 92])
    assert tracker.state() == restored.state()
    assert tracker.observe(_scene(MOVED)) == restored.observe(_scene(MOVED))
    assert tracker.state() == restored.state()
    for frame in (_scene(), _scene(BOX, MOVED)):
        one = LiteTracker(BOX, "hex65-lite", checkpoint)
        assert probe(one, frame)[0] is None
        assert one.recovery.pending is None and one.obj.state() == before


@pytest.mark.parametrize("mutation", ["flag", "nan", "edge", "size", "index", "binding", "missing"])
def test_checkpoint_validation_even_after_rehash(mutation):
    tracker = _tracker()
    state = tracker.recovery
    state.pending = np.float32(MOVED)
    state.gap = 14
    state.previous = np.zeros((72, 120), np.uint8)
    binding = tracker.visibility_binding
    saved = state.state(14, binding)
    restore = _recovery.Recovery.restore
    assert restore(saved, 14, binding, tracker.shape).state(14, binding) == saved
    raw = bytearray(base64.b64decode(saved["data"]))
    if mutation == "flag":
        raw[16] = 2
    if mutation == "nan":
        offset = _recovery._PROTO_OFFSET
        raw[offset:offset+4] = np.float32(np.nan).tobytes()
    if mutation == "edge":
        offset = _recovery._BOX_OFFSET
        raw[offset:offset+4] = np.float32(220).tobytes()
    if mutation == "size":
        raw.pop()
    saved = dict(data=base64.b64encode(raw).decode(), sha=hashlib.sha256(binding+raw).hexdigest())
    with pytest.raises(ValueError, match="recovery|prototype"):
        restore(None if mutation == "missing" else saved, 15 if mutation == "index" else 14,
                b"other" if mutation == "binding" else binding, tracker.shape)


def test_tiny_scaled_roi_and_mode_mismatch():
    pytest.importorskip("onnxruntime")
    roi = [6, 64, 8, 8]
    tracker = LiteTracker(roi, "hex65-lite")
    assert tracker.observe(np.zeros((256, 7680, 3), np.uint8))[0]["box"] == roi
    state = tracker.state()
    assert LiteTracker(roi, "hex65-lite", state).state() == state
    with pytest.raises(ValueError):
        LiteTracker(roi, "hex64-lite", state)
    del state["recovery"]
    with pytest.raises(ValueError, match="recovery"):
        LiteTracker(roi, "hex65-lite", state)


def test_invalid_pixel_format_cannot_create_a_broken_checkpoint():
    pytest.importorskip("onnxruntime")
    t = LiteTracker(BOX, "hex65-lite")
    for frame in (_scene().astype("f"), _scene()[:, :, 0], np.zeros((144, 240, 4), "u1")):
        with pytest.raises(ValueError, match="uint8 BGR"):
            t.observe(frame)
        assert t.state() is None
    t.observe(_scene(BOX))
    before = t.state()
    with pytest.raises(ValueError, match="uint8 BGR"):
        t.observe(_scene().astype("f"))
    assert t.state() == before


@pytest.mark.parametrize("wh", [(12, 9), (129, 96), (25, 111)])
def test_unreliable_internal_support_keeps_original_decision(wh):
    seed = np.float32([0, 0, *wh])
    arm = SimpleNamespace(seed=seed, memory_net=IdentityMemory(np.eye(1, 160, dtype="f")[0]))
    pair = SimpleNamespace(a=arm, policy=SimpleNamespace(evidence=np.zeros((1, 10))))
    frame = _scene()
    recovery = _recovery.Recovery(frame, list(map(int, seed)), arm)
    for _ in range(40):
        assert recovery.step(frame, pair, None, None, BOX, .1, None, None) == (None, False)
    assert recovery.gap == 0


def test_live_substitution_recovery_and_resume_during_long_gap():
    pytest.importorskip("onnxruntime")
    from lingshu.world_video.geometry import iou

    path = Path(__file__).resolve().parents[1] / "bench" / "bench_hextrack_long_gap.py"
    scene = runpy.run_path(str(path))["scene"]
    clip = list(scene(4101, "substitute"))
    roi = clip[0][1]
    t = LiteTracker(roi, "hex65-lite")
    resumed = None
    relocked = 0
    hits = []
    for n, (frame, actual, _, _) in enumerate(clip):
        obs = t.observe(frame)
        if resumed is not None:
            assert resumed.observe(frame) == obs
        if n == 55:
            resumed = LiteTracker(roi, "hex65-lite", json.loads(json.dumps(t.state())))
        if actual is None:
            assert not obs
        elif n >= 55:
            hits.append(bool(obs and iou(obs[0]["box"], actual) >= .5))
            if obs and "relocalization" in obs[0]:
                assert obs[0]["relocalization"]["reason"] == "confirmed_identity"
                relocked += 1
    assert relocked and any(all(hits[i:i+5]) for i in range(26))
    assert t.state() == resumed.state()
