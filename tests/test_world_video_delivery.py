"""Public entry point and durability regressions for the optional video workbench."""

import csv
import hashlib
import json
import runpy
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

np = pytest.importorskip("numpy")
from lingshu.world_video import session
from lingshu.world_video.demo import make_demo
from lingshu.world_video.engine import VideoWorld
from lingshu.world_video.perception import ASSETS


@pytest.fixture
def video_backend():
    """The video-enabled job prepares both model weights and the example session."""
    pytest.importorskip("cv2")


def rows(db):
    with sqlite3.connect(db) as con:
        return list(con.execute("select n,record from frames order by n"))


@pytest.mark.parametrize(
    "split_text,error",
    [
        ("alpha\ninvalid.name\n", "Invalid DAVIS sequence identifier"),
        ("alpha\nAUX\n", "Invalid DAVIS sequence identifier"),
        ("clip-one\nClip-One\n", "unique sequence identifiers"),
        ("", "unique sequence identifiers"),
    ],
)
def test_davis_rejects_invalid_sequence_ids_before_creating_outputs(tmp_path, split_text, error):
    tool = Path(__file__).resolve().parents[1] / "tools/world_video/prepare_davis_tracking.py"
    prepare = runpy.run_path(str(tool))["prepare"]
    archive = tmp_path / "davis.zip"
    with ZipFile(archive, "w") as pack:
        pack.writestr("DAVIS/ImageSets/2017/val.txt", split_text)

    destination = tmp_path / "result"
    with pytest.raises(ValueError, match=error):
        prepare(archive, destination)
    assert not destination.exists()


@pytest.mark.parametrize("polygon", [False, True])
def test_acceptance_scores_one_annotation_per_frame(tmp_path, video_backend, polygon):
    video = make_demo(tmp_path / "clip.avi", 2, 8, True)
    db = tmp_path / "clip.sqlite"
    roi = [43, 25, 17, 17]
    session.analyze(video, db, "target", roi)
    observed = session.get_frame(db, 1)["objects"][0]["box"]
    labels = []
    for x, y, w, h in (roi, observed):
        # The diamond occupies exactly half its enclosing rectangle.
        labels.append([x+w/2, y, x+w, y+h/2, x+w/2, y+h, x, y+h/2] if polygon else [x, y, w, h])
    truth = tmp_path / "groundtruth.txt"
    np.savetxt(truth, labels, delimiter=",")
    tool = Path(__file__).resolve().parents[1] / "tools/world_video/acceptance.py"
    output = tmp_path / "result.json"
    subprocess.run([sys.executable, str(tool), "tracking", "--truth", str(truth), "--video", str(video),
                    "--db", str(db), "--out", str(output)], check=True)
    scored = json.loads(output.read_bytes())
    assert (scored["frames"], scored["scored"], scored["forecasts_scored"]) == (2, 1, 1)
    assert scored["box_hits"] == scored["polygon_hits"] == 1
    assert scored["mean_iou"] == 1 and scored["mean_polygon_iou"] == pytest.approx(0.5 if polygon else 1)
    assert scored["observed_mean_center_error_px"] == 0


@pytest.mark.parametrize("mode,roi", [("target", [43, 25, 17, 17]), ("native", [43, 25, 17, 17]), ("native-longterm", [43, 25, 17, 17]), ("native-verified", [43, 25, 17, 17]), ("shapes", None), ("objects", None)])
def test_paused_and_uninterrupted_are_identical(tmp_path, mode, roi, video_backend):
    path = ASSETS / "real-demo.avi" if mode == "objects" else make_demo(tmp_path / "示例.avi", 72, 8, True)
    whole = tmp_path / "whole.sqlite"
    resumed = tmp_path / "resumed.sqlite"
    a = session.analyze(path, whole, mode, roi)
    b = session.analyze(path, resumed, mode, roi, limit=53)
    assert b["last_frame"] == 52 and not b["complete"]
    if mode in session.NATIVE_MODES:
        from lingshu.world_video import native_tracker

        versions = {
            "native": native_tracker.MODEL_VERSION,
            "native-longterm": native_tracker.LONGTERM_MODEL_VERSION,
            "native-verified": native_tracker.VERIFIED_MODEL_VERSION,
        }
        with closing(sqlite3.connect(resumed)) as connection:
            checkpoint = connection.execute("SELECT checkpoint FROM session").fetchone()[0]
        assert b["mode"] == mode and json.loads(checkpoint)["region"]["model"] == versions[mode]
    assert session.analyze(path, resumed, mode, roi)["complete"]
    assert rows(whole) == rows(resumed)
    assert a["last_frame"] == (107 if mode == "objects" else 71)
    before = rows(resumed)
    session.analyze(path, resumed, mode, roi)
    assert before == rows(resumed)


def test_crash_rolls_back_partial_batch(tmp_path, video_backend):
    path = make_demo(tmp_path / "s.avi", 28, 8, True)
    db = tmp_path / "s.sqlite"
    stop_code = "from lingshu.world_video.session import analyze; import os,sys; analyze(sys.argv[1],sys.argv[2],'shapes',progress=lambda r,f,t:os._exit(34) if r['n']==16 else None)"
    proc = subprocess.run(
        [sys.executable, "-c", stop_code, str(path), str(db)], timeout=40
    )
    assert proc.returncode == 34
    assert session.session_info(db)["last_frame"] == 11
    assert len(rows(db)) == 12
    assert session.analyze(path, db, "shapes")["last_frame"] == 27
    with sqlite3.connect(db) as con:
        assert con.execute("pragma integrity_check").fetchone() == ("ok",)


def test_verified_small_roi_initializes_and_resumes(tmp_path, video_backend):
    from lingshu.world_video.native_tracker import VERIFIED_MODEL_VERSION

    video = make_demo(tmp_path / "small.avi", 18, 8, True)
    roi = [43, 25, 8, 5]
    with pytest.raises(ValueError, match="至少 8 像素"):
        session.analyze(video, tmp_path / "longterm.sqlite", "native-longterm", roi)
    with pytest.raises(ValueError, match="至少 5 像素"):
        session.analyze(video, tmp_path / "too-small.sqlite", "native-verified", [43, 25, 8, 4])
    whole, resumed = tmp_path / "whole.sqlite", tmp_path / "resumed.sqlite"
    assert session.analyze(video, whole, "native-verified", roi)["complete"]
    paused = session.analyze(video, resumed, "native-verified", roi, limit=4)
    assert paused["last_frame"] == 3 and not paused["complete"]
    assert session.get_frame(resumed, 0)["objects"][0]["box"] == roi
    with closing(session.connect(resumed, True)) as connection:
        checkpoint = json.loads(connection.execute("SELECT checkpoint FROM session").fetchone()[0])
    assert checkpoint["region"]["model"] == VERIFIED_MODEL_VERSION
    assert session.analyze(video, resumed, "native-verified", roi)["complete"]
    assert rows(whole) == rows(resumed)


def test_native_resume_in_observation_gap(tmp_path, video_backend):
    import cv2
    from lingshu.world_video.native_tracker import NativeTracker

    path = tmp_path / "gap.avi"
    roi = [15, 19, 18, 18]
    texture = np.random.default_rng(729).integers(24, 252, (18, 18, 3), dtype=np.uint8)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (96, 72))
    assert writer.isOpened()
    try:
        for n in range(22):
            frame = np.zeros((72, 96, 3), dtype=np.uint8)
            if n < 7 or n >= 16:
                x = 15 + min(n, 6)
                frame[19:37, x:x + 18] = texture
            writer.write(frame)
    finally:
        writer.release()
    full, partial = tmp_path / "full.sqlite", tmp_path / "partial.sqlite"
    assert session.analyze(path, full, "native", roi)["complete"]
    assert session.analyze(path, partial, "native", roi, limit=12)["last_frame"] == 11
    assert session.get_frame(partial, 11)["objects"] == []
    with closing(session.connect(partial, True)) as con:
        checkpoint = json.loads(con.execute("SELECT checkpoint FROM session").fetchone()[0])["region"]
    assert checkpoint["misses"] >= 1
    with pytest.raises(ValueError, match="模型版本"):
        NativeTracker(roi, dict(checkpoint, model="other"))
    assert session.analyze(path, partial, "native", roi)["complete"]
    assert rows(full) == rows(partial)
    assert session.get_frame(partial, 21)["objects"][0]["id"] == "T00001"


def test_native_cell_features_match_checkpoint_arithmetic(video_backend):
    import cv2
    from lingshu.nn.hex_cnn import hex_conv, kernel_center_surround
    from lingshu.world_video.native_tracker import GRID, WINDOW, _cells

    rng = np.random.default_rng(1327)
    for patch in (rng.integers(0, 256, (128, 128, 3), dtype=np.uint8),
                  np.zeros((128, 128, 3), dtype=np.uint8)):
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        magnitude, angle = cv2.cartToPolar(
            cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1),
            cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1),
        )
        angle *= 6 / np.pi
        lower = np.floor(angle)
        bins, fraction = lower.astype(np.uint8) % 6, angle - lower
        hist = []
        for direction in range(6):
            votes = np.where(bins == direction, magnitude * (1 - fraction), 0)
            votes += np.where(bins == (direction - 1) % 6, magnitude * fraction, 0)
            hist.append(cv2.resize(votes, (GRID, GRID), interpolation=cv2.INTER_AREA))
        hist = np.stack(hist, axis=2)
        energy = cv2.blur(np.square(hist).sum(axis=2), (3, 3))
        hist /= np.sqrt(energy[:, :, None] + 0.00015)
        color = cv2.resize(patch, (GRID, GRID), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        lattice = color.copy()
        lattice[1::2, :-1] = 0.5 * (color[1::2, :-1] + color[1::2, 1:])
        surround = hex_conv(lattice, kernel_center_surround())
        color -= color.mean(axis=(0, 1))
        channels = np.concatenate((np.minimum(hist, 0.9), color * 1.8, surround * 2.5), axis=2)
        expected = (channels * WINDOW[:, :, None]).transpose(2, 0, 1)
        np.testing.assert_array_equal(_cells(patch), expected)


def test_native_location_waits_for_inference_after_feature_failure(video_backend, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from lingshu.world_video import native_tracker

    started, release, finished, failed = (Event() for _ in range(4))

    def response(*args, **kwargs):
        started.set()
        try:
            assert release.wait(5), "inference was not released"
            return np.zeros((5, 32, 32), np.float32)
        finally:
            finished.set()

    def broken_features(patch):
        assert started.wait(5), "inference did not start"
        failed.set()
        raise ValueError("feature extraction failed")

    observer = object.__new__(native_tracker._Observer)
    observer.name = "native"
    observer.search_filter = np.zeros((12, 32, 17), np.complex64)
    monkeypatch.setattr(observer, "_response", response)
    monkeypatch.setattr(native_tracker, "_cells", broken_features)
    with ThreadPoolExecutor(1) as caller:
        result = caller.submit(observer._locate, np.zeros((64, 64, 3), np.uint8),
                               np.array([32.0, 32.0]), np.array([24.0, 24.0]))
        try:
            assert failed.wait(5), "feature extraction did not run"
            assert not result.done() and not finished.is_set()
        finally:
            release.set()
        with pytest.raises(ValueError, match="feature extraction failed"):
            result.result(timeout=5)
        assert finished.is_set()


@pytest.mark.parametrize("backend", ["opencv", "onnxruntime"])
def test_concurrent_native_sessions_keep_independent_checkpoints(tmp_path, video_backend, monkeypatch, backend):
    from concurrent.futures import ThreadPoolExecutor
    from lingshu.world_video import native_tracker

    if backend == "opencv":
        monkeypatch.setattr(native_tracker, "find_spec", lambda _: None)
    else:
        pytest.importorskip("onnxruntime")
    video = make_demo(tmp_path / "concurrent.avi", 24, 8, True)
    regions = ([43, 25, 17, 17], [43, 25, 8, 5])

    def analyze(index, tag, pause):
        database = tmp_path / f"{tag}-{index}.sqlite"
        if pause:
            paused = session.analyze(video, database, "native-verified", regions[index], limit=9)
            assert paused["last_frame"] == 8 and not paused["complete"]
        assert session.analyze(video, database, "native-verified", regions[index])["complete"]
        with closing(session.connect(database, True)) as connection:
            checkpoint = connection.execute("SELECT checkpoint FROM session").fetchone()[0]
        assert json.loads(checkpoint)["region"]["backend"] == backend
        return rows(database), checkpoint

    expected = [analyze(index, "sequential", False) for index in range(2)]
    with ThreadPoolExecutor(2) as callers:
        actual = list(callers.map(lambda index: analyze(index, "concurrent", True), range(2)))
    assert actual == expected


def test_native_rejected_frame_preserves_target_state(video_backend, monkeypatch):
    from lingshu.world_video.native_tracker import NativeTracker

    roi = [20, 16, 24, 22]
    image = np.random.default_rng(73).integers(0, 255, (64, 80, 3), dtype=np.uint8)
    tracker = NativeTracker(roi)
    for _ in range(3):
        assert tracker.observe(image)
    before = tracker.state()
    assert before["frames"] == 3
    for observer in tracker.observers:
        monkeypatch.setattr(observer, "_locate", lambda f, xy, size: (0.95, xy + 3, size, 0.25, 8.0))
    # Frame four would normally update both learned templates. Its dark crop is rejected.
    assert tracker.observe(np.zeros_like(image)) == []
    after = tracker.state()
    assert after["frames"] == 4 and after["misses"] == 1
    assert after["view"] == before["view"]
    for name, branch in after["observers"].items():
        assert branch["misses"] == 1
        for field in ("xy", "size", "previous_patch", "scene", "recent", "adaptive"):
            assert branch[field] == before["observers"][name][field]
    with pytest.raises(ValueError, match="帧序号"):
        NativeTracker(roi, dict(after, frames=False))


def test_native_recovers_relocated_target_after_an_empty_shot(video_backend):
    import cv2
    from lingshu.world_video.geometry import iou
    from lingshu.world_video.native_tracker import NativeTracker

    rng = np.random.default_rng(4821)
    background = cv2.resize(rng.integers(12, 160, (9, 12, 3), dtype=np.uint8),
                            (192, 144), interpolation=cv2.INTER_LINEAR)
    empty = np.full_like(background, (190, 203, 215))
    texture = cv2.resize(rng.integers(20, 255, (8, 6, 3), dtype=np.uint8),
                         (24, 32), interpolation=cv2.INTER_NEAREST)
    first, returned = background.copy(), empty.copy()
    first[22:54, 21:45] = texture
    returned[85:117, 142:166] = texture
    tracker = NativeTracker([21, 22, 24, 32], longterm=True)
    assert tracker.observe(first)
    assert tracker.observe(empty) == []
    saved = json.loads(json.dumps(tracker.state()))
    resumed = NativeTracker([21, 22, 24, 32], saved)
    for frame in (empty, returned):
        result = tracker.observe(frame)
        assert resumed.observe(frame) == result
    assert result and iou(result[0]["box"], [142, 85, 24, 32]) >= 0.7
    assert resumed.state() == tracker.state()


def test_native_edge_search_confirms_after_resume(video_backend):
    import cv2
    from lingshu.world_video.geometry import iou
    from lingshu.world_video.native_tracker import NativeTracker, V7_MODEL_VERSION

    rng = np.random.default_rng(4821)
    texture = cv2.resize(rng.integers(20, 255, (8, 6, 3), dtype=np.uint8),
                         (24, 32), interpolation=cv2.INTER_NEAREST)
    empty = np.full((144, 192, 3), 65, dtype=np.uint8)
    first, returned = empty.copy(), empty.copy()
    first[22:54, :24] = returned[85:117, 142:166] = texture
    roi = [0, 22, 24, 32]
    tracker = NativeTracker(roi, verify_identity=True)
    assert tracker.observe(first)
    assert tracker.observe(empty) == []
    assert tracker.observe(empty) == []
    # Two observers last saw a partially clipped target moving off the left edge.
    for observer in tracker.observers[:2]:
        observer.xy[0] = 1
    historical = NativeTracker(roi, dict(tracker.state(), model=V7_MODEL_VERSION))
    for model in (historical, tracker):
        assert model.observe(empty) == []
    assert "edge_search" not in historical.state()
    assert tracker.state()["edge_search"] is None
    assert tracker.observe(empty) == []
    tracker.observe(returned)
    saved = json.loads(json.dumps(tracker.state()))
    assert iou(saved["edge_search"], [142, 85, 24, 32]) >= 0.7
    # An intervening blank frame invalidates the proposal.
    interrupted = NativeTracker(roi, saved)
    assert interrupted.observe(empty) == []
    assert interrupted.state()["edge_search"] is None
    resumed = NativeTracker(roi, saved)
    result = tracker.observe(returned)
    assert result and iou(result[0]["box"], [142, 85, 24, 32]) >= 0.7
    assert resumed.observe(returned) == result
    assert resumed.state() == tracker.state() and "edge_search" not in tracker.state()
    for invalid in ([], [True, 0, 24, 32], [1, 2, 0, 32]):
        with pytest.raises(ValueError, match="出画重搜"):
            NativeTracker(roi, dict(saved, edge_search=invalid))


def test_foreground_reentry_waits_for_local_loss_and_survives_resume(video_backend, monkeypatch):
    import cv2
    from lingshu.world_video.geometry import iou
    from lingshu.world_video.native_tracker import NativeTracker, V8_MODEL_VERSION

    roi = [16, 18, 28, 32]
    target_box = [111, 78, 28, 32]
    rng = np.random.default_rng(13)
    texture = rng.integers(0, 80, (8, 7, 3), dtype=np.uint8) + np.uint8([12, 40, 155])
    texture = cv2.resize(texture, (28, 32), interpolation=cv2.INTER_NEAREST)
    empty = np.full((144, 192, 3), 110, dtype=np.uint8)
    first, returned = empty.copy(), empty.copy()
    first[18:50, 16:44] = returned[78:110, 111:139] = texture
    tracker = NativeTracker(roi, verify_identity=True)
    tracker.observe(first)
    # Exercise the fallback independently of the original template search.
    monkeypatch.setattr(NativeTracker, "_find_after_cut", lambda *args, **kwargs: None)
    tracker.search_after_exit = True
    tracker.frames = 6
    assert tracker._after_exit(returned) is None and tracker.reentry_box is None
    tracker.misses = 2
    old = NativeTracker(roi, dict(tracker.state(), model=V8_MODEL_VERSION))
    assert old._after_exit(returned) is None and old.reentry_box is None
    assert tracker._after_exit(empty) is None and tracker.reentry_box is None
    assert tracker._after_exit(returned) is None
    assert iou(tracker.reentry_box, target_box) >= 0.5
    resumed = NativeTracker(roi, json.loads(json.dumps(tracker.state())))
    observed = tracker.observe(returned)
    assert observed and iou(observed[0]["box"], target_box) >= 0.5
    assert resumed.observe(returned) == observed
    assert resumed.state() == tracker.state() and "edge_search" not in tracker.state()


@pytest.mark.parametrize("version", ["current", "v14", "v13", "v12", "v11", "v10"])
def test_small_target_recheck_confirms_stationary_candidates_across_resume(video_backend, monkeypatch, version):
    import cv2
    from lingshu.world_video.native_tracker import (
        NativeTracker,
        V10_MODEL_VERSION,
        V11_MODEL_VERSION,
        V12_MODEL_VERSION,
        V13_MODEL_VERSION,
        V14_MODEL_VERSION,
    )

    roi = [24, 24, 24, 24]
    background = np.full((144, 192, 3), 100, dtype=np.uint8)
    target = cv2.resize(
        np.random.default_rng(1503).integers(0, 255, (8, 8, 3), dtype=np.uint8),
        (24, 24), interpolation=cv2.INTER_NEAREST,
    )
    first = background.copy()
    first[24:48, 24:48] = target
    tracker = NativeTracker(roi, verify_identity=True)
    assert tracker.observe(first)
    historical = {
        "v10": V10_MODEL_VERSION,
        "v11": V11_MODEL_VERSION,
        "v12": V12_MODEL_VERSION,
        "v13": V13_MODEL_VERSION,
        "v14": V14_MODEL_VERSION,
    }
    if version in historical:
        tracker = NativeTracker(roi, dict(tracker.state(), model=historical[version]))
    original_positions = [observer.xy.copy() for observer in tracker.observers]
    anchor_view = tracker.observers[0].anchor_view
    monkeypatch.setattr(NativeTracker, "_observe_local", lambda *args: [])
    monkeypatch.setattr(NativeTracker, "_verified_box", lambda self, frame, box, bins, view: box)

    positions = {
        12: [72, 72, 24, 24],
        13: [96, 72, 24, 24],
        14: [120, 72, 24, 24],
        15: [120, 72, 24, 24],
        16: [120, 72, 24, 24],
    }

    def recovery(self, frame):
        number = int(frame[0, 0, 0])
        x, y, width, height = positions[number]
        return (
            np.asarray([x + width / 2, y + height / 2]),
            np.asarray([width, height]),
            np.zeros((128, 128, 3), dtype=np.uint8),
            np.zeros_like(anchor_view) if number == 15 else anchor_view,
            0.9,
        )

    monkeypatch.setattr(NativeTracker, "_contrast_recovery", recovery)
    features = (tracker.full_color, tracker.background)
    for _ in range(6):
        tracker.frames += 1
        assert tracker.observe(background, features=features) == []
    tracker.frames = 11
    assert tracker.observe(background, features=features) == []
    tracker.frames = 12
    assert tracker.observe(np.full_like(background, 12), features=features) == []
    assert tracker.state()["contrast_box"] == [72, 72, 24, 24]
    resumed = NativeTracker(roi, json.loads(json.dumps(tracker.state())))

    reacquired = positions[16]
    for frame_number, expected in ((13, None), (14, None), (15, reacquired if version == "v10" else None), (16, reacquired)):
        frame = np.full_like(background, frame_number)
        tracker.frames = resumed.frames = frame_number - 1
        live = tracker.observe(frame, features=features)
        restored = resumed.observe(frame, features=features)
        assert live == restored
        assert live == [] if expected is None else live[0]["box"] == expected
        assert tracker.state()["contrast_box"] == positions[frame_number]
        assert tracker.state() == resumed.state()

    assert all(
        np.array_equal(before, after.xy)
        for before, after in zip(original_positions, tracker.observers, strict=True)
    )
    state = tracker.state()
    for invalid in (
        dict(state, unobserved=True),
        dict(state, unobserved=state["frames"]),
        dict(state, contrast_box=[72, 72, 0, 24]),
    ):
        with pytest.raises(ValueError, match="重搜|缺失计数"):
            NativeTracker(roi, invalid)


def test_longterm_color_evidence_hides_background_and_refines_a_visible_box(video_backend):
    from lingshu.world_video.geometry import center, iou
    from lingshu.world_video.native_tracker import CONTEXT, LONGTERM_MODEL_VERSION, NativeTracker, _appearance, _crop

    rng = np.random.default_rng(71)
    background = rng.integers(20, 70, (96, 128, 3), dtype=np.uint8)
    target = rng.integers(0, 45, (30, 32, 3), dtype=np.uint8) + [40, 70, 180]
    roi = [36, 30, 32, 30]
    first = background.copy()
    first[30:60, 36:68] = target
    tracker = NativeTracker(roi, verify_identity=True)
    assert tracker.observe(first)[0]["box"] == roi
    saved = tracker.state()
    resumed = NativeTracker(roi, json.loads(json.dumps(saved)))
    old = NativeTracker(roi, dict(saved, model=LONGTERM_MODEL_VERSION))

    def report(model, frame):
        crop = _crop(frame, center(roi), np.asarray(roi[2:]) * (CONTEXT / 128), 128)
        return model._observation(frame, roi, 0.9, crop, _appearance(crop))

    assert report(old, background)[0]["box"] == roi
    assert report(tracker, background) == report(resumed, background) == []
    moved = background.copy()
    moved[30:60, 41:73] = target
    observation = report(tracker, moved)
    assert observation == report(resumed, moved)
    truth = [41, 30, 32, 30]
    assert iou(observation[0]["box"], truth) > iou(roi, truth)
    assert observation[0]["template_id"] == "T00001"
    assert tracker.state() == saved


@pytest.mark.parametrize("version", ["v12", "v13", "v14"])
def test_reported_fusion_preserves_search_training_and_historical_resume(video_backend, monkeypatch, version):
    from lingshu.world_video import native_tracker as native

    roi = [20, 16, 24, 22]
    image = np.random.default_rng(1703).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    current = native.NativeTracker(roi, verify_identity=True)
    assert current.observe(image)[0]["box"] == roi
    saved = current.state()
    historical_model = {
        "v12": native.V12_MODEL_VERSION,
        "v13": native.V13_MODEL_VERSION,
        "v14": native.V14_MODEL_VERSION,
    }[version]
    historical = native.NativeTracker(roi, dict(saved, model=historical_model))
    resumed = native.NativeTracker(roi, json.loads(json.dumps(historical.state())))
    trackers = (current, historical, resumed)
    crops, learned_boxes, measured_boxes = [], [], []
    commit = native.NativeTracker._commit

    def record_commit(self, frame, scene, candidates, box):
        learned_boxes.append(list(box))
        commit(self, frame, scene, candidates, box)

    def record_verification(self, frame, box, bins, view):
        crops.append(bins.copy())
        measured_boxes.append(list(box))
        return box

    monkeypatch.setattr(native.NativeTracker, "_commit", record_commit)
    monkeypatch.setattr(native.NativeTracker, "_verified_box", record_verification)
    for tracker in trackers:
        for index, observer in enumerate(tracker.observers):
            xy = observer.xy + [1.49 if index == 2 else 0.49, 0]
            size = observer.size.copy()
            box = native.clip_box((*(xy - size / 2), *size), 96, 64)
            candidate = native._Candidate(box, 0.9, xy, size, observer.previous_patch.copy(), None)
            monkeypatch.setattr(observer, "propose", lambda *args, value=candidate: value)

    features = native.scene_features(image)
    observations = [tracker.observe(image, features=features) for tracker in trackers]
    assert observations[0][0]["box"] == [21, 16, 24, 22]
    assert observations[1] == observations[2]
    assert observations[1][0]["box"] == (roi if version == "v12" else [21, 16, 24, 22])
    assert learned_boxes == [roi] * 3
    assert 20.5 < measured_boxes[0][0] < 21
    if version == "v12":
        assert measured_boxes[1:] == [roi] * 2
    else:
        assert measured_boxes[1:] == [measured_boxes[0]] * 2
    for crop in crops[1:]:
        np.testing.assert_array_equal(crop, crops[0])
    states = [tracker.state() for tracker in trackers]
    assert states[1] == states[2]
    assert states[0]["model"] == native.VERIFIED_MODEL_VERSION
    states[0]["model"] = historical_model
    assert states[0] == states[1]


def test_secondary_peaks_skip_neighboring_responses_and_preserve_input(video_backend):
    from lingshu.world_video.native_tracker import _secondary_peaks

    response = np.zeros((30, 40), np.float32)
    response[1:4, 1:4] = 0.97
    response[18, 26] = 0.88
    response[26, 6] = 0.74
    response[12, 18] = 0.68
    saved = response.copy()
    peaks = list(_secondary_peaks(response, np.array([8, 8])))
    assert [point for point, score in peaks] == [(26, 18), (6, 26)]
    np.testing.assert_array_equal(response, saved)
    assert not list(_secondary_peaks(np.full((10, 10), 0.44, np.float32), np.array([6, 6])))


@pytest.mark.parametrize("failure", [None, "confidence", "peak", "contrast", "displacement", "outside", "pattern"])
@pytest.mark.parametrize("version,primary", [("current", False), ("v13", False), ("current", True)])
def test_secondary_recovery_requires_fixed_anchor_and_preserves_primary(video_backend, monkeypatch, failure, version, primary):
    import cv2
    from lingshu.world_video import native_tracker as native

    texture = np.random.default_rng(1348).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    calls, matches = [], []
    key = SimpleNamespace(roi=[20, 20, 24, 24], size=np.array([24, 24]), anchor_view=texture,
                          anchor_signature=native._signature(texture))

    def locate(frame, origin, extent, *, anchor):
        calls.append((origin.copy(), anchor))
        if len(calls) == 1:
            return 0.0, origin, extent, 0.0, 0.0
        position = origin.copy()
        if failure == "displacement":
            position = origin + extent
        if failure == "outside":
            position = np.array([-1.0, -1.0])
        return (0.64 if failure == "confidence" else 0.9, position, extent,
                0.12 if failure == "peak" else 0.2, 4.9 if failure == "contrast" else 8.0)

    def match_template(image, template, method):
        if image.ndim == 3:
            return np.array([[0.21 if failure == "pattern" else 0.9]], np.float32)
        response = np.zeros((60, 90), np.float32)
        response[2, 2], response[35, 55] = 0.95, 0.85
        return response

    def candidate(frame, point, correlation, pixels, ratio, size, view, reference_color):
        matches.append(point)
        if point == (2, 2) and not primary:
            return None  # The strongest spatial peak fails the photometric checks.
        return np.array([55.0, 35.0]), size, np.zeros((128, 128, 3), np.uint8), view, 0.9

    key._locate = locate
    tracker = object.__new__(native.NativeTracker)
    tracker.observers, tracker.view = [key], texture
    tracker.model = native.VERIFIED_MODEL_VERSION if version == "current" else native.V13_MODEL_VERSION
    monkeypatch.setattr(cv2, "matchTemplate", match_template)
    monkeypatch.setattr(tracker, "_template_match", candidate)
    image = np.random.default_rng(2026).integers(0, 256, (144, 192, 3), dtype=np.uint8)
    found = tracker._find_after_cut(image)
    uses_secondary = version == "current" and not primary
    assert (found is not None) == (primary or uses_secondary and failure is None)
    assert len(calls) == (2 if uses_secondary else 1)
    assert all(anchor for origin, anchor in calls)
    assert ((55, 35) in matches) == uses_secondary


def test_appearance_memory_is_bounded_and_restores_recent_samples(video_backend):
    from lingshu.world_video.native_tracker import NativeTracker, V5_MODEL_VERSION

    roi = [20, 16, 32, 28]
    image = np.random.default_rng(43).integers(0, 255, (64, 80, 3), dtype=np.uint8)
    tracker = NativeTracker(roi, verify_identity=True)
    for _ in range(29):
        assert tracker.observe(image)
    saved = tracker.state()
    assert [sample[0] for sample in saved["identity_samples"]] == [9, 13, 17, 21, 25, 29]
    resumed = NativeTracker(roi, json.loads(json.dumps(saved)))
    for _ in range(6):
        assert tracker.observe(image) == resumed.observe(image)
    assert tracker.state() == resumed.state()
    for invalid in ([], saved["identity_samples"] * 2, [[30, saved["identity_samples"][0][1]]],
                    [[9, "bad"]], list(reversed(saved["identity_samples"]))):
        with pytest.raises(ValueError):
            NativeTracker(roi, dict(saved, identity_samples=invalid))
    historical = dict(saved, model=V5_MODEL_VERSION)
    del historical["identity_samples"]
    historical.pop("output_size", None)
    historical.pop("output_trust", None)
    assert NativeTracker(roi, historical, verify_identity=True).state() == historical


def test_v15_deadlock_recovery_breaks_rejected_distractor_lock_and_survives_resume(video_backend, monkeypatch):
    import cv2
    from lingshu.world_video.geometry import iou
    from lingshu.world_video.native_tracker import NativeTracker, V14_MODEL_VERSION

    roi = [16, 18, 28, 32]
    target_box = [118, 82, 28, 32]
    rng = np.random.default_rng(20261207)
    texture = rng.integers(0, 75, (8, 7, 3), dtype=np.uint8) + np.uint8([15, 45, 160])
    texture = cv2.resize(texture, (28, 32), interpolation=cv2.INTER_NEAREST)
    empty = np.full((144, 192, 3), 110, dtype=np.uint8)
    first, returned = empty.copy(), empty.copy()
    first[18:50, 16:44] = returned[82:114, 118:146] = texture
    live = NativeTracker(roi, verify_identity=True)
    assert live.observe(first)
    v14 = NativeTracker(roi, dict(live.state(), model=V14_MODEL_VERSION))

    # Simulate observers staying locked on a distractor rejected by identity memory (misses==0, unobserved climbs).
    for model in (live, v14):
        model.misses = 0
        model.unobserved = 6
        model.frames = 11
    monkeypatch.setattr(NativeTracker, "_find_after_cut", lambda *args, **kwargs: None)
    monkeypatch.setattr(NativeTracker, "_contrast_recovery", lambda *args, **kwargs: None)
    # Keep local verification rejecting the distractor while testing reentry activation.
    orig_obs = NativeTracker._observation
    monkeypatch.setattr(
        NativeTracker,
        "_observation",
        lambda self, frame, box, score, crop, view: orig_obs(self, frame, box, score, crop, view)
        if iou(box, target_box) >= 0.4 else [],
    )
    assert v14.observe(returned) == []
    assert not v14.search_after_exit
    assert live.observe(returned) == []
    assert live.search_after_exit and live.reentry_box is not None and iou(live.reentry_box, target_box) >= 0.5
    saved = json.loads(json.dumps(live.state()))
    resumed = NativeTracker(roi, saved)
    recovered = live.observe(returned)
    assert recovered and iou(recovered[0]["box"], target_box) >= 0.5
    assert resumed.observe(returned) == recovered
    assert resumed.state() == live.state()


def test_v15_decoupled_output_scale_preserves_search_state_and_validates_checkpoint(video_backend):
    import cv2
    from lingshu.world_video.native_tracker import NativeTracker

    rng = np.random.default_rng(707)
    bg = rng.integers(30, 65, (160, 200, 3), dtype=np.uint8)
    patch = cv2.resize(rng.integers(20, 255, (8, 8, 3), dtype=np.uint8), (32, 32), interpolation=cv2.INTER_NEAREST)
    first = bg.copy()
    first[64:96, 84:116] = patch
    tracker = NativeTracker([84, 64, 32, 32], verify_identity=True)
    assert tracker.observe(first)
    assert "output_size" not in tracker.state()
    for _ in range(3):
        assert tracker.observe(first)
    saved = json.loads(json.dumps(tracker.state()))
    assert "output_size" in saved and "output_trust" in saved
    assert 0.0 <= saved["output_trust"] <= 1.0
    resumed = NativeTracker([84, 64, 32, 32], saved)
    for _ in range(5):
        assert tracker.observe(first) == resumed.observe(first)
    assert tracker.state() == resumed.state()
    for invalid in (
        dict(saved, output_size=[0.0, 20.0]),
        dict(saved, output_size=[-5.0, 20.0]),
        dict(saved, output_size=[True, 20.0]),
        dict(saved, output_size=[20.0]),
        dict(saved, output_trust=-0.01),
        dict(saved, output_trust=1.01),
        dict(saved, output_trust=True),
        {k: v for k, v in saved.items() if k != "output_trust"},
        {k: v for k, v in saved.items() if k != "output_size"},
    ):
        with pytest.raises(ValueError, match="输出尺度"):
            NativeTracker([84, 64, 32, 32], invalid)


@pytest.mark.parametrize("verified", [False, True])
def test_foreground_margin_can_recognize_a_target_against_a_changed_background(video_backend, verified):
    from lingshu.world_video.identity import AppearanceMemory, color_bins

    # The darker half of the first target shares the color of its original background.
    anchor = np.full((40, 40, 3), 32, dtype=np.uint8)
    anchor[12:28, 20:28] = 96
    changed = np.full_like(anchor, 224)
    changed[12:28, 12:28] = 32
    similar_surround = np.full_like(anchor, 32)
    old = AppearanceMemory(anchor)
    new = AppearanceMemory(anchor, use_foreground_margin=True)

    assert not old.accepts(changed, color_bins(changed), 2, verified)
    assert new.accepts(changed, color_bins(changed), 2, verified)
    assert not new.accepts(similar_surround, color_bins(similar_surround), 3, verified)


@pytest.mark.parametrize("legacy", [False, True])
def test_native_updates_follow_checkpoint_policy(video_backend, monkeypatch, legacy):
    from lingshu.world_video.native_tracker import LEGACY_MODEL_VERSION, NativeTracker

    roi = [20, 16, 24, 22]
    frame = np.random.default_rng(31).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    tracker = NativeTracker(roi)
    tracker.observe(frame)
    saved = tracker.state()
    if legacy:
        saved["model"] = LEGACY_MODEL_VERSION
        del saved["frames"]
    tracker = NativeTracker(roi, saved)
    learned = [[], [], []]
    for i, obs in enumerate(tracker.observers):
        # Two branches stay on the target. The third confidently follows another patch.
        xy = obs.xy + [38 if i == 1 else 0, 0]
        monkeypatch.setattr(obs, "_locate", lambda f, origin, size, pos=xy: (0.95, pos, size, 0.2, 8.0))
        monkeypatch.setattr(obs, "learn", lambda f, crop, old, log=learned[i]: log.append(old))
    for _ in range(3):
        assert tracker.observe(frame)[0]["box"] == roi
    assert learned == ([[True] * 3] * 3 if legacy else [[False], [], [False]])
    assert tracker.state()["model"] == saved["model"]
    assert tracker.state().get("frames") == (None if legacy else 4)


def test_native_real_video_restores_calibration_precision(video_backend):
    from lingshu.world_video.native_tracker import NativeTracker

    with session.video_reader(ASSETS / "real-demo.avi") as cap:
        ok, frame = cap.read()
        assert ok
        h, w = frame.shape[:2]
        roi = [w // 3, h // 3, w // 4, h // 4]
        live = NativeTracker(roi)
        live.observe(frame)
        resumed = NativeTracker(roi, json.loads(json.dumps(live.state())))
        for left, right in zip(live.observers, resumed.observers, strict=True):
            assert left.size_bias.dtype == right.size_bias.dtype
            assert left.center_bias.dtype == right.center_bias.dtype
        for _ in range(40):
            ok, frame = cap.read()
            assert ok and live.observe(frame) == resumed.observe(frame)


def test_mask_acceptance_preserves_official_empty_and_offset_regions():
    path = Path(__file__).resolve().parents[1] / "tools/world_video/acceptance.py"
    mask_region = runpy.run_path(str(path))["_mask_region"]
    assert mask_region("m0,0,0,0,0", 10, 8)[3] is None
    assert mask_region("m3,2,3,2,1,2,3", 10, 8)[3] == [4, 2, 2, 1]
    with pytest.raises(ValueError, match="run lengths"):
        mask_region("m3,2,3,2,1,2", 10, 8)


def test_native_checkpoint_pins_inference_backend(video_backend, monkeypatch):
    from lingshu.world_video import native_tracker as native

    roi = [20, 16, 24, 22]
    image = np.random.default_rng(17).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    monkeypatch.setattr(native, "find_spec", lambda name: None)
    tracker = native.NativeTracker(roi)
    tracker.observe(image)
    saved = tracker.state()
    assert saved["backend"] == "opencv"
    with pytest.raises(ValueError, match="ONNX Runtime"):
        native.NativeTracker(roi, dict(saved, backend="onnxruntime"))
    with pytest.raises(ValueError, match="推理引擎"):
        native.NativeTracker(roi, dict(saved, backend="unknown"))
    monkeypatch.setattr(native, "find_spec", lambda name: object())
    resumed = native.NativeTracker(roi, saved)
    assert resumed.backend == "opencv" and resumed.observe(image) == tracker.observe(image)


def test_longterm_acceptance_scores_missing_and_reappearing_frames(tmp_path, video_backend):
    path = Path(__file__).resolve().parents[1] / "tools/world_video/acceptance.py"
    score = runpy.run_path(str(path))["tracking_longterm"]
    video = make_demo(tmp_path / "clip.avi", 4, 8, True)
    db = tmp_path / "clip.sqlite"
    roi = [43, 25, 17, 17]
    assert session.analyze(video, db, "native", roi)["complete"]
    reappearing = session.get_frame(db, 3)["objects"][0]["box"]
    labels = tmp_path / "groundtruth.txt"
    np.savetxt(labels, [roi, [np.nan] * 4, [np.nan] * 4, reappearing], delimiter=",")
    result = score(video, labels, db, "native")
    assert result["scored"] == 3 and result["absent"] == result["false_positives"] == 2
    assert result["visible"] == result["reappearances"] == result["hits_on_first_reappearing_frame"] == 1
    assert result["gaps"] == [{"first_absent": 1, "last_absent": 2, "false_positives": 2,
                               "reappeared": 3, "first_hit": 3}]
    np.savetxt(labels, [roi, [0, np.nan, 3, 4]], delimiter=",")
    with pytest.raises(ValueError, match="valid VOT-LT"):
        score(video, labels, db, "native")


def test_longterm_recovery_stops_at_the_next_gap(tmp_path, video_backend):
    tool = Path(__file__).resolve().parents[1] / "tools/world_video/acceptance.py"
    score = runpy.run_path(str(tool))["tracking_longterm"]
    source = make_demo(tmp_path / "returns.avi", 9, 8, True)
    db, truth = tmp_path / "returns.sqlite", tmp_path / "truth.txt"
    roi = [43, 25, 17, 17]
    assert session.analyze(source, db, "native-longterm", roi)["complete"]
    hit = session.get_frame(db, 6)["objects"][0]["box"]
    missing, elsewhere = [np.nan] * 4, [0, 0, 1, 1]
    np.savetxt(truth, [roi, missing, elsewhere, elsewhere, missing, elsewhere, hit, missing, missing], delimiter=",")
    gaps = score(source, truth, db, "native-longterm")["gaps"]
    assert [(g["first_absent"], g["last_absent"], g["reappeared"], g["first_hit"]) for g in gaps] == [
        (1, 1, 2, None), (4, 4, 5, 6), (7, 8, None, None),
    ]


def test_lock_settings_and_export(tmp_path, video_backend):
    path = make_demo(tmp_path / "video.avi", 26, 8, True)
    db = tmp_path / "events.sqlite"
    session.analyze(path, db, "shapes", limit=5)
    with session.writer_lock(db), pytest.raises(RuntimeError):
        session.analyze(path, db, "shapes")
    with pytest.raises(ValueError):
        session.analyze(path, db, "target", [3, 5, 20, 20])
    new = make_demo(tmp_path / "different.avi", 24, 8, True)
    with pytest.raises(ValueError):
        session.analyze(new, db, "shapes")
    session.analyze(path, db, "shapes")
    for ext in ("jsonl", "csv", "events.jsonl"):
        dest = tmp_path / ("output." + ext)
        session.export(db, dest)
        with dest.open(encoding="utf-8-sig") as f:
            if ext == "csv":
                assert {int(r["frame"]) for r in csv.DictReader(f)} == set(range(26))
            else:
                data = [json.loads(l) for l in f]
                assert data
                if ext == "jsonl":
                    assert [r["n"] for r in data] == list(range(26))
                else:
                    assert all(
                        r["kind"] in ("retraction", "enablement", "migration")
                        for r in data
                    )
    with pytest.raises(ValueError):
        session.export(db, db)


def test_read_only_hypotheses_and_geometry(video_backend):
    db = ASSETS / "example.sqlite"
    before = session.file_hash(db)
    row = session.get_frame(db, 60)
    a, b = (o["id"] for o in row["objects"][:2])
    for relation in ("seek", "flee"):
        result = session.simulate(db, 60, a, b, relation, 5)
        assert result["target_frame"] == 65 and result["committed"] is False
        assert (
            result["verification"] == "unverified"
            and len(result["alternative_xy"]) == 2
        )
    with pytest.raises(ValueError):
        session.simulate(db, 60, a, a, "seek")
    assert before == session.file_hash(db)


def test_track_review_uses_committed_gaps_and_earliest_peak(tmp_path, capsys):
    from lingshu.world_video.__main__ import main

    db = tmp_path / "review.sqlite"
    with closing(session.connect(db)) as con:
        assert session.review_tracks(db) == {"last_frame": -1, "tracks": {}}
        for n in range(24):
            objs = []
            if n in (1, 2, 3, 5, 21):
                verified = {"error_px": 4.0} if n in (2, 3) else None
                objs.append(dict(id="A", label="person", verified=verified))
            if n == 8:
                objs.append(dict(id="B", label="car", verified=None))
            con.execute("INSERT INTO frames VALUES(?,?)", (n, session.encode({"objects": objs})))
        con.commit()
        con.execute("INSERT INTO frames VALUES(24,?)", (session.encode({"objects": []}),))
        assert main(["review", str(db), "--track", "A"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report == {"last_frame": 23, "tracks": {"A": {
            "label": "person", "first_frame": 1, "last_frame": 21, "observations": 5,
            "peak_error": {"frame": 2, "error_px": 4.0}, "gaps": [
                {"start": 4, "end": 4, "reappeared": 5},
                {"start": 6, "end": 20, "reappeared": 21},
                {"start": 22, "end": 23, "reappeared": None},
            ],
        }}}
        con.commit()
        tracks = session.review_tracks(db)["tracks"]
        assert tracks["A"]["gaps"][-1]["end"] == 24
        assert tracks["B"]["peak_error"] is None
        with pytest.raises(InterruptedError):
            session.review_tracks(db, stop=lambda: True)
        assert main(["review", str(db), "--track", "unknown"]) == 1
        assert "unknown" in capsys.readouterr().err


def test_simulation_checks_baseline_after_forecasting(tmp_path):
    db = tmp_path / "forecast.sqlite"

    def record(n, visible=True):
        objects = [dict(id="B", label="person", box=[70, 10, 6, 6])]
        if visible:
            objects.append(dict(id="A", label="person", box=[15 + 2*n, 20, 10, 8]))
        return session.encode({"objects": objects})

    def forecast():
        return session.simulate(db, 2, "A", "B", "seek", 2)

    with closing(session.connect(db)) as con:
        with con:
            con.execute("INSERT INTO session VALUES(1,?,2,'{}',0)", (session.encode(dict(width=120, height=80)),))
            con.executemany("INSERT INTO frames VALUES(?,?)", [(n, record(n)) for n in range(3)])
        before = forecast()
        assert before["baseline_check"] == {"status": "pending"}
        with con:
            con.executemany("INSERT INTO frames VALUES(?,?)", [(3, record(3)), (4, record(4))])
            con.execute("UPDATE session SET last_frame=4,complete=1")
        after = forecast()
        assert before["baseline_xy"] == after["baseline_xy"]
        assert before["alternative_xy"] == after["alternative_xy"]
        assert after["verification"] == "unverified" and after["committed"] is False
        assert after["baseline_check"] == {"status": "observed", "observed_xy": [28, 24],
                                           "error_px": pytest.approx(np.linalg.norm(np.array(after["baseline_xy"]) - [28, 24]))}
        assert session.simulate(db, 2, "A", "B", "seek", 3)["baseline_check"] == {"status": "beyond_end"}
        with con:
            con.execute("UPDATE frames SET record=? WHERE n=3", (record(3, False),))
        assert forecast()["baseline_check"] == {"status": "unobserved", "missing_frame": 3}


def test_resume_grabs_only_the_committed_prefix(tmp_path, video_backend, monkeypatch):
    from contextlib import contextmanager

    source = make_demo(tmp_path / "resume.avi", 32, 8, True)
    db = tmp_path / "resume.sqlite"
    session.analyze(source, db, "shapes", limit=23)
    calls = []
    original = session.video_reader

    @contextmanager
    def counted(path):
        with original(path) as cap:
            def read():
                calls.append("read")
                return cap.read()

            def grab():
                calls.append("grab")
                return cap.grab()

            yield SimpleNamespace(read=read, grab=grab, get=cap.get)

    monkeypatch.setattr(session, "video_reader", counted)
    assert session.analyze(source, db, "shapes", limit=1)["last_frame"] == 23
    assert calls == ["read"] + ["grab"] * 22 + ["read"]


@pytest.mark.parametrize("seek", ["correct", "wrong_pixels", "wrong_pts", "refused", "old_checkpoint"])
def test_indexed_resume_verifies_the_decoded_checkpoint(tmp_path, video_backend, monkeypatch, seek):
    import cv2
    from contextlib import contextmanager

    source = make_demo(tmp_path / "indexed.avi", 107, 8, True)
    partial, full = tmp_path / "partial.sqlite", tmp_path / "full.sqlite"
    original = session.video_reader
    with original(source) as cap:
        if cap.get(cv2.CAP_PROP_BACKEND) != cv2.CAP_FFMPEG:
            pytest.skip("indexed MJPEG requires the FFmpeg reader")
    session.analyze(source, full, "shapes")
    session.analyze(source, partial, "shapes", limit=102)
    if seek == "old_checkpoint":
        with closing(sqlite3.connect(partial)) as con, con:
            state = json.loads(con.execute("SELECT checkpoint FROM session").fetchone()[0])
            del state["resume_frame_sha256"]
            con.execute("UPDATE session SET checkpoint=?", (session.encode(state),))

    seeks, grabs = [], []

    @contextmanager
    def instrumented(path):
        with original(path) as cap:
            sought = False

            def position(prop, value):
                nonlocal sought
                seeks.append(value)
                sought = True
                success = cap.set(prop, value)
                return success and seek != "refused"

            def read():
                ok, image = cap.read()
                if sought and seek == "wrong_pixels" and ok:
                    image = np.zeros_like(image)
                return ok, image

            def get(prop):
                value = cap.get(prop)
                return value + 1 if sought and seek == "wrong_pts" and prop == cv2.CAP_PROP_POS_MSEC else value

            def grab():
                grabs.append(True)
                return cap.grab()

            yield SimpleNamespace(set=position, read=read, get=get, grab=grab)

    monkeypatch.setattr(session, "video_reader", instrumented)
    assert session.analyze(source, partial, "shapes")["complete"]
    assert seeks == ([] if seek == "old_checkpoint" else [101])
    assert len(grabs) == {"correct": 0, "old_checkpoint": 101}.get(seek, 102)
    assert rows(partial) == rows(full)
    with closing(sqlite3.connect(partial)) as left, closing(sqlite3.connect(full)) as right:
        assert left.execute("SELECT checkpoint FROM session").fetchone() == right.execute("SELECT checkpoint FROM session").fetchone()


def test_pausing_on_the_last_frame_commits_progress_and_finalizes_checkpoint(tmp_path, video_backend):
    path = make_demo(tmp_path / "boundary.avi", 108, 8, True)
    partial, whole = tmp_path / "partial.sqlite", tmp_path / "whole.sqlite"

    def check_batch(record, frame, total):
        if record["n"] == 107:
            assert session.session_info(partial)["last_frame"] == 107

    assert not session.analyze(path, partial, "shapes", limit=108, progress=check_batch)["complete"]
    assert session.analyze(path, partial, "shapes")["complete"]
    assert session.analyze(path, whole, "shapes")["complete"]
    assert rows(partial) == rows(whole)
    with closing(sqlite3.connect(partial)) as left, closing(sqlite3.connect(whole)) as right:
        assert left.execute("SELECT checkpoint FROM session").fetchone() == right.execute("SELECT checkpoint FROM session").fetchone()


def test_native_prefetch_keeps_pts_and_stops_at_limit(tmp_path, video_backend, monkeypatch):
    import cv2
    from contextlib import contextmanager
    from threading import Event

    source = make_demo(tmp_path / "pts.avi", 5, 8, True)
    db = tmp_path / "pts.sqlite"
    roi = [43, 25, 17, 17]
    millis = [0, 133, 110, 670, 795]
    ready = Event()
    reads = []
    original = session.video_reader

    @contextmanager
    def variable_pts(path):
        with original(path) as cap:
            def position():
                return int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1

            def read():
                ok, frame = cap.read()
                if ok:
                    n = position()
                    reads.append(n)
                    if n == 1:
                        ready.set()
                return ok, frame

            def get(prop):
                return millis[position()] if prop == cv2.CAP_PROP_POS_MSEC else cap.get(prop)

            yield SimpleNamespace(read=read, get=get, grab=cap.grab)

    def progress(record, frame, total):
        if record["n"] == 0:
            assert ready.wait(5)

    monkeypatch.setattr(session, "video_reader", variable_pts)
    assert session.analyze(source, db, "native", roi, limit=3, progress=progress)["last_frame"] == 2
    assert reads == [0, 1, 2]
    assert session.analyze(source, db, "native", roi)["complete"]
    times = [json.loads(record)["time"] for _, record in rows(db)]
    # The third PTS regresses. It advances from frame one's timestamp by 1/fps.
    assert times == pytest.approx([0, 0.133, 0.258, 0.670, 0.795])


def test_native_decoder_failure_resumes_from_last_commit(tmp_path, video_backend, monkeypatch):
    from contextlib import contextmanager

    source = make_demo(tmp_path / "interrupted.avi", 18, 8, True)
    partial, full = tmp_path / "partial.sqlite", tmp_path / "full.sqlite"
    roi = [43, 25, 17, 17]
    original = session.video_reader

    @contextmanager
    def interrupted(path):
        with original(path) as cap:
            count = 0

            def read():
                nonlocal count
                if count == 14:
                    raise OSError("injected decode failure")
                count += 1
                return cap.read()

            yield SimpleNamespace(read=read, get=cap.get, grab=cap.grab)

    with monkeypatch.context() as patch:
        patch.setattr(session, "video_reader", interrupted)
        with pytest.raises(OSError, match="injected decode failure"):
            session.analyze(source, partial, "native-longterm", roi)
    assert session.session_info(partial)["last_frame"] == 11
    assert len(rows(partial)) == 12
    assert session.analyze(source, partial, "native-longterm", roi)["complete"]
    assert session.analyze(source, full, "native-longterm", roi)["complete"]
    assert rows(partial) == rows(full)


def test_world_not_scored_when_invisible():
    world = VideoWorld(160, 120)

    def object_at(x):
        return [dict(label="block", box=[x, 10, 9, 9], score=0.9)]

    for n in range(8):
        row = world.step(n, n / 10, object_at(n + 20))
    assert row["objects"][0]["verified"] is not None
    gap = world.step(8, 0.8, [])
    assert not gap["objects"] and gap["unseen"]
    row = world.step(9, 0.9, object_at(30))
    assert row["objects"][0]["verified"] is None


def test_crossing_tracks_keep_identity_through_a_gap():
    world = VideoWorld(160, 80)

    def person(x):
        return dict(label="person", box=[x, 10, 8, 12], score=1.0)

    for n in range(6):
        row = world.step(n, n / 10, [person(20 + 6 * n), person(94 - 6 * n)])
    left, right = [o["id"] for o in row["objects"]]
    for n in (6, 7, 8):
        assert world.step(n, n / 10, [])["unseen"] == [left, right]
    # The right-moving person reappears on the right. Detections arrive in x order.
    result = world.step(9, 0.9, [person(40), person(74)])["objects"]
    assert [o["id"] for o in result] == [right, left]
    assert all(o["verified"] is None for o in result)


def test_track_can_stop_during_an_occlusion():
    world = VideoWorld(180, 80)
    for n in range(6):
        person = dict(label="person", box=[12 + 11 * n, 10, 8, 12], score=1.0)
        tracked = world.step(n, n / 10, [person])["objects"][0]
    assert tracked["next_xy"][0] > 80
    for n in (6, 7, 8):
        world.step(n, n / 10, [])
    returned = world.step(9, 0.9, [person])["objects"][0]
    assert returned["id"] == tracked["id"]
    assert returned["verified"] is None


def test_explicit_id_is_reserved_for_its_detection():
    world = VideoWorld(160, 80)
    person = dict(label="person", box=[10, 10, 8, 12], score=1.0)
    template = dict(person, box=[96, 10, 8, 12], template_id="T00001")
    row = world.step(0, 0.0, [person, template])
    assert [o["id"] for o in row["objects"]] == ["T00002", "T00001"]
    # The anonymous detection is now closest to the reserved track.
    row = world.step(1, 0.1, [dict(person, box=template["box"]), template])
    assert [o["id"] for o in row["objects"]] == ["T00003", "T00001"]


def test_playback_reads_batches_and_sees_new_commits(tmp_path, monkeypatch):
    from lingshu.world_video import gui

    db = tmp_path / "paused.sqlite"
    with closing(session.connect(db)) as writer:
        def append(n):
            with writer:
                writer.execute("INSERT INTO frames VALUES(?,?)", (n, session.encode({"n": n})))

        for n in range(50):
            append(n)
        studio = SimpleNamespace(db=db, play_db=None, play_records={})
        calls = []

        def read(db, start, count):
            calls.append(start)
            return session.get_frames(db, start, count)

        monkeypatch.setattr(gui, "get_frames", read)
        for n in range(50):
            assert gui.Studio.playback_record(studio, n) == {"n": n}
        assert calls == [0, 48]
        assert gui.Studio.playback_record(studio, 50) is None
        append(50)
        assert gui.Studio.playback_record(studio, 50) == {"n": 50}
        studio.db = None
        assert gui.Studio.playback_record(studio, 49) is None

    studio.db = db
    assert gui.Studio.playback_record(studio, 49) == {"n": 49}
    replacement = tmp_path / "replacement.sqlite"
    with closing(session.connect(replacement)) as con, con:
        con.execute("INSERT INTO frames VALUES(49,?)", (session.encode({"n": 49, "new": True}),))
    replacement.replace(db)
    assert gui.Studio.playback_record(studio, 49) == {"n": 49, "new": True}


def test_shape_boxes_follow_actual_resized_axes(monkeypatch, video_backend):
    from lingshu.world_video import perception

    frame = np.zeros((73, 401, 3), np.uint8)

    def full_frame(image, **kwargs):
        h, w = image.shape[:2]
        return dict(category="stripe|red", confidence=1.0, bbox=(0, 0, w - 1, h - 1))

    monkeypatch.setattr(perception, "perceive_scene_hex", full_frame)
    assert perception.shape_observations(frame)[0]["box"] == [0, 0, 401, 73]


def test_model_normalization_matches_float_reference(video_backend):
    import cv2
    from lingshu.world_video.perception import _DETECTOR_LUT, RegionTracker

    values = np.arange(256, dtype=np.uint8)
    frame = np.stack((values, values[::-1], np.roll(values, 32)), axis=-1).reshape(16, 16, 3)
    normalized = frame.astype(np.float32)
    normalized -= np.array([103.53, 116.28, 123.675], np.float32)
    normalized /= np.array([57.375, 57.12, 58.395], np.float32)
    np.testing.assert_array_equal(cv2.LUT(frame, _DETECTOR_LUT), normalized)
    for image in (frame, frame.astype(np.float32) + 0.25):
        normalized = image.astype(np.float32) / 255.0
        normalized -= np.array([0.485, 0.456, 0.406], np.float32)
        normalized /= np.array([0.229, 0.224, 0.225], np.float32)
        np.testing.assert_array_equal(RegionTracker._blob(image), cv2.dnn.blobFromImage(normalized))


def test_weak_edge_peak_checks_target_texture_after_restore(tmp_path, monkeypatch, video_backend):
    import cv2
    from lingshu.world_video import perception

    class FixedPeak:
        def setInput(self, blob, name):
            pass

        def forward(self, names):
            response = np.zeros((16, 16), np.float32)
            response[8, 3] = 0.34
            sizes = np.full((2, 16, 16), 0.25, np.float32)
            offsets = np.full_like(sizes, 0.5)
            return response, sizes, offsets

    (tmp_path / "vittrack.onnx").touch()
    monkeypatch.setattr(perception, "ASSETS", tmp_path)
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda buffer: FixedPeak())
    roi = [64, 64, 32, 32]
    textured = np.random.default_rng(31).integers(0, 256, (160, 160, 3), dtype=np.uint8)
    tracker = perception.RegionTracker(roi)
    tracker.observe(textured)
    checkpoint = tracker.state()
    for active in (tracker, perception.RegionTracker(roi, checkpoint)):
        assert active.observe(np.full_like(textured, 120)) == []
        assert active.box == checkpoint["box"] and active.size == checkpoint["size"]
        assert active.misses == 1
        obs, = active.observe(textured)
        assert obs["box"][0] < roi[0]
        assert 0.20 <= obs["score"] < 0.65 and active.misses == 0


def test_resume_requires_explicit_source(tmp_path, monkeypatch):
    from lingshu.world_video.__main__ import main

    db = tmp_path / "session.sqlite"
    selected = tmp_path / "selected.avi"
    calls = []
    monkeypatch.setattr(session, "session_info", lambda _: dict(mode="shapes", roi=None))
    monkeypatch.setattr(session, "analyze", lambda *args: calls.append(args))

    with pytest.raises(SystemExit) as exc:
        main(["resume", str(db)])
    assert exc.value.code == 2
    assert main(["resume", str(db), "--source", str(selected)]) == 0
    assert calls == [(selected, db, "shapes", None)]


def test_desktop_requests_source_before_opening_session(monkeypatch):
    from lingshu.world_video import gui

    prompts = iter(["session.sqlite", ""])
    monkeypatch.setattr(gui, "session_info", lambda _: {})
    monkeypatch.setattr(gui, "filedialog", SimpleNamespace(askopenfilename=lambda **_: next(prompts)))
    gui.Studio.open_db(SimpleNamespace(busy=False, session_errors=(ValueError,)))


def test_csv_export_keeps_session_text_literal(tmp_path):
    db = tmp_path / "session.sqlite"
    dest = tmp_path / "export.csv"
    obj = dict(id="T00001", label="+label", box=[-2, 0, 3, 4], score=0.8,
               next_xy=[2, 3], radius_px=1, mode="shapes", verified=None)
    frame = dict(n=0, time=0, objects=[obj], unseen=["\ttrack"])
    with closing(session.connect(db)) as con, con:
        con.execute("INSERT INTO session VALUES (1, ?, 0, '{}', 1)",
                    (session.encode({"source": str(tmp_path / "video.avi")}),))
        con.execute("INSERT INTO frames VALUES (0, ?)", (session.encode(frame),))

    session.export(db, dest)
    with dest.open(encoding="utf-8-sig", newline="") as output:
        observed, unseen = csv.DictReader(output)
    assert observed["id"] == "T00001"
    assert observed["label"] == "'+label"
    assert observed["x"] == "-2"
    assert unseen["id"] == "'\ttrack"


def test_vot_index_cache_requires_matching_digest(tmp_path, video_backend):
    script = Path(__file__).resolve().parents[1] / "tools/world_video/fetch_vot.py"
    fetch = runpy.run_path(str(script))["fetch"]
    cache = tmp_path / "index.json"
    data = b'{"sequences": []}'
    expected = hashlib.sha256(data).hexdigest()
    cache.write_bytes(data)
    assert fetch(None, cache, expected, algorithm="sha256") == data
    cache.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Cached checksum mismatch"):
        fetch(None, cache, expected, algorithm="sha256")


def test_strong_noise_discriminates_signal_and_abstains():
    from lingshu.nn.hex_hier import make_scene_dataset, perceive_scene_hex
    from lingshu.nn.noisy_shapes import estimate_noise

    imgs, labels = make_scene_dataset(32, 48, seed=741)
    rng = np.random.default_rng(22)
    correct = 0
    for im, label in zip(imgs, labels["obj"]):
        noisy = np.clip(im.astype(float) + rng.normal(0, 90, im.shape), 0, 255).astype(
            np.uint8
        )
        reading = perceive_scene_hex(noisy, cells_across=8, recover_noise=True)
        correct += int(reading is not None and reading["category"] == label)
    assert correct >= 21
    for _ in range(12):
        blank = np.clip(rng.normal(100, 70, (48, 48, 3)), 0, 255)
        assert estimate_noise(blank) >= 28
        assert perceive_scene_hex(blank, cells_across=8, recover_noise=True) is None


def test_gui_formats_video_timestamp():
    from lingshu.world_video.gui import clock_text

    assert clock_text(65.9) == "01:05"
    assert clock_text(3602) == "1:00:02"


def test_desktop_opens_demo_and_shows_analysis_panels(video_backend):
    import time
    from lingshu.world_video import gui

    if gui.tk is None:
        pytest.skip("Tk is not installed")
    try:
        root = gui.tk.Tk()
    except gui.tk.TclError:
        if sys.platform == "win32":
            raise
        pytest.skip("The desktop smoke test requires a display")
    root.withdraw()
    try:
        studio = gui.Studio(root)
        assert studio.number == 60 and studio.complete
        assert len(studio.record["objects"]) >= 2
        studio.statistics()
        assert studio.panel is not None
        studio.close_panel()
        studio.simulate_frame()
        assert studio.panel is not None
        studio.seek(61)
        assert studio.panel is None and studio.number == 61

        studio.review_button.invoke()
        deadline = time.monotonic() + 5
        while studio.review_id is None and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        assert studio.review_id is not None
        panel = studio.panel
        widgets = [panel]
        for widget in widgets:
            widgets.extend(widget.winfo_children())
        picker = next(w for w in widgets if isinstance(w, gui.ttk.Combobox))
        gaps = next(w for w in widgets if isinstance(w, gui.tk.Listbox))
        buttons = {w.cget("text"): w for w in widgets if isinstance(w, gui.tk.Button)}
        tracks = session.review_tracks(studio.db)["tracks"]
        eid, track = next((eid, t) for eid, t in tracks.items()
                          if t["peak_error"] and any(g["reappeared"] is not None for g in t["gaps"]))
        picker.set(eid)
        picker.event_generate("<<ComboboxSelected>>")
        root.update()
        assert studio.review_id == eid and gaps.size() == len(track["gaps"])
        buttons["首次观测"].invoke()
        assert studio.number == track["first_frame"]
        buttons["末次观测"].invoke()
        assert studio.number == track["last_frame"]
        studio.playbutton.invoke()
        buttons["到起点"].invoke()
        assert studio.number == track["gaps"][0]["start"] and studio.play_after is None
        buttons["到重现帧"].invoke()
        assert studio.number == track["gaps"][0]["reappeared"]
        buttons["查看最大误差帧"].invoke()
        assert studio.number == track["peak_error"]["frame"] and studio.panel is panel
        buttons["返回观察"].invoke()
        assert studio.panel is None and studio.review_id is None

        origin = (43, 25)
        cursor = SimpleNamespace(x=51, y=30)
        for label, expected in (("长时框选", None), ("遮挡核验", [43, 25, 8, 5])):
            studio.mode.set(label)
            studio.pick_roi()
            assert studio.number == 0
            studio.mapping = (0, 0, 1)
            studio.anchor = origin
            studio.end_box(cursor)
            assert studio.roi == expected
    finally:
        root.destroy()
