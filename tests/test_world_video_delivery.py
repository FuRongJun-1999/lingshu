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


@pytest.mark.parametrize("mode,roi", [("target", [43, 25, 17, 17]), ("shapes", None), ("objects", None)])
def test_paused_and_uninterrupted_are_identical(tmp_path, mode, roi, video_backend):
    path = ASSETS / "real-demo.avi" if mode == "objects" else make_demo(tmp_path / "示例.avi", 72, 8, True)
    whole = tmp_path / "whole.sqlite"
    resumed = tmp_path / "resumed.sqlite"
    a = session.analyze(path, whole, mode, roi)
    b = session.analyze(path, resumed, mode, roi, limit=53)
    assert b["last_frame"] == 52 and not b["complete"]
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


def test_target_session_pins_tracker_and_preserves_pre_selector_sessions(tmp_path, video_backend):
    video = make_demo(tmp_path / "target.avi", 27, 8, True)
    roi = [43, 25, 17, 17]
    for engine in ("vittrack", "nanotrack-v3"):
        uninterrupted = tmp_path / f"{engine}-full.sqlite"
        partial = tmp_path / f"{engine}-resume.sqlite"
        assert session.analyze(video, uninterrupted, "target", roi, tracker=engine)["tracker"] == engine
        session.analyze(video, partial, "target", roi, tracker=engine, limit=12)
        if engine == "vittrack":
            with closing(sqlite3.connect(partial)) as con, con:
                meta = json.loads(con.execute("select info from session").fetchone()[0])
                del meta["tracker"]
                con.execute("update session set info=?", (json.dumps(meta),))
        other = "vittrack" if engine == "nanotrack-v3" else "nanotrack-v3"
        with pytest.raises(ValueError, match="跟踪器"):
            session.analyze(video, partial, "target", roi, tracker=other)
        assert session.session_info(partial)["last_frame"] == 11
        assert session.analyze(video, partial, "target", roi)["complete"]
        assert rows(partial) == rows(uninterrupted)


def test_missing_nanotrack_weights_explain_setup(tmp_path, video_backend, monkeypatch):
    from lingshu.world_video import nano_tracker

    monkeypatch.setattr(nano_tracker, "ASSETS", tmp_path)
    with pytest.raises(FileNotFoundError, match="prepare_assets"):
        nano_tracker.NanoTracker([0, 0, 16, 16])


def test_nanotrack_restores_after_missing_frames(tmp_path, video_backend):
    from lingshu.world_video.nano_tracker import NanoTracker

    video = make_demo(tmp_path / "clip.avi", 8, 8, True)
    with session.video_reader(video) as cap:
        frames = [cap.read()[1] for _ in range(8)]
    tracker = NanoTracker([43, 25, 17, 17])
    for frame in frames[:4]:
        tracker.observe(frame)
    blank = np.zeros_like(frames[0])
    for _ in range(3):
        assert tracker.observe(blank) == []
    assert tracker.state()["misses"] == 3
    restored = NanoTracker(tracker.roi, json.loads(session.encode(tracker.state())))
    for frame in [blank, *frames[4:]]:
        assert restored.observe(frame) == tracker.observe(frame)
    assert tracker.state() == restored.state()


def test_paired_forecasts_use_the_same_issued_transition(tmp_path):
    tool = Path(__file__).resolve().parents[1] / "tools/world_video/acceptance.py"
    compare = runpy.run_path(str(tool))["compare_tracking"]
    truth = tmp_path / "labels.txt"
    np.savetxt(truth, [[2 * n, 0, 4, 4] for n in range(6)], fmt="%d", delimiter=",")
    baseline, candidate = tmp_path / "a.sqlite", tmp_path / "b.sqlite"
    info = dict(sha256="source", mode="target", roi=[0, 0, 4, 4])
    for db, positions in [(baseline, [0, 2, 4, None, None, 10]), (candidate, [0, 22, None, 6, None, None])]:
        with closing(session.connect(db)) as con, con:
            con.execute("INSERT INTO session VALUES(1,?,5,'{}',1)", (session.encode(info),))
            for n, x in enumerate(positions):
                objects = [] if x is None else [dict(id="T00001", box=[x, 0, 4, 4], next_xy=[x + 4, 2])]
                con.execute("INSERT INTO frames VALUES(?,?)", (n, session.encode(dict(objects=objects))))
    report = compare(truth, baseline, candidate)
    assert report["coverage"] == dict(both=2, hit_hit=1, hit_off=1, baseline_only=1, candidate_only=1, neither=1)
    assert report["baseline"]["by_group"]["both"]["mean_error"] == 0
    assert report["candidate"]["by_group"]["both"]["mean_error"] == 10
    assert report["candidate"]["by_group"]["candidate_only"]["verified"] == 1
    with closing(session.connect(candidate)) as con, con:
        con.execute("UPDATE session SET info=?", (session.encode(dict(info, sha256="different")),))
    with pytest.raises(ValueError, match="same source"):
        compare(truth, baseline, candidate)


def test_mask_scoring_preserves_mask_offsets_and_absent_frames(tmp_path):
    tool = Path(__file__).resolve().parents[1] / "tools/world_video/score_masks.py"
    score = runpy.run_path(str(tool))["score_masks"]
    truth = tmp_path / "truth.mask"
    truth.write_text("m4,3,2,2,0,4\nm4,3,3,2,1,2,1,1,1\nm0,0,0,0,0\nm4,3,2,2,0,4\n")
    db = tmp_path / "target.sqlite"
    meta = dict(sha256="mask-video", mode="target", roi=[4, 3, 2, 2])
    with closing(session.connect(db)) as con, con:
        con.execute("INSERT INTO session VALUES(1,?,3,'{}',1)", (session.encode(meta),))
        for n, box in enumerate(([4, 3, 2, 2], [4, 3, 4, 2], [4, 3, 2, 2], None)):
            objects = [dict(id="T00001", box=box)] if box else []
            con.execute("INSERT INTO frames VALUES(?,?)", (n, session.encode(dict(objects=objects))))
    report = score(truth, db)
    assert (report["visible"], report["observed"], report["absent"], report["false_positives"]) == (2, 1, 1, 1)
    assert (report["box_hits"], report["mask_hits"]) == (1, 0)
    truth.write_text("m4,3,2,2,0,5\n")
    with pytest.raises(ValueError, match="mask runs"):
        score(truth, db)


def desktop_root():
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
    return root


def test_desktop_runs_selected_tracker_and_reopens_its_session(tmp_path, video_backend, monkeypatch):
    import time
    from lingshu.world_video import gui

    root = desktop_root()
    video = make_demo(tmp_path / "target.avi", 16, 8, True)
    db = tmp_path / "selected.sqlite"
    try:
        studio = gui.Studio(root, demo=tmp_path / "unused.avi")
        root.attributes("-alpha", 0)
        root.deiconify()
        root.update()
        studio.load_source(video, "target")
        studio.tracker_menu.set("NanoTrack V3")
        root.update_idletasks()
        ox, oy, scale = studio.mapping
        for event, x, y in [("<ButtonPress-1>", 43, 25), ("<B1-Motion>", 60, 42), ("<ButtonRelease-1>", 60, 42)]:
            studio.canvas.event_generate(event, x=round(ox + x * scale), y=round(oy + y * scale))
        assert studio.roi == [43, 25, 17, 17]
        monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **kw: str(db))
        studio.runbutton.invoke()
        deadline = time.monotonic() + 30
        while studio.busy and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        assert studio.complete and session.session_info(db)["tracker"] == "nanotrack-v3"
        selected = iter((str(db), str(video)))
        monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **kw: next(selected))
        studio.open_db()
        assert studio.tracker_menu.get() == "NanoTrack V3"
        assert str(studio.tracker_menu.cget("state")) == "disabled"
        unknown = tmp_path / "unknown.sqlite"
        with closing(session.connect(unknown)) as con, con:
            settings = dict(session.session_info(db), tracker="unknown")
            con.execute("INSERT INTO session VALUES(1,?,15,'{}',1)", (session.encode(settings),))
        selected = iter((str(unknown), str(video)))
        errors = []
        monkeypatch.setattr(studio, "fail", errors.append)
        studio.open_db()
        assert errors and "未知" in str(errors[0])
        assert studio.db == db and studio.tracker_menu.get() == "NanoTrack V3"
    finally:
        root.destroy()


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
    window = object()

    def select_file(**options):
        assert options["parent"] is window
        return next(prompts)

    monkeypatch.setattr(gui, "session_info", lambda _: {})
    monkeypatch.setattr(gui, "filedialog", SimpleNamespace(askopenfilename=select_file))
    gui.Studio.open_db(SimpleNamespace(root=window, busy=False, session_errors=(ValueError,)))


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

    root = desktop_root()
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
    finally:
        root.destroy()


def test_embedded_desktop_owns_images_variables_and_timers(video_backend):
    from lingshu.world_video import gui

    host = desktop_root()
    try:
        window = desktop_root()
        try:
            studio = gui.Studio(window)
            assert window.getvar(str(studio.mode)) == "常见物体"
            assert studio.photo.tk is window.tk
            assert studio.icons["folder-open"].tk is window.tk
            studio.playbutton.invoke()
            reader = studio.play_reader
            assert reader.isOpened()
            timers = (studio.poll_after, studio.play_after)
            assert set(timers) <= set(window.tk.call("after", "info"))
        finally:
            window.destroy()
        assert set(timers).isdisjoint(window.tk.call("after", "info"))
        assert not reader.isOpened()
        host.update()
    finally:
        host.destroy()
