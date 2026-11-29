"""Public entry point and durability regressions for the optional video workbench."""

import csv
import json
import sqlite3
import subprocess
import sys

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


@pytest.mark.parametrize("mode,roi", [("target", [43, 25, 17, 17]), ("shapes", None)])
def test_paused_and_uninterrupted_are_identical(tmp_path, mode, roi, video_backend):
    path = make_demo(tmp_path / "示例.avi", 72, 8, True)
    whole = tmp_path / "whole.sqlite"
    resumed = tmp_path / "resumed.sqlite"
    a = session.analyze(path, whole, mode, roi)
    b = session.analyze(path, resumed, mode, roi, limit=53)
    assert b["last_frame"] == 52 and not b["complete"]
    assert session.analyze(path, resumed, mode, roi)["complete"]
    assert rows(whole) == rows(resumed)
    assert a["last_frame"] == 71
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
    finally:
        root.destroy()
