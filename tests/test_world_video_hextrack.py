"""Compatibility and end-to-end coverage for both compact CPU trackers."""
import json
import sqlite3
from contextlib import closing

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")

from lingshu.world_video import session
from lingshu.world_video.__main__ import main
from lingshu.world_video.hextrack import PRE_RELEASE_63, RELEASES, _codec, _readout
from lingshu.world_video.perception import ASSETS

VIDEO = ASSETS / "demo.avi"
ROI = [216, 126, 48, 48]


def records(db):
    with closing(sqlite3.connect(db)) as con:
        return list(con.execute("SELECT n,record FROM frames ORDER BY n"))


def rewrite_checkpoint(path, mutate):
    with closing(sqlite3.connect(path)) as con, con:
        info, state = con.execute("SELECT info,checkpoint FROM session").fetchone()
        info, state = json.loads(info), json.loads(state)
        mutate(info, state)
        con.execute(
            "UPDATE session SET info=?,checkpoint=?",
            (session.encode(info), session.encode(state)),
        )


@pytest.mark.parametrize("mode", ["hex63-lite", "hex62-lite"])
def test_lite_resume_is_exact_and_version_pinned(tmp_path, mode):
    direct, paused = tmp_path / "direct.db", tmp_path / "partial.db"
    assert session.minimum_roi_side(mode) == 5
    session.analyze(VIDEO, direct, mode, ROI, limit=9)
    session.analyze(VIDEO, paused, mode, ROI, limit=4)
    prefix = records(paused)
    other = "hex62-lite" if mode == "hex63-lite" else "hex63-lite"
    with pytest.raises(ValueError, match="会话"):
        session.analyze(VIDEO, paused, other, ROI, limit=1)
    assert records(paused) == prefix
    session.analyze(VIDEO, paused, mode, ROI, limit=5)
    assert records(paused) == records(direct)
    assert session.get_frame(paused, 0)["objects"][0]["tracker_backend"] == RELEASES[mode][0]


def test_cli_chooses_63_for_an_explicit_roi(tmp_path):
    db = tmp_path / "lite.db"
    assert main(["analyze", str(VIDEO), str(db), "--limit", "3", "--roi", *map(str, ROI)]) == 0
    assert session.session_info(db)["mode"] == "hex63-lite"

    def legacy(info, state):
        info["mode"] = "hex62-lite"
        state["region"]["weights"] = PRE_RELEASE_63

    rewrite_checkpoint(db, legacy)
    assert session.session_info(db)["mode"] == "hex63-lite"
    session.analyze(VIDEO, db, "hex63-lite", ROI, limit=1)
    assert session.get_frame(db, 3)["objects"][0]["tracker_backend"] == RELEASES["hex63-lite"][0]


def test_lite_keeps_target_memories_separate(tmp_path):
    db = tmp_path / "multi.db"
    boxes = [ROI, [24, 32, 28, 25]]
    session.analyze(VIDEO, db, "hex63-lite", boxes, limit=3)
    objects = session.get_frame(db, 0)["objects"]
    assert [(o["id"], o["box"]) for o in objects] == [("T00001", ROI), ("T00002", boxes[1])]
    session.analyze(VIDEO, db, "hex63-lite", boxes, limit=2)
    assert session.session_info(db)["last_frame"] == 4

    def corrupt(info, state):
        state["regions"][1]["weights"] = "bad"

    rewrite_checkpoint(db, corrupt)
    with pytest.raises(ValueError, match="权重"):
        session.analyze(VIDEO, db, "hex63-lite", boxes, limit=1)
    assert len(records(db)) == 5


@pytest.mark.parametrize("roi", [[-1, 0, 5, 5], [0.5, 0, 5, 5], [0, 0, 4, 5], [478, 0, 6, 6]])
def test_lite_rejects_invalid_roi_before_recording(tmp_path, roi):
    with pytest.raises(ValueError, match="整数框"):
        session.analyze(VIDEO, tmp_path / "bad.db", "hex63-lite", roi, limit=1)


def test_tampered_graph_is_rejected_before_decoding(tmp_path, monkeypatch):
    expected = _codec.manifest()["model_blob"]
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/graphs.htu").write_bytes(b"truncated")
    monkeypatch.setattr(_codec, "HERE", tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        _codec.read_blob("graphs.htu", expected)


def test_readout_preserves_proposal_and_falls_back_on_nonfinite_features():
    # The policy owns this box and uses it to seed the next frame.
    proposal = np.array(ROI, dtype=np.float32)
    features, _, _, _ = _readout.params()
    box, score = _readout.correct(features.copy(), proposal, 0.75)
    assert np.isfinite(box).all() and min(box[2:]) > 0
    assert 0 <= score <= 1
    np.testing.assert_array_equal(proposal, ROI)

    invalid = np.full_like(features, np.nan)
    box, score = _readout.correct(invalid, proposal, 0.75)
    np.testing.assert_array_equal(box, ROI)
    assert score == 0.75
