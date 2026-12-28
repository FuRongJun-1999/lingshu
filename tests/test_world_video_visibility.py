"""Causal HexTrack visibility decisions, checkpoints and the world session boundary."""

import base64
import hashlib
import json
import runpy
from pathlib import Path
import sqlite3
from contextlib import closing

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from lingshu.world_video import session
from lingshu.world_video.__main__ import main
from lingshu.world_video.hextrack import LiteTracker, PRE_RELEASE_63
from lingshu.world_video.hextrack._visibility import Visibility


BOX = [0, 0, 48, 48]
SCENES = Path(__file__).resolve().parents[1] / "bench" / "bench_hextrack_visibility.py"


def _patch(seed):
    samples = np.random.default_rng(seed).integers(20, 200, (8, 8, 3), dtype=np.uint8)
    return cv2.resize(samples, (48, 48), interpolation=cv2.INTER_NEAREST)


def test_brightness_and_partial_coverage_are_not_replacements():
    original = _patch(16)
    other = np.zeros_like(original)
    gate = Visibility(original, BOX)
    good = np.ones((5, 10), dtype=np.float32)
    assert gate.check(other, BOX, BOX, .99, good) is None  # no lock yet
    for _ in range(5):
        assert gate.check(original + 25, BOX, BOX, .96, good) is None
    assert gate.check(other, BOX, BOX, .99, good)["reason"] == "texture_change"
    gate = Visibility.restore(json.loads(json.dumps(gate.state(7))), 7)
    assert gate.check(other, BOX, BOX, .99, good)["held_frames"] == 2
    assert gate.check(original, BOX, BOX, .96, good) is None
    partial = original.copy()
    partial[:, :12] = 0
    assert gate.check(partial, BOX, BOX, .96, good) is None
    assert gate.check(other, BOX, [0, 0, 30, 48], .99, good) is None


def test_borderline_texture_alone_does_not_trigger_a_rejection(monkeypatch):
    from lingshu.world_video.hextrack import _visibility
    original = _patch(16)
    gate = Visibility(original, BOX)
    good = np.ones((5, 10))
    for _ in range(4):
        gate.check(original, BOX, BOX, .95, good)
    monkeypatch.setattr(_visibility, "_similarity", lambda *_: .26)
    assert gate.check(_patch(803), BOX, BOX, .95, good) is None


def test_texture_lock_expires_and_does_not_veto_a_flat_or_tiny_target():
    a, b = _patch(9), _patch(5)
    good = np.ones((5, 10))
    gate = Visibility(a, BOX)
    for _ in range(4):
        gate.check(a, BOX, BOX, .95, good)
    for _ in range(23):
        gate.absent()
    assert gate.check(b, BOX, BOX, .98, good)["held_frames"] == 24
    assert gate.check(b, BOX, BOX, .98, good) is None
    assert Visibility(a, [1, 2, 5, 5]).reference is None
    assert Visibility(np.zeros_like(a), BOX).reference is None


def test_weak_score_requires_corroboration_and_drift_must_be_current():
    frame = np.zeros((48, 48, 3), dtype="u1")
    gate = Visibility(frame, BOX)
    rows = np.ones((5, 10), dtype="f4")

    def check(score):
        return gate.check(frame, BOX, BOX, score, rows)

    assert check(.01) is None
    rows[-1, [0, 1, 2, 6, 8]] = [.04, .07, .2, .06, .4]
    assert check(.1) is None
    rows[1:] = rows[-1].copy()
    assert check(.8) is None
    assert check(.1)["reason"] == "weak_identity"
    rows[:, [6, 7, 8]] = [.15, .15, .94]
    rows[:2, 7] = .8
    assert check(.5) is None
    rows[0, 7] = .15
    assert check(.5)["reason"] == "anchor_drift"
    assert check(.9) is None
    rows[:, 7] = .15
    rows[-1, 7] = .9
    assert check(.5) is None


@pytest.mark.parametrize("mutation", ["sha", "step", "bad_counter", "descriptor", "length", "empty"])
def test_checkpoint_rejects_corruption_even_when_rehashed(mutation):
    state = Visibility(_patch(78), BOX).state(5)
    raw = bytearray(base64.b64decode(state["data"]))
    if mutation == "bad_counter":
        raw[1] = 1
    if mutation == "descriptor":
        raw[-1] = 128
    if mutation == "length":
        raw += bytes(64)
    state["data"] = base64.b64encode(raw).decode("ascii")
    state["sha"] = "wrong" if mutation == "sha" else hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        Visibility.restore(None if mutation == "empty" else state, 6 if mutation == "step" else 5)


def _records(db):
    with closing(sqlite3.connect(db)) as con:
        return con.execute("SELECT record FROM frames ORDER BY n").fetchall()


def test_65_cli_pins_single_target_and_resumes_while_withheld(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    from lingshu.world_video.hextrack import RELEASES

    benchmark = runpy.run_path(str(SCENES))
    frames, truth = zip(*benchmark["scene"](6301, "substitute"))
    video = tmp_path / "one.avi"
    benchmark["write_pair"](video, frames)
    paused, direct = tmp_path / "paused.sqlite", tmp_path / "direct.sqlite"
    roi, = truth[0]
    args = ["analyze", str(video), str(paused), "--mode", "hex65-lite", "--roi", *map(str, roi)]
    assert main([*args, "--roi", "4", "5", "16", "16"]) == 1
    assert "仅支持单目标" in capsys.readouterr().err
    assert not paused.exists()
    assert main([*args, "--limit", "11"]) == 0
    assert session.session_info(paused)["mode"] == "hex65-lite"
    assert session.get_frame(paused, 0)["objects"][0]["tracker_backend"] == RELEASES["hex65-lite"][0]
    filtered = session.get_frame(paused, 10)
    assert filtered["withheld"][0]["suppressed"] == "T00001"
    assert not filtered["objects"] and not filtered["latent"]["T00001"]["observed"]
    with pytest.raises(ValueError, match="会话"):
        session.analyze(video, paused, "hex64-lite", roi, limit=1)
    assert main(["resume", str(paused), "--source", str(video)]) == 0
    session.analyze(video, direct, "hex65-lite", [roi])
    assert _records(paused) == _records(direct)


def test_65_desktop_refuses_extra_box_without_clearing_current_session():
    from types import SimpleNamespace
    from lingshu.world_video import gui

    messages = []
    studio = SimpleNamespace(
        anchor=(10, 10), mapping=(0, 0, 1), frame=_patch(41),
        mode=SimpleNamespace(get=lambda: "找回6.5"), roi=BOX.copy(), db="existing",
        status=SimpleNamespace(set=messages.append), paint=lambda: None,
    )
    gui.Studio.end_box(studio, SimpleNamespace(x=25, y=24, state=1))
    assert "仅支持单目标" in messages[-1]
    assert studio.roi == BOX and studio.db == "existing"


def test_real_cpu_policy_resume_during_substitution_and_parallel_parity(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    benchmark = runpy.run_path(str(SCENES))

    frames, truth = zip(*benchmark["scene"](6301, "pair"))
    video = tmp_path / "two.avi"
    benchmark["write_pair"](video, frames)
    roi = truth[0]
    paused = tmp_path / "resume.sqlite"
    direct = tmp_path / "direct.sqlite"
    args = ["analyze", str(video), str(paused), "--mode", "hex64-lite", "--limit", "11"]
    for rect in roi:
        args.extend(["--roi", *map(str, rect)])
    assert main(args) == 0
    first = session.get_frame(paused, 0)
    assert [o["box"] for o in first["objects"]] == roi
    assert "withheld" not in first
    filtered = session.get_frame(paused, 10)
    assert filtered["withheld"][0]["reason"] == "texture_change"
    assert filtered["withheld"][0]["suppressed"] == "T00001"
    assert filtered["latent"]["T00001"]["observed"] is False
    assert [o["id"] for o in filtered["objects"]] == ["T00002"]
    with pytest.raises(ValueError, match="会话"):
        session.analyze(video, paused, "hex63-lite", roi, limit=1)
    with closing(sqlite3.connect(paused)) as con:
        saved = json.loads(con.execute("SELECT checkpoint FROM session").fetchone()[0])
    a, b = saved["regions"]
    with pytest.raises(ValueError, match="visibility"):
        LiteTracker(roi[0], "hex64-lite", dict(a, visibility=b["visibility"]))
    assert main(["resume", str(paused), "--source", str(video)]) == 0
    assert session.summary(paused)["withheld"]["texture_change"] >= 1
    records = _records(paused)
    reappeared = next(o for (row,) in records[11:] for o in json.loads(row)["objects"]
                      if o["id"] == "T00001")
    assert reappeared["verified"] is None
    # Same inputs, one worker. Per-target state may not depend on execution order.
    pool = session.ThreadPoolExecutor
    monkeypatch.setattr(session, "ThreadPoolExecutor", lambda **kw: pool(max_workers=1))
    session.analyze(video, direct, "hex64-lite", roi)
    assert _records(direct) == records


def test_64_reuses_63_search_but_not_its_checkpoint():
    pytest.importorskip("onnxruntime")
    scene = runpy.run_path(str(SCENES))["scene"]

    seq = iter(scene(6301, "substitute"))
    first, (roi,) = next(seq)
    old, new = (LiteTracker(roi, mode) for mode in ("hex63-lite", "hex64-lite"))
    for tracker in (old, new):
        tracker.observe(first)
    for frame, _ in seq:
        left, right = old.observe(frame), new.observe(frame)
        candidate = right[0] if right else new.rejection
        assert bool(left) == (candidate is not None)
        if candidate:
            assert candidate["box"] == left[0]["box"] and candidate["score"] == left[0]["score"]
    assert new.state()["state"] == old.state()["state"]
    for bad in (old.state(), dict(new.state(), weights=PRE_RELEASE_63), dict(new.state(), visibility=None)):
        with pytest.raises(ValueError):
            LiteTracker(roi, "hex64-lite", bad)


def test_conflict_cannot_build_a_texture_lock():
    original = _patch(30)
    gate = Visibility(original, BOX)
    for _ in range(4):
        gate.check(original, BOX, BOX, .99, np.ones((5, 10)))
    gate.discard_conflict()
    assert gate.streak == gate.held == 0
    assert gate.check(_patch(50), BOX, BOX, .99, np.ones((5, 10))) is None


def test_vot_window_breaks_on_missing_and_counts_stable_only_once():
    score = runpy.run_path(str(SCENES.with_name("bench_hextrack_vot.py")))["Score"]()
    correct = {"box": [0, 0, 24, 48]}  # IoU exactly 0.5
    for _ in range(30):
        score.update(None, correct)
    for _ in range(4):
        score.update(BOX, correct)
    score.update(None, None)
    score.update(BOX, correct)
    for _ in range(30):
        score.update(None, None)
    for _ in range(31):
        score.update(BOX, correct)
    score.update(BOX, {"box": [48, 0, 48, 48]})
    for _ in range(30):
        score.update(None, None)
    assert score.counts == dict(visible=37, hits=36, wrong=1, missing=91, false_boxes=30,
                                long_gaps=2, recovered=2, stable=1, window_hits=34)


def test_workbench_reports_reasons_without_requiring_a_display():
    from types import SimpleNamespace
    from lingshu.world_video.gui import Studio, _withheld_text

    assert _withheld_text({"objects": []}) == ""
    message = _withheld_text({"withheld": [{"reason": "texture_change", "suppressed": "T00002"},
                                           {"reason": "weak_identity", "suppressed": "T00003"}]})
    assert "纹理突变" in message and "T00002" in message and "2 个目标" in message
    assert "尚未确认原目标" in _withheld_text(
        {"withheld": [{"reason": "unverified_identity", "suppressed": "T00001"}]}
    )
    messages = []
    obj = dict(id="T00001", mode="hold", next_xy=[32, 32], radius_px=12,
               relocalization=dict(reason="confirmed_identity", similarity=.91))
    studio = SimpleNamespace(
        record={"objects": [obj]}, mapping=None, canvas=SimpleNamespace(delete=lambda _: None),
        objects=SimpleNamespace(selection=lambda: ["T00001"]), details=SimpleNamespace(set=messages.append),
    )
    Studio.inspect(studio)
    assert "重新捕获" in messages[-1] and "0.91" in messages[-1]


def test_ambiguous_peaks_and_missing_texture_cannot_locate_a_target():
    target = _patch(12)
    gate = Visibility(target, BOX)
    frame = np.zeros((192, 192, 3), dtype=np.uint8)
    assert gate.locate_near(frame, BOX, [96, 96], expand=True) is None
    frame[72:120, 12:60] = target
    box, best, runner = gate.locate_near(frame, BOX, [96, 96], expand=True)
    assert box == [12, 72, 48, 48] and best == 1 and runner < .8
    frame[72:120, 132:180] = target
    assert gate.locate_near(frame, BOX, [96, 96], expand=True) is None


def test_duplicate_candidates_need_distinct_pixel_evidence():
    from types import SimpleNamespace
    from lingshu.world_video.target_conflicts import separate_targets

    frame = np.zeros((192, 192, 3), dtype=np.uint8)
    frame[72:120, 72:120] = _patch(5)
    collision = [72, 72, 48, 48]
    trackers = {}
    readings = []
    for i, seed in enumerate([5, 12, 12]):
        key = f"T{i+1:05d}"
        gate = Visibility(_patch(seed), BOX)
        gate.check(frame, BOX, collision, .9, np.ones((5, 10)))
        trackers[key] = SimpleNamespace(roi=[60*i, 0, 48, 48], visibility=gate, version="test")
        readings.append(dict(template_id=key, score=.9, box=collision))

    kept, rejected = separate_targets(frame, readings, {}, 5, trackers)
    assert kept == readings[:1]
    assert [r["reason"] for r in rejected] == ["duplicate_texture"] * 2
    frame[72:120, 12:60] = _patch(12)
    # Two candidates want the very same new location. Neither may claim it.
    assert separate_targets(frame, readings[::-1], {}, 5, trackers) == (kept, rejected)
    trackers.pop("T00003")
    fixed, receipts = separate_targets(frame, readings[:2], {}, 5, trackers)
    assert receipts == [] and fixed[1]["box"] == [12, 72, 48, 48]
    assert fixed[1]["relocalization"]["original_box"] == collision
    assert readings[1]["box"] == collision
    trackers["T00002"].roi = BOX
    assert separate_targets(frame, readings[:2], {}, 5, trackers) == (readings[:2], [])
