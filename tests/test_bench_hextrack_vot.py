"""The long-gap comparison must measure independent, uninterrupted searches."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("cv2")
pytest.importorskip("numpy")

_path = Path(__file__).resolve().parents[1] / "bench" / "bench_hextrack_vot.py"
_spec = importlib.util.spec_from_file_location("bench_hextrack_vot", _path)
vot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vot)

BOX = [0, 0, 24, 24]
MODES = ("hex64-lite", "hex65-lite")


def test_independent_predictions_and_event_numbers(monkeypatch):
    truth = [BOX] + [None] * 30 + [BOX] * 7
    history = {}

    class Tracker:
        def __init__(self, roi, mode):
            assert roi == BOX
            self.calls = history[mode] = []
            self.mode = mode

        def observe(self, frame):
            self.calls.append(frame)
            if self.mode == "hex64-lite" or frame >= 34:
                return [dict(box=BOX, score=.8)]
            return []

    monkeypatch.setattr(vot, "LiteTracker", Tracker)
    monkeypatch.setattr(vot, "labels", lambda *_: (BOX, truth))
    monkeypatch.setattr(vot, "frames", lambda *_: range(1, len(truth) + 1))
    result = vot.run(None, {"name": "sample"}, MODES)
    assert result["paired"] == dict(added=0, removed=32, shared=5, changed=0)
    for mode in MODES:
        assert history[mode] == list(range(1, 39))
        assert result["timing"][mode]["frames"] == 37
    assert result["events"]["hex64-lite"][0]["false_boxes"] == 30
    assert result["events"]["hex65-lite"] == [
        dict(return_frame=32, gap=30, false_boxes=0, window_frames=7,
             hits=5, first_hit=34, stable_at=38)
    ]
    with pytest.raises(ValueError, match="Shared search"):
        vot.run(None, {}, MODES, shared_search=True)


def test_short_and_trailing_gaps_excluded_and_streak_cannot_extend_beyond_window():
    score = vot.Score()
    for gap, misses, hits in [(29, 0, 5), (30, 26, 5), (40, 0, 0)]:
        for _ in range(gap):
            score.update(None, None)
        for _ in range(misses):
            score.update(BOX, None)
        for _ in range(hits):
            score.update(BOX, {"box": BOX})
    assert score.counts["long_gaps"] == score.counts["recovered"] == 1
    assert score.counts["stable"] == 0
    assert score.events == [
        dict(return_frame=66, gap=30, false_boxes=0, window_frames=30,
             hits=4, first_hit=92, stable_at=None)
    ]
