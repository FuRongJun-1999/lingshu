"""Fixed ROI collisions must not turn into an identity swap or a fake observation."""

import copy
import json
from itertools import permutations

import pytest

from lingshu.world_video.engine import VideoWorld
from lingshu.world_video.target_conflicts import resolve_conflicts


def _reading(n, x, score=0.95):
    return dict(template_id=f"T{n:05d}", label="target", score=score, box=[x, 20, 20, 20])


def _scene(*paths):
    tracks = {
        f"T{i:05d}": {
            "path": [[n, x + 10, 30, n / 25] for n, x in enumerate(xs)],
            "box": [xs[-1], 20, 20, 20],
        }
        for i, xs in enumerate(paths, 1)
    }
    return tracks, [[xs[0], 20, 20, 20] for xs in paths]


def test_jump_receipt_is_reproducible_and_uses_template_id_not_detection_order():
    tracks, boxes = _scene([10, 12, 14], [11, 12, 13], [95, 92, 89])
    # The second template has no observation. Its seed overlaps the first one.
    inputs = [_reading(3, 17, 0.52), _reading(1, 16)]
    before = copy.deepcopy((inputs, tracks, boxes))
    kept, decisions = resolve_conflicts(inputs, tracks, 3, boxes)
    assert (inputs, tracks, boxes) == before
    assert kept == [inputs[1]]
    assert resolve_conflicts(inputs[::-1], tracks, 3, boxes) == (kept, decisions)
    assert json.loads(json.dumps(decisions, allow_nan=False)) == decisions
    decision, = decisions
    assert decision["suppressed"] == "T00003"
    assert decision["kept"] == "T00001"
    assert decision["iou"] == pytest.approx(19 / 21)
    assert decision["suppressed_evidence"]["prediction_error"] == pytest.approx(69 / 20)
    assert decision["kept_evidence"]["prediction_error"] == pytest.approx(0)
    assert decision["suppressed_evidence"]["score"] == 0.52


@pytest.mark.parametrize("target,path", [
    (10, [190, 130, 70]),  # genuine high-speed crossing at x=10
    (10, [70, 20, 10]),    # an abrupt change of speed before overlap
    (10, [86, 50, 14]),    # close but moving quickly
    (10, [10, 10, 10]),    # coincident initial targets
    (80, [40, 80, 120]),   # a reversal at unchanged speed
])
def test_overlapping_readings_alone_cannot_suppress_a_target(target, path):
    tracks, boxes = _scene([target] * 3, path)
    inputs = [_reading(1, target), _reading(2, target, 0.3)]
    assert resolve_conflicts(inputs, tracks, 3, boxes) == (inputs, [])


@pytest.mark.parametrize("change", [
    "missing", "few", "gap", "stale", "overlapping_seeds", "unsteady",
    "close_scores", "weak", "partial", "duplicate_id", "no_score", "nan", "scale",
])
def test_no_rejection_with_ambiguous_or_insufficient_evidence(change):
    tracks, boxes = _scene([10, 10, 10], [90, 90, 90])
    inputs = [_reading(1, 10), _reading(2, 10, 0.55)]
    track = tracks["T00002"]
    if change == "missing":
        tracks.pop("T00001")
    elif change == "few":
        track["path"].pop(0)
    elif change == "gap":
        track["path"][1][0] = 2
    elif change == "stale":
        for p in track["path"]:
            p[0] -= 1
    elif change == "overlapping_seeds":
        boxes[1][0] = 28
    elif change == "unsteady":
        track["path"][1][1] += 15
    elif change == "close_scores":
        inputs[1]["score"] = 0.85
    elif change == "weak":
        inputs[0]["score"], inputs[1]["score"] = 0.5, 0.2
    elif change == "partial":
        inputs[1]["box"][0] += 3
    elif change == "duplicate_id":
        inputs.append(_reading(1, 11))
    elif change == "no_score":
        del inputs[1]["score"]
    elif change == "nan":
        inputs[1]["score"] = float("nan")
    elif change == "scale":
        track["box"][2:] = [50, 50]
    assert resolve_conflicts(inputs, tracks, 3, boxes) == (inputs, [])


def test_independent_conflicts_and_multiple_jumpers_ignore_input_order():
    tracks, boxes = _scene(*([x] * 3 for x in [10, 90, 200, 300, 400]))
    inputs = [_reading(1, 10), _reading(2, 10, 0.5), _reading(3, 200),
              _reading(4, 200, 0.4), _reading(5, 10, 0.3)]
    _, expected = resolve_conflicts(inputs, tracks, 3, boxes)
    assert [(x["suppressed"], x["kept"]) for x in expected] == [
        ("T00002", "T00001"), ("T00004", "T00003"), ("T00005", "T00001"),
    ]
    for ordering in permutations(inputs):
        kept, decisions = resolve_conflicts(list(ordering), tracks, 3, boxes)
        assert decisions == expected
        assert kept == [r for r in ordering if r in [inputs[0], inputs[2]]]


def test_two_plausible_peers_or_no_plausible_peer_cannot_win_by_id():
    tracks, boxes = _scene([90, 90, 90], [10, 10, 10], [190, 130, 70])
    inputs = [_reading(1, 10, 0.45), _reading(2, 10), _reading(3, 10)]
    assert resolve_conflicts(inputs, tracks, 3, boxes) == (inputs, [])
    jumps = [_reading(1, 140, 0.35), _reading(2, 140)]
    assert resolve_conflicts(jumps, tracks, 3, boxes) == (jumps, [])


def test_world_resume_keeps_a_short_duplicate_gap_unobserved_then_reacquires():
    world = VideoWorld(200, 100)
    real = [_reading(1, 10), _reading(2, 110)]
    boxes = [r["box"] for r in real]
    for i in range(3):
        world.step(i, i / 25, real)
    duplicate = [real[0], _reading(2, 10, 0.4)]
    for i in (3, 4):
        kept, decisions = resolve_conflicts(duplicate, world.tracks, i, boxes)
        assert decisions[0]["suppressed_evidence"]["gap"] == i - 2
        frame = world.step(i, i / 25, kept)
        assert frame["unseen"] == ["T00002"]
        assert frame["latent"]["T00002"]["observed"] is False
        world = VideoWorld(200, 100, state=json.loads(json.dumps(world.state())))
    kept, decisions = resolve_conflicts(real, world.tracks, 5, boxes)
    assert kept == real and decisions == []
    recovered = world.step(5, 0.2, kept)["objects"][1]
    assert recovered["id"] == "T00002"
    assert recovered["verified"] is None


def test_distance_prefilter_keeps_exact_threshold_and_skips_far_iou(monkeypatch):
    from lingshu.world_video import engine

    world = VideoWorld(640, 480)
    boxes = [[0, 0, 20, 20], [30, 0, 20, 20], [12, 10, 20, 20], [400, 0, 5, 10]]
    observations = [{"id": str(i), "box": b, "depth": {"ground_contact": 0, "relative_depth": 0}}
                    for i, b in enumerate(boxes)]
    world.tracks = {o["id"]: {"path": []} for o in observations}
    calls = []
    original = engine.iou

    def counting(a, b):
        calls.append((a, b))
        return original(a, b)

    monkeypatch.setattr(engine, "iou", counting)
    entries = world._pair_interactions(0, list(reversed(observations)), [])
    assert [(item["pair"], item["relation"]) for item in entries] == [
        (["0", "1"], "near"), (["0", "2"], "overlapping"), (["1", "2"], "overlapping"),
    ]
    assert len(calls) == 3


def test_sparse_pairs_keep_id_order_and_break_occluder_ties_in_input_order(monkeypatch):
    from lingshu.world_video import engine

    world = VideoWorld(9000, 200)
    # The unseen center is on the padded edge of A and Z, without any IoU.
    positions = [("Z", 100.25), ("B", 130.25), ("A", 100.25)]
    positions.extend((f"far{i}", 500 + 100 * i) for i in reversed(range(64)))
    readings = [dict(id=name, box=[x, 10, 20, 20], depth=dict(ground_contact=0, relative_depth=0.5))
                for name, x in positions]
    world.tracks = {row["id"]: {"path": []} for row in readings}
    world.tracks["lost"] = {"path": [[1, 95.25, 20]], "box": [94.25, 19, 2, 2]}
    distances, overlaps = [], []
    dist, iou = engine.math.dist, engine.iou
    monkeypatch.setattr(engine.math, "dist", lambda a, b: distances.append((a, b)) or dist(a, b))
    monkeypatch.setattr(engine, "iou", lambda a, b: overlaps.append((a, b)) or iou(a, b))
    result = world._pair_interactions(2, readings, ["lost"])
    assert [(entry["pair"], entry["relation"]) for entry in result] == [
        (["A", "B"], "near"), (["A", "Z"], "overlapping"), (["B", "Z"], "near"),
        (["Z", "lost"], "occluding"),
    ]
    assert world.tracks["lost"]["occluded_by"] == "Z"
    assert len(distances) < len(readings)
    assert len(overlaps) < len(readings)


def test_closing_speed_needs_two_contiguous_tracks_and_respects_touching_edges():
    world = VideoWorld(320, 100)
    readings = []
    for name, x, last_frame, old_x in (("D", 60, 1, 80), ("C", 40, 2, 45),
                                       ("B", 20, 2, 35), ("A", 0, 2, 10)):
        readings.append(dict(id=name, box=[x, 0, 20, 20]))
        world.tracks[name] = {"path": [[last_frame, old_x, 10], [3, x + 10, 10]]}
    entries = world._pair_interactions(3, readings, [])
    assert [(e["pair"], e["relation"], e["closing_px"], e["overlap_iou"]) for e in entries] == [
        (["A", "B"], "approaching", -5.0, 0.0),
        (["B", "C"], "separating", 10.0, 0.0),
        (["C", "D"], "near", None, 0.0),
    ]
