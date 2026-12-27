"""Geometry, identity and optional assignment regressions for VideoWorld."""

import json
import math
import random

import pytest

from lingshu.world_video.association import NEW_TRACK_COST, assign, measure
from lingshu.world_video.engine import VideoWorld
from lingshu.world_video.geometry import center


def _brute_force(costs, n, m):
    def visit(j, free):
        if j == n:
            return 0.0
        return min(
            [NEW_TRACK_COST + visit(j + 1, free)]
            + [costs[i, j] + visit(j + 1, free - {i}) for i in free if (i, j) in costs]
        )

    return visit(0, set(range(m)))


def test_optional_assignment_matches_exhaustive_search_on_rectangular_graphs():
    rng = random.Random(3407)
    for rows in range(6):
        for columns in range(6):
            for _ in range(8):
                costs = {
                    (i, j): rng.randrange(0, 20) / 10
                    for i in range(columns)
                    for j in range(rows)
                    if rng.random() < 0.65
                }
                selected = assign(costs)
                assert selected == assign(dict(reversed(list(costs.items()))))
                assert len(selected) == len(set(selected.values()))
                assert all(costs[i, j] < NEW_TRACK_COST for j, i in selected.items())
                total = sum(costs[i, j] for j, i in selected.items())
                total += (rows - len(selected)) * NEW_TRACK_COST
                assert total == pytest.approx(_brute_force(costs, rows, columns))


def test_one_good_match_beats_two_weak_ones_and_missing_edges_are_never_reused():
    costs = {
        ("A", 0): 0.1,
        ("B", 0): 1.3,
        ("A", 1): 1.4,
        ("B", 1): math.nan,
        ("C", 2): NEW_TRACK_COST,
        ("C", 1): math.inf,
    }
    assert assign(costs) == {0: "A"}


def _person(x, *, y=20, w=12, h=24):
    return {"label": "person", "box": [x, y, w, h], "score": 1.0}


def test_competing_boxes_resolve_together_and_trace_survives_resume():
    world = VideoWorld(160, 100)
    world.step(0, 0.0, [_person(30), _person(38)])
    resumed = VideoWorld(160, 100, state=json.loads(json.dumps(world.state())))
    inputs = [_person(35), _person(48)]
    result = world.step(1, 0.1, inputs)["objects"]
    # Greedy would give x=35 to the second track, leaving x=48 without a track.
    assert [r["id"] for r in result] == ["T00001", "T00002"]
    trace = result[0]["association"]
    assert trace["source"] == "motion" and trace["unseen_frames"] == 0
    assert trace["cost"] > trace["best_cost"]
    assert [r["association"] for r in resumed.step(1, 0.1, inputs)["objects"]] == [
        r["association"] for r in result
    ]
    assert all("association" not in d for d in inputs)


def test_distant_tall_boxes_cannot_connect_just_because_they_are_tall():
    world = VideoWorld(400, 420)
    first = world.step(0, 0.0, [_person(20, w=36, h=240)])["objects"][0]
    row = world.step(1, 0.1, [_person(180, w=36, h=240)])
    new = row["objects"][0]
    assert first["id"] != new["id"]
    assert new["association"] == {"source": "new", "reason": "no_candidate"}
    assert new["verified"] is None
    assert row["latent"][first["id"]]["observed"] is False


def test_fixed_ids_are_reserved_and_no_detection_is_fabricated_on_a_gap():
    world = VideoWorld(200, 160)
    fixed = dict(_person(112), template_id="T00001")
    a, b = world.step(0, 0.0, [fixed, _person(22)])["objects"]
    assert a["association"]["source"] == "template"
    assert b["id"] == "T00002"
    assert world.step(1, 0.1, [])["objects"] == []
    rows = world.step(2, 0.2, [fixed, _person(22), _person(23)])["objects"]
    assert [r["id"] for r in rows] == ["T00001", "T00002", "T00003"]
    assert rows[1]["association"]["unseen_frames"] == 1
    assert rows[1]["verified"] is None
    assert rows[2]["association"]["reason"] == "competition"


def test_geometry_separates_scale_motion_and_age():
    box = [10, 20, 10, 30]
    resized = [5, 20, 20, 30]
    scored = measure(box, center(box), resized, center(resized), 4)
    assert scored.size_penalty == 0.5
    assert scored.overlap == 0.5 and scored.distance == 0.0
    assert scored.age_penalty > 0.0
    assert measure([0, 0, 0, 1], [0, 0], box, center(box), 1) is None


def test_identical_fractional_boxes_are_zero_cost_links():
    # (x + w) - x can exceed w. A tiny negative cost would discard the best match.
    box = [870.73, 116.96, 63.98, 193.94]
    same = measure(box, center(box), box, center(box), 1)
    assert same.overlap == 1.0
    assert same.cost == 0.0
    world = VideoWorld(1920, 1080)
    rows = [world.step(i, i / 30, [{"label": "person", "box": box}])["objects"][0] for i in range(4)]
    assert {r["id"] for r in rows} == {"T00001"}
    assert all(r["association"]["cost"] == 0.0 for r in rows[1:])


def test_cost_limit_and_gap_search_are_distinct():
    world = VideoWorld(240, 160)
    world.step(0, 0.0, [_person(32, w=10, h=10)])
    row = world.step(1, 0.1, [_person(27, y=15, w=40, h=40)])
    obj = row["objects"][0]
    assert obj["association"]["reason"] == "cost_limit"
    assert obj["association"]["best_cost"] >= NEW_TRACK_COST
    assert obj["id"] == "T00002"
    prior = [10, 20, 15, 100]
    current = [36, 20, 15, 100]
    assert measure(current, center(current), prior, center(prior), 1) is None
    assert measure(current, center(current), prior, center(prior), 2) is not None


def test_stopped_hypothesis_keeps_its_own_evidence_after_disappearance():
    world = VideoWorld(180, 80)
    for n in range(6):
        person = _person(12 + 11 * n, w=8, h=12)
        prev = world.step(n, n / 10, [person])["objects"][0]
    for n in (6, 7, 8):
        world.step(n, n / 10, [])
    back = world.step(9, 0.9, [person])["objects"][0]
    assert back["id"] == prev["id"] and back["verified"] is None
    trace = back["association"]
    assert trace["source"] == "stopped" and trace["unseen_frames"] == 3
    assert trace["distance"] == 0.0 and trace["cost"] > trace["age_penalty"]


@pytest.mark.parametrize("vertical", [False, True])
def test_sparse_association_keeps_motion_stops_and_rejected_links(monkeypatch, vertical):
    from lingshu.world_video import engine

    world = VideoWorld(12000, 12000)
    detections = []
    for i in range(64):
        base = 160 * i + 10.25
        box = [base, 25, 8, 8]
        # Reappear at the old position or continue moving. The two hypotheses
        # are farther apart than the center gate of either small box.
        detection = _person(base + (0 if i % 2 else 60), y=25, w=8, h=8)
        if vertical:
            box[:2] = box[1::-1]
            detection["box"][:2] = detection["box"][1::-1]
        x, y = center(box)
        world.tracks[f"P{i}"] = dict(label="person", box=box, path=[[1, x, y], [2, x, y]],
                                     forecast=[x, y + 30] if vertical else [x + 30, y])
        detections.append(detection)
    # Overlap alone still supplies a rejected edge and a best-cost receipt.
    world.tracks["large"] = dict(label="person", box=[11000, 11000, 8, 8],
                                 path=[[4, 11004, 11004]], forecast=[11004, 11004])
    detections.append(_person(11000, y=11000, w=8 if vertical else 80, h=80 if vertical else 8))
    detections.append(dict(_person(14), template_id="fixed"))
    random.Random(273).shuffle(detections)
    original = engine.measure
    calls = 0

    def count(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "measure", count)
    result = world.associate(5, detections)
    assert calls < 6 * len(detections)
    by_id = {item["id"]: item["association"] for item in result}
    for i in range(64):
        assert by_id[f"P{i}"]["source"] == ("stopped" if i % 2 else "motion")
    assert by_id["fixed"] == {"source": "template"}
    assert by_id["T00001"]["reason"] == "cost_limit"
    assert by_id["T00001"]["best_cost"] >= NEW_TRACK_COST


def test_replay_scoring_is_independent_of_track_names_and_counts_whole_trajectories():
    import runpy
    from collections import Counter
    from pathlib import Path

    pytest.importorskip("scipy")
    tools = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bench/bench_video_association.py"))
    pair, score_trajectory = tools["pair"], tools["score_trajectory"]

    a, b = _person(10)["box"], _person(40)["box"]
    refs = [(7, a), (9, b)]
    observed = [{"id": "T1", "box": b}, {"id": "T2", "box": a}]
    assert pair(observed, refs) == [("T1", 9), ("T2", 7)]
    assert pair(observed, []) == []
    # One stable assignment over the full sequence can recover 5+4 matches.
    counts = Counter({("T1", 9): 5, ("T1", 7): 1, ("T2", 7): 4, ("T3", 7): 2})
    assert score_trajectory(counts) == 9
    assert score_trajectory(Counter()) == 0


def _fast_track(xs=(20, 28, 36, 44)):
    world = VideoWorld(160, 96)
    for i, x in enumerate(xs):
        world.step(i, i / 30, [_person(x, w=10, h=10)])
    return world


def test_isolated_immediate_reversal_preserves_identity_and_records_both_hypotheses():
    world = _fast_track()
    restored = VideoWorld(160, 96, json.loads(json.dumps(world.state())))
    for video in (world, restored):
        obj = video.step(4, 4 / 30, [_person(36, w=10, h=10)])["objects"][0]
        assert obj["id"] == "T00001"
        evidence = obj["association"]
        assert evidence["source"] == "retrace"
        assert evidence["iou"] == 1 and evidence["distance"] == 0
        assert evidence["cost"] == evidence["retrace_penalty"] < NEW_TRACK_COST
        assert evidence["forward_cost"] > NEW_TRACK_COST


def test_reversal_cannot_displace_an_ordinary_match_or_break_a_tie():
    back = _person(36, w=10, h=10)
    onward = _person(52, w=10, h=10)
    for inputs in ([back, onward], [onward, back]):
        objects = _fast_track().step(4, 4 / 30, inputs)["objects"]
        linked = [o for o in objects if o["id"] == "T00001"]
        assert len(linked) == 1 and linked[0]["box"] == onward["box"]
        assert linked[0]["association"]["source"] == "motion"
    duplicates = _fast_track().step(4, 4 / 30, [back, back])["objects"]
    assert all(o["association"]["source"] == "new" for o in duplicates)


def test_reversal_requires_steady_motion_a_precise_return_and_fixed_coordinates():
    back = _person(36, w=10, h=10)
    for video, box, motion in (
        (_fast_track((20, 24, 36, 44)), back, None),
        (_fast_track(), _person(35, w=10, h=10), None),
        (_fast_track(), back, {"valid": False}),
    ):
        obs = video.step(4, 4 / 30, [box], camera_motion=motion)["objects"][0]
        assert obs["association"]["source"] == "new"
    world = _fast_track()
    world.step(4, 4 / 30, [])
    result = world.step(5, 5 / 30, [back])["objects"][0]
    assert result["association"]["source"] != "retrace"


def test_even_another_rejected_track_makes_the_reversal_ambiguous():
    world = VideoWorld(160, 96)
    for frame, x in enumerate((20, 28, 36, 44)):
        world.step(frame, frame / 30, [_person(k, w=10, h=10) for k in (x, 52)])
    obs = world.step(4, 4 / 30, [_person(36, w=10, h=10)])["objects"][0]
    assert obs["association"]["source"] == "new"
    assert obs["association"]["reason"] == "cost_limit"
    assert obs["association"]["best_cost"] > NEW_TRACK_COST


@pytest.mark.parametrize("offset, expected", [(0, "retrace"), (0.25, "new")])
def test_pixel_rounding_allows_alternating_seven_and_eight_pixel_steps(offset, expected):
    xs = (20, 28, 35, 43, 50, 58)
    video = _fast_track([x + offset for x in xs])
    detection = _person(50 + offset, w=10, h=10)
    obj = video.step(6, 6 / 30, [detection])["objects"][0]
    assert obj["association"]["source"] == expected
