"""White-box, camera-only planning and verification on the simulated marker plane."""

import json
import math
from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from lingshu.world.scene_simulator import ACTION_NAMES
from lingshu.world_video.approach import COLORS, MarkerCamera, VisualApproach, run_approach, run_approach_goal
from lingshu.world_video.intercept import _forecast, plan_intercept, verify_intercept, visible_pixels


def test_projection_counts_the_hole_the_rim_and_the_background():
    camera = MarkerCamera()
    target = (12, 1.5, 12)
    counts = set()
    for u, v in product(range(-8, 9), repeat=2):
        body = (12 + u / 8, 1.5, 12 + v / 8)
        image = camera.render([("body", body), ("target", target)])
        actual = int(np.all(image == COLORS["body"], axis=-1).sum())
        assert visible_pixels(camera.camera, body, target) == actual
        counts.add(actual)
    assert {4, 8, 16} <= counts
    assert visible_pixels(camera.camera, (0, 1.5, 12), target) is None
    assert visible_pixels(camera.camera, target, (12, 1.5, 3)) is None


def _points(*values):
    return [(12, 1.5, z) for z in values]


def test_adaptive_velocity_fit_uses_pixel_rounding_and_restarts_at_a_turn():
    points = _points(12, 12.25, 12.625, 12.875, 13.25, 13.5)
    first = _forecast(points, 5, .125)[0]
    assert first["basis"] == "fitted_velocity"
    fit = first["motion_fit"]
    assert fit["axis"] == 2 and fit["samples"] == 6 and fit["pixel_size"] == .125
    assert .29 < fit["velocity"] < .32
    assert first["position"][2] == 13.875
    changed = _forecast(points + _points(13.125, 12.75), 7, .125)[0]
    assert changed["motion_fit"]["samples"] == 3
    assert changed["position"][2] == 12.375


def test_historical_examples_cannot_resolve_a_conflicting_transition():
    observed = _forecast(_points(10, 11, 13, 10, 11), 13, .125)[0]
    assert observed["basis"] == "observed_transition"
    assert observed["example_end_frames"] == [11] and observed["position"][2] == 13
    reverse = _forecast(_points(10, 11, 13, 11), 9, .125)[0]
    assert reverse["basis"] == "reverse_hypothesis"
    assert reverse["example_end_frames"] == [8] and reverse["position"][2] == 10
    conflict = _forecast(_points(10, 11, 13, 10, 11, 14, 10, 11), 7, .125)[0]
    assert conflict["basis"] == "velocity"
    assert not conflict["example_end_frames"] and conflict["position"][2] == 12


def test_planner_requires_both_current_readings_and_a_contiguous_track():
    camera = MarkerCamera().camera
    body = {"pos": [12, 1.5, 12]}
    target = {"pos": [17, 1.5, 12]}
    old = {"tick": 3, "entities": {"actor": body, "T": body}}
    current = {"tick": 5, "entities": {"actor": body, "T": target}}
    for wrong in ([], [old], [{"tick": 5, "entities": {"actor": body, "U": target}}],
                  [{"tick": 5, "entities": {"T": target}}]):
        assert plan_intercept(wrong, 4, "actor", "T", camera, 24) is None
    plan = plan_intercept([old, current], 4, "actor", "T", camera, 24)
    assert plan["history_start"] == 4 and plan["forecasts"][0]["basis"] == "hold"
    assert plan["target_track"] == "T" and plan["observed_target"] == target["pos"]


@pytest.mark.parametrize("side, final", [("left", "west"), ("right", "east")])
def test_online_interception_keeps_a_lane_open_and_waits_for_the_meeting(side, final):
    demo = VisualApproach(side, target_motion="patrol", policy="intercept")
    rows = [demo.step() for _ in range(10)]
    assert not any(r["at_goal"] for r in rows[:-1]) and rows[-1]["at_goal"]
    assert [r["action"] for r in rows[-3:]] == ["stay", "stay", final]
    assert rows[7]["intercept"]["verification"]["target_error"] == 1
    assert rows[8]["intercept"]["forecasts"][0]["basis"] == "reverse_hypothesis"
    assert len(demo.loop.explorer.history) == 11
    for frame, row in enumerate(rows, 1):
        plan = row["intercept"]
        assert plan["action"] == row["action"] and plan["target_track"] == row["target_track"]
        assert plan["from_frame"] == frame - 1 and plan["for_frame"] == frame
        assert [x["for_frame"] for x in plan["forecasts"]] == list(range(frame, frame + 4))
        assert all(end < frame for p in plan["forecasts"] for end in p["example_end_frames"])
        assert list(plan["body_pixels_by_action"]) == list(ACTION_NAMES)
        assert plan["verification"]["body_error"] == plan["verification"]["pixel_error"] == 0
        assert plan["verification"]["target_error"] == math.dist(
            row["target_position"], plan["forecasts"][0]["position"])
        assert demo.loop.audit[frame - 1]["L7_action"]["intercept"] == plan
    assert demo.loop.action_state()["config"]["decisions"] == 10
    json.dumps(rows, allow_nan=False)


def test_future_occlusion_does_not_change_the_plan_or_validate_a_hidden_target():
    args = {"target_motion": "patrol", "policy": "intercept"}
    normal = run_approach("right", 10, **args)["steps"]
    rows = run_approach("right", 10, [7], **args)["steps"]
    expected = deepcopy(normal[6]["intercept"])
    actual = deepcopy(rows[6]["intercept"])
    expected.pop("verification")
    assert actual.pop("verification") == {"target_error": None, "body_error": 0, "pixel_error": None}
    assert expected == actual
    assert rows[6]["observed_distance"] is None
    assert rows[7]["action"] is rows[7]["intercept"] is None
    assert rows[8]["intercept"]["rule"] == "reobserve"
    assert rows[8]["intercept"]["history_start"] == 8 and rows[8]["action"] == "stay"
    assert rows[9]["at_goal"] and all(r["body_position"] for r in rows)


def test_partial_pixels_score_visibility_without_confirming_a_body_position():
    demo = VisualApproach("right", target_motion="patrol", policy="intercept")
    demo.world.entities[demo.targets["right"]].speed = .25
    demo.world.add_path("marker_patrol", [(18, 1.5, 14), (18, 1.5, 10)])
    row = [demo.step() for _ in range(8)][-1]
    assert row["marker_evidence"]["body_status"] == "partial"
    assert row["body_position"] is row["at_goal"] is None
    assert row["intercept"]["verification"] == {"target_error": .5, "body_error": None, "pixel_error": -8}
    paused = demo.step()
    assert paused["intercept"] is paused["action"] is None
    assert paused["action_status"] == "controlled_unobserved"


def test_only_the_due_exposure_and_the_action_that_was_taken_can_settle_a_plan():
    view = VisualApproach(policy="intercept").step()
    plan = view["intercept"]
    for changed in (dict(frame=2), dict(action="stay"), dict(target_track="T9"),
                    dict(marker_evidence={**view["marker_evidence"], "frame": 0})):
        assert all(x is None for x in verify_intercept(plan, {**view, **changed}).values())


def test_moving_the_simulated_target_after_the_exposure_changes_only_verification():
    demo = VisualApproach("right", target_motion="patrol", policy="intercept")
    for _ in range(5):
        demo.step()
    changed = deepcopy(demo)
    changed.world.entities[changed.targets["right"]].speed = 0
    before, after = demo.step()["intercept"], changed.step()["intercept"]
    assert before["verification"]["target_error"] != after["verification"]["target_error"]
    assert {k: v for k, v in before.items() if k != "verification"} == {
        k: v for k, v in after.items() if k != "verification"}


def test_fixed_command_updates_are_validated_and_preserve_qualified_feedback():
    loop = VisualApproach().loop
    with pytest.raises(ValueError, match="fixed"):
        loop.set_fixed_action("stay")
    loop.clear_action()
    with pytest.raises(ValueError, match="fixed"):
        loop.set_fixed_action("stay")
    demo = VisualApproach(target_motion="patrol", policy="intercept")
    demo.step()
    loop = demo.loop
    before = deepcopy(loop.action_state())
    with pytest.raises(ValueError):
        loop.set_fixed_action("missing")
    assert loop.action_state() == before
    loop.set_fixed_action("north")
    assert loop.action_state()["config"] == {**before["config"], "fixed_action": "north"}
    trace = loop.step()["L7_action"]
    assert trace["feedback_context"]["fixed_action"] == trace["chosen_action"] == "north"
    assert loop.action_log_view()[0] == before["latest"]
    assert loop.action_state()["config"]["decisions"] == 2


def test_goal_scores_the_planners_own_forecasts_and_keeps_the_default_contract():
    expected = run_approach("left", 4, target_motion="patrol")
    assert "policy" not in expected and "intercept" not in expected["steps"][0]
    assert expected == run_approach("left", 4, target_motion="patrol", policy="predictive")
    goal = run_approach_goal("left", 24, [7], target_motion="patrol", policy="intercept")
    assert goal["frames"] == 10 and goal["status"] == "reached"
    assert goal["first_action_changed_by_forecast"] is None
    quality = goal["forecast_quality"]
    assert quality["group_by"] == "forecast_basis" and quality["frames_without_action_forecast"] == 1
    assert quality["overall"]["verified"] == 8 and quality["overall"]["unobserved"] == 1
    assert quality["overall"]["mean_error"] == .125
    with pytest.raises(ValueError, match="policy"):
        VisualApproach(policy="future")


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("budget, hidden", [(24, [7]), (5, [1, 2]), (24, [])])
def test_compare_intercept_replays_the_issued_plan_and_preserves_the_independent_baseline(side, budget, hidden):
    from lingshu.world_video.approach import compare_approach_goals

    args = side, budget, hidden
    default = compare_approach_goals(*args, target_motion="patrol")
    assert default == compare_approach_goals(*args, target_motion="patrol", policy="predictive")
    assert "intercept_steps" not in default["trials"]["predictive"]
    options = {"target_motion": "patrol", "policy": "intercept"}
    trials = compare_approach_goals(*args, **options)["trials"]
    assert trials["current_position"] == default["trials"]["current_position"]
    goal = run_approach_goal(*args, **options)
    result = trials["intercept"]
    for key in ("frames", "status", "movement_steps", "intercept_steps"):
        assert result[key] == goal[key]
    rows = run_approach(side, result["frames"], hidden, **options)["steps"]
    assert result["actions"] == [r["action"] for r in rows]
    assert result["observed_distances"] == [r["observed_distance"] for r in rows]
    for step, row in zip(result["intercept_steps"], rows, strict=True):
        for key in ("frame", "action", "action_status", "target_position", "body_position"):
            assert step[key] == row[key]
        plan = row["intercept"]
        if plan is None:
            assert step["plan"] is step["action"] is None
            continue
        receipt = step["plan"]
        assert receipt["from_frame"] == step["frame"] - 1
        assert receipt["target_track"] == goal["target_track"]
        assert receipt["forecast"] == plan["forecasts"][0]
        assert receipt["verification"] == plan["verification"]
        assert receipt["predicted_body_pixels"] == plan["body_pixels_by_action"][row["action"]]
    with pytest.raises(ValueError, match="policy"):
        compare_approach_goals(side, policy="current_position")


def test_cli_exposes_the_issued_plan_and_the_independent_measurement(capsys):
    from lingshu.world_video.__main__ import main

    assert main(["approach", "--policy", "intercept", "--target-motion", "patrol",
                 "--photometry", "bounded", "--steps", "10"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["policy"] == "intercept" and result["steps"][-1]["at_goal"]
    assert result["steps"][-1]["intercept"]["verification"]["pixel_error"] == 0


def test_uncovered_alternative_is_preferred_when_the_closest_action_would_hide_pixels():
    camera = MarkerCamera().camera
    observation = {"tick": 1, "entities": {
        "actor": {"pos": (12, 1.5, 12)}, "T": {"pos": (13.5, 1.5, 12)}}}
    plan = plan_intercept([observation], 0, "actor", "T", camera, 24)
    assert plan["proposed_action"] == "east" and plan["body_pixels_by_action"]["east"] == 8
    assert plan["rule"] == "preserve_visibility" and plan["action"] == "stay"
    assert plan["body_pixels_by_action"]["stay"] == 16


def test_alternative_action_replays_are_independent_of_the_executed_path():
    import runpy
    from pathlib import Path

    bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bench/bench_visual_intercept.py"))
    Case, trial = bench["Case"], bench["trial"]

    case = Case(.5, 4, 1, 6, 0)
    online = trial(case, "intercept")
    audit = trial(case, "intercept", audit=True)
    assert audit["branch_points"] == 1
    assert audit.get("branch_checked", 0) + audit.get("branch_unknown", 0) == 5
    assert {k: v for k, v in audit.items() if not k.startswith("branch_")} == online
