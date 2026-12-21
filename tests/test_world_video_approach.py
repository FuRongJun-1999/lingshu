import json
import math
import sys

import pytest


@pytest.mark.parametrize("side", ["left", "right"])
def test_full_policy_comparison_scores_each_run_from_its_own_camera(side):
    from lingshu.world_video.approach import compare_approach_goals

    patrol = compare_approach_goals(side, target_motion="patrol")["trials"]
    predicted, current = patrol["predictive"], patrol["current_position"]
    assert predicted["actions"][:4] == current["actions"][:4]
    assert predicted["actions"][4] != current["actions"][4]
    assert predicted["observed_distances"][4] < current["observed_distances"][4]
    for result in patrol.values():
        assert result["frames"] == len(result["actions"]) == len(result["observed_distances"]) == 22
        assert result["status"] == "reached" and result["observed_distances"][-1] == 0

    partial = compare_approach_goals(side, 3, [1, 2])["trials"]
    for result in partial.values():
        assert result["status"] == "step_limit" and result["movement_steps"] == 1
        assert result["actions"][1:] == [None, None]
        assert result["observed_distances"][:2] == [None, None]


@pytest.mark.parametrize(("side", "action"), [("left", "west"), ("right", "east")])
def test_selected_track_guides_actuator_from_first_step_to_arrival(side, action):
    from lingshu.world_video.approach import VisualApproach

    demo = VisualApproach(side)
    assert demo.target_track not in demo.world.entities
    rows = [demo.step() for _ in range(7)]
    assert all(r["target_track"] == demo.target_track for r in rows)
    assert [r["action"] for r in rows] == [action] * 6 + ["stay"]
    assert [r["distance_after"] for r in rows] == [5, 4, 3, 2, 1, 0, 0]
    assert all(r["closer"] and r["feedback"] == "verified" for r in rows[:6])
    assert demo.world.entities[demo.body].pos == demo.world.entities[demo.targets[side]].pos


def test_cli_reports_unknown_and_waits_for_selected_track(capsys):
    from lingshu.world_video.__main__ import main

    assert main(["approach", "--steps", "5", "--occlude", "2", "3"]) == 0
    first, hidden, wait, back, resumed = json.loads(capsys.readouterr().out)["steps"]
    assert (first["distance_before"], first["distance_after"]) == (6, 5)
    assert hidden["action"] == "east" and hidden["feedback"] == "feedback_deferred"
    for row in (hidden, wait):
        assert row["visibility"] == "unknown" and row["target_position"] is None
        assert row["distance_after"] is None and row["closer"] is None
    assert wait["action_status"] == back["action_status"] == "target_unobserved"
    assert wait["action"] is back["action"] is None
    assert back["visibility"] == "observed" and back["feedback"] is None
    assert resumed["target_track"] == first["target_track"] and resumed["closer"]


def test_goal_stops_at_measured_arrival_and_keeps_unverified_action():
    from lingshu.world_video.approach import run_approach_goal

    result = run_approach_goal("right", occluded_frames=[2, 3])
    assert result["status"] == "reached"
    assert (result["frames"], result["movement_steps"]) == (8, 6)
    assert result["last_measured_distance"] == {"frame": 8, "distance": 0}
    assert result["last_observation"] == {"frame": 8, "position": [18, 1.5, 12]}
    assert result["unverified_action_frames"] == [2]
    assert result["unobserved_frames"] == [2, 3]


def test_reacquisition_confirms_arrival_without_verifying_the_occluded_action():
    from lingshu.world_video.approach import run_approach, run_approach_goal

    rows = run_approach("right", 7, [6])["steps"]
    hidden, visible = rows[-2:]
    assert hidden["action"] == "east" and hidden["prediction"]["for_frame"] == 6
    assert hidden["feedback"] == "feedback_deferred" and hidden["target_error"] is None
    assert hidden["observed_distance"] is None
    assert hidden["at_goal"] is None and hidden["body_position"] is not None
    assert visible["action"] is visible["prediction"] is visible["distance_after"] is None
    assert visible["at_goal"] and visible["observed_distance"] == 0

    result = run_approach_goal("right", 7, [6])
    assert result["status"] == "reached" and result["movement_steps"] == 6
    assert result["last_measured_distance"] == {"frame": 7, "distance": 0}
    assert result["unverified_action_frames"] == [6]
    assert result["body_unobserved_frames"] == []
    assert result["first_action_changed_by_forecast"] is None


@pytest.mark.parametrize(("side", "greedy_action"), [("left", "west"), ("right", "east")])
def test_patrol_forecast_changes_the_action_before_the_verifying_frame(side, greedy_action, capsys):
    from lingshu.world_video.__main__ import main

    assert main(["approach", "--target", side, "--target-motion", "patrol", "--steps", "5"]) == 0
    rows = json.loads(capsys.readouterr().out)["steps"]
    assert rows[0]["prediction"]["model_ready"] is False
    step = rows[-1]
    prediction = step["prediction"]
    assert prediction["model_ready"] and (prediction["from_frame"], prediction["for_frame"]) == (4, 5)
    assert prediction["observed_target"] == rows[-2]["target_position"]
    assert prediction["predicted_target"] != prediction["observed_target"]
    candidates = prediction["candidates"]
    for choice in candidates:
        assert choice["score"] == round(math.dist(choice["predicted_self"], prediction["predicted_target"]), 4)
    greedy = min(candidates, key=lambda c: math.dist(c["predicted_self"], prediction["observed_target"]))
    assert greedy["action"] == prediction["greedy_current_choice"] == greedy_action
    assert min(candidates, key=lambda c: c["score"])["action"] == step["action"] == "south"
    assert step["target_error"] == round(math.dist(step["target_position"], prediction["predicted_target"]), 4)
    assert step["feedback"] == "verified" and step["distance_after"] == step["observed_distance"]


def test_hidden_patrol_keeps_the_pre_action_forecast_without_using_the_simulated_position():
    from lingshu.world_video.approach import run_approach_goal

    visible = run_approach_goal("right", 5, target_motion="patrol")["first_action_changed_by_forecast"]
    result = run_approach_goal("right", 5, [5], target_motion="patrol")
    hidden = result["first_action_changed_by_forecast"]
    assert hidden["prediction"] == visible["prediction"] and hidden["action"] == visible["action"]
    assert hidden["target_position"] is hidden["target_error"] is hidden["observed_distance"] is None
    assert hidden["feedback"] == "feedback_deferred"
    assert result["status"] == "step_limit" and result["unverified_action_frames"] == [5]
    assert result["last_measured_distance"]["frame"] == 4


@pytest.mark.parametrize(("motion", "hidden", "budget"), [
    ("stationary", [6], 7), ("stationary", [1, 2, 3], 3), ("patrol", [], 24), ("patrol", [5, 6], 8),
])
def test_goal_forecast_quality_agrees_with_frame_receipts(motion, hidden, budget):
    from lingshu.world_video.approach import run_approach, run_approach_goal

    goal = run_approach_goal("right", budget, hidden, target_motion=motion)
    rows = run_approach("right", goal["frames"], hidden, target_motion=motion)["steps"]
    issued = [r for r in rows if r["prediction"] is not None]
    verified = [r for r in issued if r["feedback"] == "verified"]
    quality = goal["forecast_quality"]
    total = quality["overall"]
    assert quality["units"] == "scene_units" and quality["horizon_frames"] == 1
    assert total["issued"] == len(issued) and quality["frames_without_action_forecast"] == len(rows) - len(issued)
    assert total["verified"] == len(verified) and total["unobserved"] == len(issued) - len(verified)
    assert total["pending"] == total["beyond_end"] == total["unqualified"] == 0
    assert quality["by_group"]["cold_start"]["issued"] == 1
    if not verified:
        assert total["mean_error"] is total["mean_hold_error"] is total["skill_vs_hold"] is None
        return
    predicted = sum(math.dist(r["prediction"]["predicted_target"], r["target_position"]) for r in verified)
    held = sum(math.dist(r["prediction"]["observed_target"], r["target_position"]) for r in verified)
    assert total["mean_error"] == pytest.approx(predicted / len(verified))
    assert total["mean_hold_error"] == pytest.approx(held / len(verified))
    if held:
        assert total["skill_vs_hold"] == pytest.approx(1 - predicted / held)
    else:
        assert total["skill_vs_hold"] is None


@pytest.mark.parametrize(("hidden", "last_seen", "last_distance"), [
    ([1, 2], 0, None), ([2], 1, {"frame": 1, "distance": 5}),
])
def test_goal_budget_preserves_last_measurements(hidden, last_seen, last_distance):
    from lingshu.world_video.approach import run_approach_goal

    result = run_approach_goal("left", 2, hidden)
    assert result["status"] == "step_limit"
    assert result["last_observation"] == {"frame": last_seen, "position": [6, 1.5, 12]}
    assert result["last_measured_distance"] == last_distance


def test_expired_track_is_not_replaced_by_an_identical_visible_marker():
    from lingshu.world_video.approach import VisualApproach
    from lingshu.world_video.engine import VideoWorld

    demo = VisualApproach()
    for _ in range(VideoWorld.MAX_GAP + 1):
        assert demo.step(occlude=True)["target_position"] is None
    for _ in range(2):
        row = demo.step()
        visible = {o["id"] for o in demo.camera.objects if o["label"] == "target"}
        assert len(visible) == 2 and demo.target_track not in visible
        assert row["action"] is None and row["visibility"] == "unknown"


def test_frozen_pixels_override_motion_for_feedback_and_verification(monkeypatch):
    from lingshu.world_video.approach import VisualApproach

    demo = VisualApproach()
    original = demo.image.copy()
    monkeypatch.setattr(demo.camera, "render", lambda markers: original)
    result = demo.step()
    assert demo.world.entities[demo.body].pos[0] == 13
    assert (result["distance_before"], result["distance_after"], result["closer"]) == (6, 6, False)
    rec = demo.loop.audit[-1]
    assert rec["L7_action"]["executed"]["self_error"] == 1
    # L5 compares all three predictions to the fresh pixels, including the stationary body image.
    assert rec["L5_verification"]["total"] == rec["L5_verification"]["point_hits"] == 3


def test_calibration_recovers_both_axes_and_ambiguous_body_stays_unknown():
    from lingshu.world_video.approach import MarkerCamera

    camera = MarkerCamera()
    markers = [("body", (15, 1.5, 8)), ("target", (6.25, 1.5, 9.75))]
    readings = camera.measure(0, camera.render(markers), "actuator")
    assert readings["actuator"]["pos"] == pytest.approx(markers[0][1])
    goal = next(o for o in readings.values() if o["category"] == "target")
    assert goal["pos"] == pytest.approx(markers[1][1])
    markers.append(("body", (8, 1.5, 12)))
    assert "actuator" not in camera.measure(1, camera.render(markers), "actuator")


def test_sensor_snapshot_is_consumed_once_and_a_hidden_actor_cannot_move():
    from lingshu.world.scene_simulator import SceneSimulator
    from lingshu.world.seven_layer_loop import SevenLayerLoop

    world = SceneSimulator(size=24)
    actor = world.add_entity("body", pos=(8, 1.5, 8), speed=0)
    calls = []

    def capture(tick):
        calls.append(tick)
        frame = {"T1": {"category": "target", "pos": (8, 1.5, 4)}}
        if tick != 1:
            frame[actor] = {"category": "body", "pos": (8, 1.5, 8)}
        return frame

    loop = SevenLayerLoop(world=world, observation_source=capture)
    loop.explorer.observe(entities=[actor])
    loop.explorer.observe()
    assert loop.explorer.obs_counts == {actor: 1, "T1": 1}
    loop.configure_action(actor, "T1", feedback_policy="qualified")
    first = loop.step()
    assert first["L7_action"]["chosen_action"] == "north"
    assert first["L7_action"]["executed"]["distance_after"] is None
    assert first["L1_perception"]["observed"] == ["T1"]
    assert first["L5_verification"]["total"] == 1
    world.set_command(actor, "east")
    second = loop.step()
    assert second["L7_action"]["status"] == "controlled_unobserved"
    assert second["L7_action"]["chosen_action"] is None
    assert world.entities[actor].pos == (8, 1.5, 7)
    assert calls == [0, 1, 2]


def test_rejected_frame_does_not_cache_partial_evidence_or_advance_time():
    from lingshu.world.seven_layer_loop import SevenLayerLoop

    frame = {"T1": {"category": "target", "pos": [2, 1.5, 4]},
             "T2": {"category": "target", "pos": [float("nan"), 1.5, 8]}}
    observer = SevenLayerLoop(observation_source=lambda tick: frame).explorer
    with pytest.raises(ValueError, match="finite"):
        observer.observe()
    assert not observer.history and not observer.nodes and observer.tick == 0
    frame["T2"]["pos"][0] = 6
    assert observer.observe()["observed"] == 2
    frame["T2"]["pos"][0] = 9
    assert observer.nodes["T2"].pos == (6, 1.5, 8)


@pytest.mark.parametrize("args", [["--steps", "0"], ["--occlude", "0"], ["--occlude", "2"]])
def test_cli_rejects_out_of_range_frames(args, capsys):
    from lingshu.world_video.__main__ import main

    assert main(["approach", *args]) == 1
    assert capsys.readouterr().err


def test_desktop_selects_steps_and_occludes(tmp_path):
    from lingshu.world_video import gui

    if gui.tk is None:
        pytest.skip("Tk is not installed")
    try:
        root = gui.tk.Tk()
    except gui.tk.TclError:
        if sys.platform == "win32":
            raise
        pytest.skip("Tk requires a display")
    root.withdraw()

    def widgets(parent):
        found = [parent]
        for widget in found:
            found.extend(widget.winfo_children())
        return found

    try:
        gui.Studio(root, demo=tmp_path / "no-video.avi")
        entry = next(w for w in widgets(root) if isinstance(w, gui.tk.Button) and w["text"] == "视觉行动")
        entry.invoke()
        panel = root.children["visual_approach"]
        controls = {w["text"]: w for w in widgets(panel)
                    if isinstance(w, (gui.tk.Button, gui.ttk.Radiobutton, gui.ttk.Checkbutton))}
        status = next(w for w in widgets(panel) if isinstance(w, gui.tk.Label))
        controls["左目标"].invoke()
        controls["推进一帧"].invoke()
        assert "向西" in status["text"] and "6 → 5" in status["text"]
        controls["遮挡目标"].invoke()
        controls["推进一帧"].invoke()
        assert "位置未知" in status["text"] and "待核验" in status["text"]
        controls["重置"].invoke()
        assert "第 0 帧" in status["text"]
    finally:
        root.destroy()



def test_invalid_post_action_frame_records_unverified_feedback_without_repeating_action():
    from lingshu.world.scene_simulator import SceneSimulator
    from lingshu.world.seven_layer_loop import SevenLayerLoop

    world = SceneSimulator(size=24)
    actor = world.add_entity("body", pos=(8, 1.5, 8), speed=0)
    calls = []

    def capture(tick):
        calls.append(tick)
        body = world.entities[actor].pos
        if tick == 1 and calls.count(1) == 1:
            body = (float("nan"), 1.5, 7)
        return {
            actor: {"category": "body", "pos": body},
            "T1": {"category": "target", "pos": (8, 1.5, 4)},
        }

    loop = SevenLayerLoop(world=world, observation_source=capture)
    loop.configure_action(actor, "T1", feedback_policy="qualified")
    first = loop.step()

    assert world.entities[actor].pos == (8, 1.5, 7)
    assert loop.audit == [first] and loop.tick == world.tick_count == 1
    assert first["L1_perception"]["observed"] == []
    assert first["L1_perception"]["observation_status"] == "invalid_frame"
    assert first["L5_verification"]["total"] == 0
    assert first["L5_verification"]["hit_rate"] is None
    trace = first["L7_action"]
    assert trace["chosen_action"] == "north"
    assert trace["executed"]["distance_after"] is None
    assert trace["outcome"]["target_error_status"] == "feedback_deferred"
    assert calls == [0, 1]

    second = loop.step()

    assert world.entities[actor].pos == (8, 1.5, 6)
    assert loop.audit == [first, second] and loop.tick == world.tick_count == 2
    assert second["L7_action"]["outcome"]["target_error_status"] == "verified"
    assert calls == [0, 1, 1, 2]


@pytest.mark.parametrize("side", ["left", "right"])
def test_unit_speed_patrol_keeps_original_marker_id_across_reversals(side):
    from lingshu.world_video.approach import VisualApproach

    demo = VisualApproach(side, target_motion="patrol")
    demo.world.entities[demo.targets[side]].speed = 1.0
    original = demo.target_track
    retraces = []
    for frame in range(1, 25):
        row = demo.step()
        assert row["target_position"] is not None
        observed = next(o for o in demo.camera.objects if o["id"] == original)
        assert observed["label"] == "target"
        if observed["association"]["source"] == "retrace":
            retraces.append(frame)
    assert 4 in retraces
