"""Visually guided approach on a calibrated, simulated marker plane."""

import math

import numpy as np
from PIL import Image, ImageDraw

from lingshu.vision.mask_geometry import analyze_binary_components
from lingshu.world.forecast_evaluation import ForecastComparison
from lingshu.world.scene_simulator import ACTION_NAMES, SceneSimulator
from lingshu.world.seven_layer_loop import ActionDecision, SevenLayerLoop
from lingshu.world.world3d import Camera3D

from .engine import VideoWorld
from .geometry import center


WIDTH, HEIGHT = 192, 144
PLANE_Y = 1.5
COLORS = {"body": (63, 190, 148), "target": (248, 173, 69)}
BODY_SIZE = 4
TARGET_SIZE = 10
RING_WIDTH = 2


def _marker_detections(image):
    detections = []
    for label, (red, green, blue) in COLORS.items():
        mask = (image[:, :, 0] == red) & (image[:, :, 1] == green) & (image[:, :, 2] == blue)
        rows = np.flatnonzero(mask.any(axis=1))
        if not rows.size:
            continue
        cols = np.flatnonzero(mask.any(axis=0))
        left, top = int(cols[0]), int(rows[0])
        crop = mask[top:rows[-1] + 1, left:cols[-1] + 1]
        regions = analyze_binary_components(crop.tolist())["components"]
        size = BODY_SIZE if label == "body" else TARGET_SIZE
        area = size ** 2 if label == "body" else size ** 2 - (size - 2 * RING_WIDTH) ** 2
        for region in regions:
            x, y, right, bottom = region["bbox"]
            if region["area"] != area or right - x != size or bottom - y != size:
                continue
            x, y = x + left, y + top
            # Only the original image boundary can truncate a marker.
            if 0 < x and x + size < WIDTH and 0 < y and y + size < HEIGHT:
                detections.append({"label": label, "box": [x, y, size, size]})
    return detections


class MarkerCamera:
    """Fixed overhead pinhole camera. All marker centers lie on the known plane."""

    def __init__(self):
        self.camera = Camera3D.from_look_at((12, 13.5, 12), (12, PLANE_Y, 12), fov_deg=90)
        self.plane_depth = self.camera.depth_of((12, PLANE_Y, 12))
        self.video = VideoWorld(WIDTH, HEIGHT)
        self.objects = []

    def render(self, markers):
        image = Image.new("RGB", (WIDTH, HEIGHT), (28, 38, 45))
        draw = ImageDraw.Draw(image)
        for label, pos in markers:
            point = self.camera.project(pos, WIDTH, HEIGHT)
            if point is not None:
                size = BODY_SIZE if label == "body" else TARGET_SIZE
                x, y = (round(v) - size // 2 for v in point)
                draw.rectangle((x, y, x + size - 1, y + size - 1), outline=COLORS[label],
                               fill=COLORS[label] if label == "body" else None, width=RING_WIDTH)
        return np.asarray(image)

    def measure(self, tick, image, actor_id):
        if image.shape != (HEIGHT, WIDTH, 3) or image.dtype != np.uint8:
            raise ValueError("expected a calibrated 192x144 RGB uint8 frame")
        detections = _marker_detections(image)
        self.objects = self.video.step(tick, float(tick), detections)["objects"]
        body_count = sum(obj["label"] == "body" for obj in self.objects)
        measurements = {}
        for obj in self.objects:
            key = obj["id"]
            if obj["label"] == "body":
                if body_count != 1:
                    continue
                key = actor_id  # Only the unique body marker is paired with a known actuator.
            if key in measurements:
                raise ValueError("actuator ID conflicts with a target track ID")
            u, v = center(obj["box"])
            pos = self.camera.unproject(u, v, self.plane_depth, WIDTH, HEIGHT)
            measurements[key] = {"category": obj["label"], "pos": pos}
        return measurements


class VisualApproach:
    """Select a camera track once, then step the seven-layer action loop."""

    def __init__(self, side="right", *, target_motion="stationary"):
        if side not in ("left", "right"):
            raise ValueError("target side must be left or right")
        if target_motion not in ("stationary", "patrol"):
            raise ValueError("target_motion must be stationary or patrol")
        self.side = side
        self.world = SceneSimulator(size=24, seed=7)
        self.body = self.world.add_entity("body", pos=(12, PLANE_Y, 12), speed=0)
        self.targets = {}
        for name, x in (("left", 6), ("right", 18)):
            pos = (x, PLANE_Y, 12)
            if name == side and target_motion == "patrol":
                self.world.add_path("marker_patrol", [(x, PLANE_Y, 16), (x, PLANE_Y, 8)])
                self.targets[name] = self.world.add_entity(
                    "target", pos=pos, behavior="follow", goal="marker_patrol", speed=0.5)
            else:
                self.targets[name] = self.world.add_entity("target", pos=pos, speed=0)
        self.camera = MarkerCamera()
        self.occluded_tick = None
        self.loop = SevenLayerLoop(world=self.world, observation_source=self._observe)
        self.loop.explorer.observe()
        targets = sorted((o for o in self.camera.objects if o["label"] == "target"),
                         key=lambda o: center(o["box"])[0])
        if len(targets) != 2:
            raise ValueError("both target markers must be visible for initial selection")
        self.target_track = targets[0 if side == "left" else 1]["id"]
        self.loop.configure_action(self.body, self.target_track, feedback_policy="qualified")

    def _observe(self, tick):
        # Simulator IDs and poses stop at the renderer. The observer receives only pixels.
        positions = self.world.entity_positions()
        markers = [("body", positions[self.body])]
        for side, eid in self.targets.items():
            if side != self.side or tick != self.occluded_tick:
                markers.append(("target", positions[eid]))
        self.image = self.camera.render(markers)
        return self.camera.measure(tick, self.image, self.body)

    def _goal_observation(self):
        entities = self.loop.explorer.history[-1]["entities"]
        target = entities.get(self.target_track)
        body = entities.get(self.body)
        distance = None
        if body is not None and target is not None:
            distance = math.dist(body["pos"], target["pos"])
        return {
            "visibility": "observed" if target is not None else "unknown",
            "body_position": [round(p, 4) for p in body["pos"]] if body is not None else None,
            "target_position": [round(p, 4) for p in target["pos"]] if target is not None else None,
            "observed_distance": round(distance, 4) if distance is not None else None,
            "at_goal": distance == 0 if distance is not None else None,
        }

    def observed_target_position(self):
        return self._goal_observation()["target_position"]

    def step(self, *, occlude=False):
        decision_frame = self.world.tick_count
        self.occluded_tick = decision_frame + 1 if occlude else None
        rec = self.loop.step()
        trace = rec["L7_action"]
        executed = trace["executed"] or {}
        outcome = trace["outcome"] or {}
        before, after = executed.get("distance_before"), executed.get("distance_after")
        forecast = trace["forecast"]
        prediction = None
        if forecast is not None:
            prediction = {
                "from_frame": decision_frame, "for_frame": decision_frame + 1,
                "observed_body": trace["observation"]["self"], "observed_target": forecast["observed"],
                "predicted_target": forecast["predicted"], "model_ready": forecast["model_ready"],
                "candidates": trace["candidates"], "greedy_current_choice": trace["greedy_current_choice"],
            }
        return {"frame": self.world.tick_count, "target_track": self.target_track,
                **self._goal_observation(), "prediction": prediction,
                "action": trace["chosen_action"], "action_status": trace["status"],
                "distance_before": before, "distance_after": after,
                "closer": after < before if before is not None and after is not None else None,
                "feedback": outcome.get("target_error_status"), "target_error": outcome.get("target_error_norm")}


def _occlusion_schedule(steps, occluded_frames):
    if type(steps) is not int or not 1 <= steps <= 120:
        raise ValueError("steps must be an integer between 1 and 120")
    hidden = set()
    for n in occluded_frames:
        if type(n) is not int or not 1 <= n <= steps:
            raise ValueError("occluded frames must be integers between 1 and steps")
        hidden.add(n)
    return hidden


def run_approach(side, steps, occluded_frames=(), *, target_motion="stationary"):
    hidden = _occlusion_schedule(steps, occluded_frames)
    demo = VisualApproach(side, target_motion=target_motion)
    return {"scene": "simulated_marker_plane", "units": "scene_units", "side": side,
            "target_track": demo.target_track, "target_motion": target_motion,
            "steps": [demo.step(occlude=n in hidden) for n in range(1, steps + 1)]}


def run_approach_goal(side, max_steps=12, occluded_frames=(), *, target_motion="stationary"):
    """Run one simulated goal until the camera verifies arrival or the frame budget expires."""
    hidden = _occlusion_schedule(max_steps, occluded_frames)
    demo = VisualApproach(side, target_motion=target_motion)
    scores = ForecastComparison("scene_units")
    last_seen = {"frame": 0, "position": demo.observed_target_position()}
    last_measured = None
    first_changed = None
    movements = 0
    unseen = []
    body_unseen = []
    unverified = []
    status = "step_limit"
    for frame in range(1, max_steps + 1):
        row = demo.step(occlude=frame in hidden)
        if row["target_position"] is None:
            unseen.append(frame)
        else:
            last_seen = {"frame": frame, "position": row["target_position"]}
        if row["body_position"] is None:
            body_unseen.append(frame)
        if row["action"] not in (None, "stay"):
            movements += 1
        if row["action"] is not None and row["distance_after"] is None:
            unverified.append(frame)
        prediction = row["prediction"]
        if prediction is not None:
            group = "model_ready" if prediction["model_ready"] else "cold_start"
            if row["target_position"] is None:
                scores.miss(group, "unobserved")
            elif row["feedback"] == "verified":
                scores.verify(group, prediction["predicted_target"], prediction["observed_target"],
                              row["target_position"])
            else:
                scores.miss(group, "unqualified")
            if (first_changed is None and prediction["model_ready"]
                    and row["action"] != prediction["greedy_current_choice"]):
                first_changed = row
        distance = row["observed_distance"]
        if distance is not None:
            last_measured = {"frame": frame, "distance": distance}
            if row["at_goal"]:
                status = "reached"
                break
    quality = scores.report()
    quality["group_by"] = "model_readiness"
    quality["frames_without_action_forecast"] = frame - quality["overall"]["issued"]
    return {"scene": "simulated_marker_plane", "units": "scene_units", "target": side,
            "target_track": demo.target_track, "target_motion": target_motion, "status": status, "frames": frame,
            "movement_steps": movements, "last_observation": last_seen,
            "last_measured_distance": last_measured, "unobserved_frames": unseen,
            "body_unobserved_frames": body_unseen,
            "unverified_action_frames": unverified, "first_action_changed_by_forecast": first_changed,
            "forecast_quality": quality}


def compare_approach_goals(side, max_steps=24, occluded_frames=(), *, target_motion="stationary"):
    """Follow two independent camera trajectories to confirmed arrival or the common budget."""
    hidden = _occlusion_schedule(max_steps, occluded_frames)
    trials = {}
    initial = None
    for policy in ("predictive", "current_position"):
        demo = VisualApproach(side, target_motion=target_motion)
        view = demo._goal_observation()
        if initial is None:
            initial = view
        elif view != initial:
            raise ValueError("policy trials require the same initial camera observation")
        actions = []
        distances = []
        for frame in range(1, max_steps + 1):
            if policy == "current_position" and view["observed_distance"] is not None:
                body, target = view["body_position"], view["target_position"]
                # Same actuator, step length and tie order as the predictive controller.
                choice = min(ACTION_NAMES, key=lambda a: round(math.dist(
                    ActionDecision.predict_self(body, a, 1.0, demo.loop.explorer.size), target), 4))
                demo.loop.configure_action(demo.body, demo.target_track, policy="fixed",
                                           fixed_action=choice, feedback_policy="qualified")
            view = demo.step(occlude=frame in hidden)
            if policy == "current_position" and view["prediction"] is not None:
                if view["action"] != view["prediction"]["greedy_current_choice"]:
                    raise ValueError("executed action differs from the current camera baseline")
            actions.append(view["action"])
            distances.append(view["observed_distance"])
            if view["at_goal"]:
                break
        trials[policy] = {"status": "reached" if view["at_goal"] else "step_limit", "frames": frame,
                          "movement_steps": sum(a not in (None, "stay") for a in actions),
                          "actions": actions, "observed_distances": distances}
    return {"scene": "simulated_marker_plane", "units": "scene_units", "target": side,
            "target_motion": target_motion, "max_steps": max_steps, "occluded_frames": sorted(hidden),
            "initial_observation": initial, "trials": trials}
