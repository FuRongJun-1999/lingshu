"""Visually guided approach on a calibrated, simulated marker plane."""

import numpy as np
from PIL import Image, ImageDraw

from lingshu.vision.mask_geometry import analyze_binary_components
from lingshu.world.scene_simulator import SceneSimulator
from lingshu.world.seven_layer_loop import SevenLayerLoop
from lingshu.world.world3d import Camera3D

from .engine import VideoWorld
from .perception import center


WIDTH, HEIGHT = 192, 144
PLANE_Y = 1.5
COLORS = {"body": (63, 190, 148), "target": (248, 173, 69)}
BODY_SIZE = 4
TARGET_SIZE = 10
RING_WIDTH = 2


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
        detections = []
        for label, color in COLORS.items():
            mask = np.all(image == color, axis=2)
            regions = analyze_binary_components(mask.tolist())["components"]
            size = BODY_SIZE if label == "body" else TARGET_SIZE
            area = size ** 2 if label == "body" else size ** 2 - (size - 2 * RING_WIDTH) ** 2
            for region in regions:
                x, y, right, bottom = region["bbox"]
                if (region["area"] == area and right - x == bottom - y == size
                        and not region["touches_boundary"]):
                    detections.append({"label": label, "box": [x, y, size, size]})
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

    def __init__(self, side="right"):
        if side not in ("left", "right"):
            raise ValueError("target side must be left or right")
        self.side = side
        self.world = SceneSimulator(size=24, seed=7)
        self.body = self.world.add_entity("body", pos=(12, PLANE_Y, 12), speed=0)
        self.targets = {name: self.world.add_entity("target", pos=(x, PLANE_Y, 12), speed=0)
                        for name, x in (("left", 6), ("right", 18))}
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

    def observed_target_position(self):
        observed = self.loop.explorer.history[-1]["entities"].get(self.target_track)
        return [round(p, 4) for p in observed["pos"]] if observed else None

    def step(self, *, occlude=False):
        self.occluded_tick = self.world.tick_count + 1 if occlude else None
        rec = self.loop.step()
        trace = rec["L7_action"]
        executed = trace["executed"] or {}
        before, after = executed.get("distance_before"), executed.get("distance_after")
        position = self.observed_target_position()
        return {"frame": self.world.tick_count, "target_track": self.target_track,
                "visibility": "observed" if position is not None else "unknown",
                "target_position": position,
                "action": trace["chosen_action"], "action_status": trace["status"],
                "distance_before": before, "distance_after": after,
                "closer": after < before if before is not None and after is not None else None,
                "feedback": (trace["outcome"] or {}).get("target_error_status")}


def _occlusion_schedule(steps, occluded_frames):
    if type(steps) is not int or not 1 <= steps <= 120:
        raise ValueError("steps must be an integer between 1 and 120")
    hidden = set()
    for n in occluded_frames:
        if type(n) is not int or not 1 <= n <= steps:
            raise ValueError("occluded frames must be integers between 1 and steps")
        hidden.add(n)
    return hidden


def run_approach(side, steps, occluded_frames=()):
    hidden = _occlusion_schedule(steps, occluded_frames)
    demo = VisualApproach(side)
    return {"scene": "simulated_marker_plane", "units": "scene_units", "side": side,
            "target_track": demo.target_track,
            "steps": [demo.step(occlude=n in hidden) for n in range(1, steps + 1)]}


def run_approach_goal(side, max_steps=12, occluded_frames=()):
    """Run one simulated goal until the camera verifies arrival or the frame budget expires."""
    hidden = _occlusion_schedule(max_steps, occluded_frames)
    demo = VisualApproach(side)
    last_seen = {"frame": 0, "position": demo.observed_target_position()}
    last_measured = None
    movements = 0
    unseen = []
    unverified = []
    status = "step_limit"
    for frame in range(1, max_steps + 1):
        row = demo.step(occlude=frame in hidden)
        if row["target_position"] is None:
            unseen.append(frame)
        else:
            last_seen = {"frame": frame, "position": row["target_position"]}
        if row["action"] not in (None, "stay"):
            movements += 1
        if row["action"] is not None and row["distance_after"] is None:
            unverified.append(frame)
        if row["distance_after"] is not None:
            last_measured = {"frame": frame, "distance": row["distance_after"]}
            if row["distance_after"] == 0:
                status = "reached"
                break
    return {"scene": "simulated_marker_plane", "units": "scene_units", "target": side,
            "target_track": demo.target_track, "status": status, "frames": frame,
            "movement_steps": movements, "last_observation": last_seen,
            "last_measured_distance": last_measured, "unobserved_frames": unseen,
            "unverified_action_frames": unverified}
