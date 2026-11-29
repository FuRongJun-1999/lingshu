"""Bounded online scene model. All forecasts are evaluated on future observations."""

import math
from statistics import median

import numpy as np

from lingshu.world.world_model import UnifiedWorldModel
from .perception import center, iou


class VideoWorld:
    EPOCH = 48
    MAX_GAP = 12

    def __init__(self, width, height, state=None):
        self.width, self.height = width, height
        self.units = 28.0 / max(width, height)
        self.graph = None
        self.tracks = {} if state is None else state["tracks"]
        self.next_id = 1 if state is None else state["next_id"]

    def state(self):
        return {"tracks": self.tracks, "next_id": self.next_id}

    def project(self, number, observations):
        # Reinitialize at reproducible epoch boundaries. The full timeline lives in SQLite.
        if self.graph is None or number % self.EPOCH == 0:
            self.graph = UnifiedWorldModel(size=32, seed=1)
        graph = self.graph
        points = []
        for obs in observations:
            cx, cy = center(obs["box"])
            points.append(
                dict(
                    eid=obs["id"],
                    category=obs["label"],
                    pos=[1 + cx * self.units, 1.5, 1 + cy * self.units],
                )
            )
        graph.perceive(points, tick=number + 1, tool="video")
        # Evict old graph nodes before native relation inference; never invent a reading during a gap.
        for eid in list(graph.nodes):
            if graph.tick - graph.nodes[eid].last_seen > self.MAX_GAP:
                del graph.nodes[eid]
                graph._conditions.pop(eid, None)
        graph.verify()
        native = graph.generate()["predictions"]
        return {
            key: [
                (p["predicted"][0] - 1) / self.units,
                (p["predicted"][2] - 1) / self.units,
            ]
            for key, p in native.items()
        }

    def associate(self, number, detections):
        edges = []
        for ti, t in self.tracks.items():
            last = t["path"][-1]
            gap = number - last[0]
            if gap > self.MAX_GAP:
                continue
            expected = t["forecast"] if gap == 1 else last[1:3]
            for j, d in enumerate(detections):
                if d["label"] != t["label"]:
                    continue
                overlap = iou(d["box"], t["box"])
                distance = math.dist(center(d["box"]), expected)
                limit = max(18.0, max(t["box"][2:]) * (1.25 + 0.12 * gap))
                if overlap > 0.04 or distance < limit:
                    overlap_cost = 1.0 - overlap
                    edges.append((distance / limit + 0.65 * overlap_cost, ti, j))
        used, assigned = set(), {}
        for _, ti, j in sorted(edges):
            if ti not in used and j not in assigned:
                assigned[j] = ti
                used.add(ti)
        obs = []
        for j, d in enumerate(detections):
            eid = d.get("template_id") or assigned.get(j)
            if eid is None:
                eid = f"T{self.next_id:05d}"
                self.next_id += 1
            if eid not in self.tracks:
                self.tracks[eid] = dict(
                    label=d["label"], path=[], errors={}, residuals=[]
                )
            obs.append(dict(d, id=eid))
        return obs

    def step(self, number, pts, detections):
        readings = self.associate(number, detections)
        native = self.project(number, readings)
        for obs in readings:
            eid = obs["id"]
            t = self.tracks[eid]
            loc = center(obs["box"])
            prior = t.get("proposals", {})
            contiguous = bool(t["path"] and t["path"][-1][0] == number - 1)
            if contiguous:
                for name, guess in prior.items():
                    error = math.dist(guess, loc)
                    t["errors"][name] = (
                        0.80 * t["errors"].get(name, error) + 0.20 * error
                    )
                error = math.dist(t["forecast"], loc)
                obs["verified"] = {
                    "error_px": error,
                    "hold_error_px": math.dist(t["path"][-1][1:3], loc),
                    "inside": error <= t["radius"],
                    "previous_mode": t["mode"],
                }
                t["residuals"] = (t["residuals"] + [error])[-32:]
            else:
                obs["verified"] = None
                if t["path"]:
                    t["residuals"] = []
                    t["errors"] = {}
                    t["path"] = []
            path = (t["path"] + [[number, *loc, pts]])[-8:]
            velocities = [[b[j] - a[j] for j in (1, 2)] for a, b in zip(path, path[1:])]
            vel = (
                [median(v[j] for v in velocities[-3:]) for j in (0, 1)]
                if velocities
                else [0.0, 0.0]
            )
            prop = {
                "hold": loc,
                "velocity": [loc[j] + vel[j] for j in (0, 1)],
                "world": native[eid],
            }
            prop = {
                k: [
                    round(max(0, min(maxv - 1, coord)), 5)
                    for maxv, coord in zip((self.width, self.height), point)
                ]
                for k, point in prop.items()
            }
            mode = "hold"
            if len(t["residuals"]) >= 3:
                option = min(prop, key=lambda k: t["errors"].get(k, float("inf")))
                if t["errors"].get(option, 0) + 0.15 < 0.95 * t["errors"].get(
                    "hold", 0
                ):
                    mode = option
            radius = (
                max(2.0, float(np.quantile(t["residuals"], 0.90)))
                if t["residuals"]
                else max(3.0, 0.25 * max(obs["box"][2:]))
            )
            t.update(
                path=path,
                box=obs["box"],
                forecast=prop[mode],
                proposals=prop,
                mode=mode,
                radius=round(radius, 4),
            )
            obs.update(
                next_xy=t["forecast"],
                radius_px=t["radius"],
                mode=mode,
                evidence=len(t["residuals"]),
                native_next_xy=prop["world"],
            )
        observed = {r["id"] for r in readings}
        missing = []
        for eid in list(self.tracks):
            if eid in observed:
                continue
            if number - self.tracks[eid]["path"][-1][0] > self.MAX_GAP:
                del self.tracks[eid]
            else:
                missing.append(eid)
        return {"n": number, "time": pts, "objects": readings, "unseen": missing}
