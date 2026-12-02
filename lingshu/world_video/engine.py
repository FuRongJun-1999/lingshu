"""Bounded online scene model. All forecasts are evaluated on future observations."""

import math
from collections import Counter, defaultdict
from statistics import median

from lingshu.world.time_core import cred_blend
from lingshu.world.world_model import UnifiedWorldModel
from .perception import center, iou


class ForecastComparison:
    """Score a one-step forecast and holding the last observation on the same samples."""

    MISSING = ("unobserved", "pending", "beyond_end", "unqualified")

    def __init__(self, units):
        self.units = units
        self.groups = defaultdict(Counter)

    def verify(self, group, predicted, held, observed):
        error = math.dist(predicted, observed)
        hold_error = math.dist(held, observed)
        if not math.isfinite(error) or not math.isfinite(hold_error):
            raise ValueError("forecast comparison requires finite distances")
        counts = self.groups[group]
        counts["verified"] += 1
        counts["error_sum"] += error
        counts["hold_sum"] += hold_error

    def miss(self, group, reason):
        if reason not in self.MISSING:
            raise ValueError(f"unknown forecast outcome: {reason}")
        self.groups[group][reason] += 1

    @classmethod
    def _metrics(cls, counts):
        verified = counts["verified"]
        missing = {reason: counts[reason] for reason in cls.MISSING}
        return {"issued": verified + sum(missing.values()), "verified": verified, **missing,
                "mean_error": counts["error_sum"] / verified if verified else None,
                "mean_hold_error": counts["hold_sum"] / verified if verified else None,
                "skill_vs_hold": 1 - counts["error_sum"] / counts["hold_sum"] if counts["hold_sum"] else None}

    def report(self):
        totals = Counter()
        for counts in self.groups.values():
            totals.update(counts)
        return {"units": self.units, "horizon_frames": 1, "overall": self._metrics(totals),
                "by_group": {group: self._metrics(self.groups[group]) for group in sorted(self.groups)}}


def _error_radius(residuals, box):
    if not residuals:
        return max(3.0, 0.25 * max(box[2:]))
    # Linear 90th percentile of at most 32 samples, also defined for one sample.
    ordered = sorted(residuals)
    rank = 0.9 * (len(ordered) - 1)
    lower = int(rank)
    span = ordered[math.ceil(rank)] - ordered[lower]
    return max(2.0, ordered[lower] + (rank - lower) * span)


def _association_cost(box, loc, prior_box, expected, limit):
    overlap = iou(box, prior_box)
    distance = math.dist(loc, expected)
    if overlap > 0.04 or distance < limit:
        iou_distance = 1.0 - overlap
        return distance / limit + 0.65 * iou_distance
    return math.inf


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
        fixed = {d["template_id"] for d in detections if d.get("template_id")}
        candidates = {}
        for j, d in enumerate(detections):
            if not d.get("template_id"):
                candidates.setdefault(d["label"], []).append((j, d["box"], center(d["box"])))
        for ti, t in self.tracks.items():
            if ti in fixed or t["label"] not in candidates:
                continue
            last = t["path"][-1]
            gap = number - last[0]
            if gap > self.MAX_GAP:
                continue
            # Across a short occlusion continue the selected motion for at most
            # the length of its observed history. A hold forecast stays still.
            steps = min(gap, len(t["path"]))
            dx, dy = (steps * (f - p) for f, p in zip(t["forecast"], last[1:3]))
            expected = [last[1] + dx, last[2] + dy]
            x, y, w, h = t["box"]
            projected = [x + dx, y + dy, w, h]
            limit = max(18.0, max(w, h) * (1.25 + 0.12 * gap))
            for j, box, loc in candidates[t["label"]]:
                cost = _association_cost(box, loc, projected, expected, limit)
                if gap > 1:
                    # Allow a target that stopped while it was out of sight.
                    stopped = _association_cost(box, loc, t["box"], last[1:3], limit)
                    cost = min(cost, stopped + 0.65)
                if math.isfinite(cost):
                    edges.append((cost, ti, j))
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
                while eid in fixed or eid in self.tracks:
                    self.next_id += 1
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
                    t["errors"][name] = cred_blend(t["errors"].get(name, error), 0.20 * error, 0.80)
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
            recent = path[-4:]
            velocities = [[b[j] - a[j] for j in (1, 2)] for a, b in zip(recent, recent[1:])]
            vel = (
                [median(v[j] for v in velocities) for j in (0, 1)]
                if velocities
                else [0.0, 0.0]
            )
            last_velocity = velocities[-1] if velocities else [0.0, 0.0]
            prop = {
                "hold": loc,
                "velocity": [loc[j] + vel[j] for j in (0, 1)],
                "world": native[eid],
                "recent": [loc[j] + 0.75 * last_velocity[j] for j in (0, 1)],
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
            radius = _error_radius(t["residuals"], obs["box"])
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
