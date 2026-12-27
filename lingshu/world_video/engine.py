"""Bounded online scene model. All forecasts are evaluated on future observations."""

import math
from bisect import bisect_left, bisect_right
from statistics import median

from lingshu.world.forecast_evaluation import ForecastComparison as ForecastComparison
from lingshu.world.time_core import cred_blend, cred_factor
from lingshu.world.world_model import UnifiedWorldModel
from .association import NEW_TRACK_COST, assign, consider_retraces, measure, search_radii
from .geometry import center, iou
from .uncertainty import calibrate_radii

FORECAST_MODES = (
    "hold",
    "velocity",
    "world",
    "recent",
    "kinematic",
    "damped",
    "ego_hold",
    "ego_kinematic",
    "ensemble",
)


def _apply_camera(point, camera_motion):
    """Warp a 2D pixel coordinate by a validated prev->cur similarity matrix."""
    if not isinstance(camera_motion, dict) or not camera_motion.get("valid"):
        return [float(point[0]), float(point[1])]
    mat = camera_motion.get("matrix")
    if not isinstance(mat, (list, tuple)) or len(mat) != 6:
        return [float(point[0]), float(point[1])]
    x, y = float(point[0]), float(point[1])
    nx = mat[0] * x + mat[1] * y + mat[2]
    ny = mat[3] * x + mat[4] * y + mat[5]
    if not (math.isfinite(nx) and math.isfinite(ny)):
        return [x, y]
    return [nx, ny]


def _camera_is_moving(camera_motion):
    if not isinstance(camera_motion, dict) or not camera_motion.get("valid"):
        return False
    dx = float(camera_motion.get("dx", 0.0))
    dy = float(camera_motion.get("dy", 0.0))
    scale = float(camera_motion.get("scale", 1.0))
    rot = float(camera_motion.get("rotation_rad", 0.0))
    return (
        math.hypot(dx, dy) >= 0.75
        or abs(scale - 1.0) >= 0.008
        or abs(rot) >= 0.008
    )


def _error_radius(residuals, box, radius_scale=1.0):
    if not residuals:
        scale = radius_scale if math.isfinite(radius_scale) and radius_scale > 0 else 1.0
        return max(3.0, 0.25 * max(box[2:]) * scale)
    # Linear 90th percentile of at most 32 samples, also defined for one sample.
    ordered = sorted(residuals)
    rank = 0.9 * (len(ordered) - 1)
    lower = int(rank)
    span = ordered[math.ceil(rank)] - ordered[lower]
    return max(2.0, ordered[lower] + (rank - lower) * span)


def _damped_rollout_steps(steps, decay_rate=0.08):
    """Cumulative exponentially damped step multiplier via time_core.cred_factor."""
    total = 0.0
    for k in range(steps):
        total += cred_factor(decay_rate, float(k))
    return total


def _clamp_point(point, width, height):
    return [
        round(max(0.0, min(maxv - 1, coord)), 5)
        for maxv, coord in zip((width, height), point)
    ]


def _depth_cue(box, width, height, prev_scale, init_scale, prev_looming, contiguous):
    """Pure-CPU uncalibrated pseudo-3D relative depth and perspective looming cues."""
    x, y, w, h = box
    area = max(1.0, float(w) * float(h))
    scale = math.sqrt(area)
    base_scale = init_scale if init_scale and init_scale > 0 else scale
    ground_contact = max(0.0, min(1.0, (y + h) / max(1.0, float(height))))
    min_dim = max(1.0, float(min(width, height)))
    size_norm = max(0.0, min(1.0, scale / min_dim))
    # Lower relative_depth means closer to camera (0.0 nearest .. 1.0 farthest).
    relative_depth = max(0.0, min(1.0, 1.0 - 0.65 * ground_contact - 0.35 * size_norm))
    if contiguous and prev_scale and prev_scale > 0:
        raw_looming = math.log(scale / prev_scale)
        looming = cred_blend(prev_looming, 0.35 * raw_looming, 0.65)
    else:
        looming = 0.0
    if looming > 0.025:
        motion_z = "approaching"
    elif looming < -0.025:
        motion_z = "receding"
    else:
        motion_z = "steady"
    return (
        {
            "relative_depth": round(relative_depth, 4),
            "ground_contact": round(ground_contact, 4),
            "scale_ratio": round(scale / base_scale, 4),
            "looming_rate": round(looming, 4),
            "depth_trend": motion_z,
            "calibrated": False,
        },
        scale,
        base_scale,
        looming,
    )


def _validate_priors(priors):
    if priors is None:
        return None
    if not isinstance(priors, dict):
        raise ValueError("校准先验必须为字典")
    clean = {}
    raw_errors = priors.get("mode_errors")
    if isinstance(raw_errors, dict):
        mode_errors = {}
        for k, v in raw_errors.items():
            if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if math.isfinite(fv) and fv >= 0.0:
                    mode_errors[k] = round(fv, 6)
        if mode_errors:
            clean["mode_errors"] = mode_errors
    rs = priors.get("radius_scale", 1.0)
    if isinstance(rs, (int, float)) and not isinstance(rs, bool) and math.isfinite(float(rs)):
        clean["radius_scale"] = round(max(0.75, min(1.50, float(rs))), 4)
    else:
        clean["radius_scale"] = 1.0
    rec = priors.get("recommended_mode")
    if isinstance(rec, str) and rec in FORECAST_MODES:
        clean["recommended_mode"] = rec
    sessions_used = priors.get("sessions_used", 0)
    if isinstance(sessions_used, int) and not isinstance(sessions_used, bool) and sessions_used >= 0:
        clean["sessions_used"] = sessions_used
    if "source" in priors and isinstance(priors["source"], str):
        clean["source"] = priors["source"]
    return clean if clean else None


class _BoxIndex:
    """Frame-local broad phase. Keep the original order for all exact tests."""

    MIN_SIZE = 32

    def __init__(self, geometry):
        self.size = len(geometry)
        self.axis = None
        # For small or compact groups a scan is cheaper than sorting per query.
        if self.size < self.MIN_SIZE:
            return
        xs, ys = zip(*(point for point, _ in geometry))
        side = max(length for _, length in geometry)
        if (not 0 < side < math.inf or not all(map(math.isfinite, xs))
                or not all(map(math.isfinite, ys))):
            return
        if max(max(xs) - min(xs), max(ys) - min(ys)) <= 2 * side:
            return

        # A single off-axis outlier must not turn a row of boxes into a
        # full scan. Prefer the wider middle half, then the full extent.
        def column(coords):
            order = sorted(range(self.size), key=coords.__getitem__)
            values = [coords[i] for i in order]
            q = self.size // 4
            spread = values[-q - 1] - values[q], values[-1] - values[0]
            return spread, order, values

        columns = column(xs), column(ys)
        self.axis = int(columns[1][0] > columns[0][0])
        self.side = side
        _, self.order, self.coords = columns[self.axis]

    def window(self, low, high, start=0):
        # An entire longest side of padding includes half-widths, the 0.75
        # proximity factor, and boundary ties. Only the narrow phase decides.
        left = bisect_left(self.coords, low - self.side)
        right = bisect_right(self.coords, high + self.side)
        if (right - left) * 2 >= self.size:
            return range(start, self.size)
        return sorted(i for i in self.order[left:right] if i >= start)

    def motion_candidates(self, group, gap, projected, expected, stopped_box, stopped_ref):
        axis = self.axis
        if axis is None:
            return group
        # A link may pass by center distance OR by IoU. Include both regions
        # even when image clipping separates the forecast and projected box.
        radius = max(search_radii(projected[2], projected[3], gap))
        low = min(expected[axis] - radius, projected[axis])
        high = max(expected[axis] + radius, projected[axis] + projected[axis + 2])
        if gap > 1:
            low = min(low, stopped_ref[axis] - radius, stopped_box[axis])
            high = max(high, stopped_ref[axis] + radius, stopped_box[axis] + stopped_box[axis + 2])
        return [group[i] for i in self.window(low, high)]


class VideoWorld:
    EPOCH = 48
    MAX_GAP = 12

    def __init__(self, width, height, state=None, *, priors=None):
        self.width, self.height = width, height
        self.units = 28.0 / max(width, height)
        self.graph = None
        self.tracks = {} if state is None else state["tracks"]
        self.next_id = 1 if state is None else state["next_id"]
        self.radius_history = state.get("radius_history", {}) if state else {}
        saved_priors = state.get("priors") if isinstance(state, dict) else None
        self.priors = _validate_priors(saved_priors if saved_priors is not None else priors)

    def state(self):
        out = {"tracks": self.tracks, "next_id": self.next_id}
        if self.radius_history:
            out["radius_history"] = self.radius_history
        if self.priors is not None:
            out["priors"] = self.priors
        return out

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

    def _latent_prediction(self, track, gap, *, camera_motion=None):
        """Bounded exponentially-damped latent rollout for an unseen track (never fabricated as observed)."""
        last = track["path"][-1]
        base_radius = track.get("radius", max(3.0, 0.25 * max(track["box"][2:])))
        ego_step = track.get("ego_step")
        if ego_step is None:
            ego_step = [track["forecast"][0] - last[1], track["forecast"][1] - last[2]]
        speed = math.hypot(ego_step[0], ego_step[1])
        latent_radius = round(base_radius + gap * max(1.5, 0.35 * speed), 4)
        if camera_motion is not None and camera_motion.get("valid"):
            prev_xy = track.get("latent_xy") if gap > 1 else last[1:3]
            if prev_xy is None:
                prev_xy = last[1:3]
            warped = _apply_camera(prev_xy, camera_motion)
            if gap <= len(track["path"]):
                factor = cred_factor(0.08, float(gap - 1))
                pred_xy = [warped[0] + factor * ego_step[0], warped[1] + factor * ego_step[1]]
            else:
                pred_xy = warped
            expected = _clamp_point(pred_xy, self.width, self.height)
            dx, dy = expected[0] - last[1], expected[1] - last[2]
            return expected, dx, dy, latent_radius
        if gap > 1 and track.get("latent_xy") is not None:
            prev_xy = track["latent_xy"]
            if gap <= len(track["path"]):
                factor = cred_factor(0.08, float(gap - 1))
                pred_xy = [prev_xy[0] + factor * ego_step[0], prev_xy[1] + factor * ego_step[1]]
            else:
                pred_xy = list(prev_xy)
            expected = _clamp_point(pred_xy, self.width, self.height)
            dx, dy = expected[0] - last[1], expected[1] - last[2]
            return expected, dx, dy, latent_radius
        steps = min(gap, len(track["path"]))
        scale = _damped_rollout_steps(steps, decay_rate=0.08)
        step_dx = track["forecast"][0] - last[1]
        step_dy = track["forecast"][1] - last[2]
        dx, dy = scale * step_dx, scale * step_dy
        expected = _clamp_point([last[1] + dx, last[2] + dy], self.width, self.height)
        return expected, dx, dy, latent_radius

    def associate(self, number, detections, *, camera_motion=None):
        matches = {}
        fixed = {d["template_id"] for d in detections if d.get("template_id")}
        candidates = {}
        for j, d in enumerate(detections):
            if not d.get("template_id"):
                candidates.setdefault(d["label"], []).append((j, d["box"], center(d["box"])))
        indexes = {}
        for ti, t in self.tracks.items():
            if ti in fixed or t["label"] not in candidates:
                continue
            last = t["path"][-1]
            gap = number - last[0]
            if gap > self.MAX_GAP:
                continue
            # Across a short occlusion continue damped motion (with camera ego-motion when available).
            expected, dx, dy, _ = self._latent_prediction(t, gap, camera_motion=camera_motion)
            x, y, w, h = t["box"]
            projected = [x + dx, y + dy, w, h]
            stopped_box = stopped_ref = None
            if gap > 1:
                # Compensate the stopped hypothesis once per track, before comparing boxes.
                stopped_ref = _apply_camera(t.get("stopped_xy") or last[1:3], camera_motion)
                stopped_box = [x + (stopped_ref[0] - last[1]), y + (stopped_ref[1] - last[2]), w, h]
            label = t["label"]
            group = candidates[label]
            if len(group) >= _BoxIndex.MIN_SIZE:
                if label not in indexes:
                    indexes[label] = _BoxIndex([(loc, max(box[2:])) for _, box, loc in group])
                group = indexes[label].motion_candidates(group, gap, projected, expected, stopped_box, stopped_ref)
            for j, box, loc in group:
                match = measure(box, loc, projected, expected, gap)
                if gap > 1:
                    stopped = measure(box, loc, stopped_box, stopped_ref, gap, stopped=True)
                    if stopped is not None and (match is None or stopped.cost < match.cost):
                        match = stopped
                if match is not None and math.isfinite(match.cost):
                    matches[ti, j] = match

        if camera_motion is None:
            # Retracing source pixels assumes a fixed camera coordinate system.
            consider_retraces(matches, self.tracks, detections)
        costs_by_label = {}
        best = {}
        for (ti, j), match in matches.items():
            cost = match.cost
            costs_by_label.setdefault(detections[j]["label"], {})[ti, j] = cost
            best[j] = min(best.get(j, math.inf), cost)
        assigned = {}
        for costs in costs_by_label.values():
            assigned.update(assign(costs))
        obs = []
        for j, d in enumerate(detections):
            eid = d.get("template_id") or assigned.get(j)
            if eid is None:
                reason = "no_candidate" if j not in best else (
                    "cost_limit" if best[j] >= NEW_TRACK_COST else "competition")
                evidence = {"source": "new", "reason": reason}
                eid = f"T{self.next_id:05d}"
                while eid in fixed or eid in self.tracks:
                    self.next_id += 1
                    eid = f"T{self.next_id:05d}"
                self.next_id += 1
            elif j in assigned:
                evidence = matches[eid, j].evidence()
            else:
                evidence = {"source": "template"}
            if j in best:
                evidence["best_cost"] = round(best[j], 5)
            if eid not in self.tracks:
                self.tracks[eid] = dict(
                    label=d["label"], path=[], errors={}, residuals=[]
                )
            obs.append(dict(d, id=eid, association=evidence))
        return obs

    def _prior_preferred_mode(self):
        if not self.priors:
            return None
        rec = self.priors.get("recommended_mode")
        if rec and rec not in ("hold", "ensemble"):
            return rec
        me = self.priors.get("mode_errors")
        if not me or "hold" not in me:
            return None
        candidates = {k: v for k, v in me.items() if k not in ("hold", "ensemble")}
        if not candidates:
            return None
        best = min(candidates, key=candidates.get)
        if candidates[best] + 0.15 < 0.92 * me["hold"]:
            return best
        return None

    def _pair_interactions(self, number, readings, missing_ids):
        """Compute deterministic pairwise spatial proximity, overlap, and front/back occlusion ordering."""
        interactions = []
        visible_ids = {obs["id"] for obs in readings}
        input_order = sorted(range(len(readings)), key=lambda i: readings[i]["id"])
        ordered = [readings[i] for i in input_order]
        geometry = [(center(o["box"]), max(o["box"][2:])) for o in ordered]
        index = _BoxIndex(geometry)
        previous = []
        for obs in ordered:
            path = self.tracks[obs["id"]]["path"]
            previous.append(path[-2][1:3] if len(path) >= 2 and path[-2][0] == number - 1 else None)
        for i, a in enumerate(ordered):
            box_a = a["box"]
            ca, side_a = geometry[i]
            ta = self.tracks[a["id"]]
            if index.axis is None:
                candidates = range(i + 1, len(ordered))
            else:
                coord = ca[index.axis]
                candidates = index.window(coord - side_a, coord + side_a, i + 1)
            for j in candidates:
                cb, side_b = geometry[j]
                dist = math.dist(ca, cb)
                # Overlap implies distance <= sum of half-diagonals, at most
                # sqrt(2)/2 times the sum of the longer sides. Far pairs need no IoU.
                if dist > 0.75 * (side_a + side_b):
                    continue
                b = ordered[j]
                tb = self.tracks[b["id"]]
                overlap = iou(box_a, b["box"])
                # Closing speed if both were observed on the previous frame.
                closing = None
                if previous[i] is not None and previous[j] is not None:
                    prev_dist = math.dist(previous[i], previous[j])
                    closing = round(dist - prev_dist, 4)
                if overlap > 0.02:
                    relation = "overlapping"
                elif closing is not None and closing < -0.5:
                    relation = "approaching"
                elif closing is not None and closing > 0.5:
                    relation = "separating"
                else:
                    relation = "near"
                entry = {
                    "pair": [a["id"], b["id"]],
                    "relation": relation,
                    "distance_px": round(dist, 3),
                    "overlap_iou": round(overlap, 4),
                    "closing_px": closing,
                }
                if overlap > 0.02:
                    # Combine auditable pure-CPU front/back occlusion cues (uncalibrated).
                    cues = []
                    da = a["depth"]["ground_contact"]
                    db = b["depth"]["ground_contact"]
                    ground_delta = da - db  # positive -> A has lower bottom edge (closer)
                    cues.append("ground_contact")
                    score_vote = 0.0
                    sa = float(a.get("score", 1.0))
                    sb = float(b.get("score", 1.0))
                    sa_ema = ta.get("score_ema", sa)
                    sb_ema = tb.get("score_ema", sb)
                    if sa_ema > 1e-4 and sb_ema > 1e-4:
                        drop_a = max(0.0, (sa_ema - sa) / sa_ema)
                        drop_b = max(0.0, (sb_ema - sb) / sb_ema)
                        if abs(drop_b - drop_a) > 0.08:
                            score_vote = 0.75 * (drop_b - drop_a)
                            cues.append("appearance_retention")
                    size_delta = (
                        a["depth"]["relative_depth"] - b["depth"]["relative_depth"]
                    )  # negative -> A is closer
                    combined = 1.2 * ground_delta + score_vote - 0.35 * size_delta
                    if abs(combined) >= 0.03:
                        front_id = a["id"] if combined > 0 else b["id"]
                        back_id = b["id"] if combined > 0 else a["id"]
                        entry["front_id"] = front_id
                        entry["back_id"] = back_id
                        entry["depth_confidence"] = round(min(1.0, abs(combined) * 2.0), 4)
                        entry["depth_cues"] = cues
                        entry["calibrated"] = False
                interactions.append(entry)

        # Causal occlusion attribution for unseen tracks that disappeared right next to a visible track.
        for eid in missing_ids:
            t = self.tracks[eid]
            occ_by = t.get("occluded_by")
            if occ_by is None and t["path"]:
                last_box = t["box"]
                last_loc = t["path"][-1][1:3]
                best_occ, best_score = None, 0.0
                nearby = readings
                if index.axis is not None:
                    axis = index.axis
                    # Cover both the last box and the padded-center test.
                    low = min(last_box[axis], last_loc[axis])
                    high = max(last_box[axis] + last_box[axis + 2], last_loc[axis])
                    # Equal scores go to the first detection, independent of track ID.
                    positions = sorted(input_order[i] for i in index.window(low, high))
                    nearby = (readings[i] for i in positions)
                for obs in nearby:
                    ov = iou(last_box, obs["box"])
                    ox, oy, ow, oh = obs["box"]
                    pad = 0.25 * max(ow, oh)
                    inside_pad = (
                        ox - pad <= last_loc[0] <= ox + ow + pad
                        and oy - pad <= last_loc[1] <= oy + oh + pad
                    )
                    if ov > 0.05 or inside_pad:
                        # Prefer higher overlap and closer visible track.
                        closeness = 1.0 - obs["depth"]["relative_depth"]
                        s = ov + (0.20 if inside_pad else 0.0) + 0.10 * closeness
                        if s > best_score:
                            best_score = s
                            best_occ = obs["id"]
                if best_occ is not None:
                    t["occluded_by"] = best_occ
                    occ_by = best_occ
            if occ_by is not None and occ_by in visible_ids:
                interactions.append(
                    {
                        "pair": [occ_by, eid],
                        "relation": "occluding",
                        "front_id": occ_by,
                        "back_id": eid,
                        "back_unseen": True,
                        "calibrated": False,
                    }
                )
        return interactions

    def step(self, number, pts, detections, *, camera_motion=None, depth_m=None):
        """Optionally audit same-frame optical-axis depth registered to the RGB grid."""
        if depth_m is not None:
            from .registered_depth import depth_report, measure_observations

            # Validate and measure before association mutates the tracks. The
            # observations keep detection order. Depth cannot create an identity.
            detections = list(detections)
            fixed = [d["template_id"] for d in detections if d.get("template_id")]
            if len(fixed) != len(set(fixed)):
                raise ValueError("深度核对遇到重复目标编号")
            measures = measure_observations(depth_m, detections, self.width, self.height)
        cam_valid = isinstance(camera_motion, dict) and bool(camera_motion.get("valid"))
        cam_moving = _camera_is_moving(camera_motion)
        readings = self.associate(number, detections, camera_motion=camera_motion)
        native = self.project(number, readings)
        radius_scale = self.priors.get("radius_scale", 1.0) if self.priors else 1.0
        prior_mode = self._prior_preferred_mode()
        for obs in readings:
            eid = obs["id"]
            t = self.tracks[eid]
            loc = center(obs["box"])
            prior = t.get("proposals", {})
            contiguous = bool(t["path"] and t["path"][-1][0] == number - 1)
            prev_loc = t["path"][-1][1:3] if contiguous else None
            last_errs = {}
            if contiguous:
                for name, guess in prior.items():
                    error = math.dist(guess, loc)
                    last_errs[name] = error
                    t["errors"][name] = cred_blend(
                        t["errors"].get(name, error), 0.20 * error, 0.80
                    )
                error = math.dist(t["forecast"], loc)
                obs["verified"] = {
                    "from_frame": t["path"][-1][0],
                    "for_frame": number,
                    "radius_px": t["radius"],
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
                    t["ego_v"] = []
                t.pop("occluded_by", None)
            t.pop("latent_xy", None)
            t.pop("stopped_xy", None)

            score_val = float(obs.get("score", 1.0))
            if contiguous and "score_ema" in t:
                score_ema = cred_blend(t["score_ema"], 0.25 * score_val, 0.75)
            else:
                score_ema = score_val

            depth_info, cur_scale, init_scale, looming = _depth_cue(
                obs["box"],
                self.width,
                self.height,
                t.get("scale"),
                t.get("init_scale"),
                t.get("looming", 0.0),
                contiguous,
            )

            path = (t["path"] + [[number, *loc, pts]])[-8:]
            recent = path[-4:]
            velocities = [
                [b[j] - a[j] for j in (1, 2)] for a, b in zip(recent, recent[1:])
            ]
            vel = (
                [median(v[j] for v in velocities) for j in (0, 1)]
                if velocities
                else [0.0, 0.0]
            )
            last_velocity = velocities[-1] if velocities else [0.0, 0.0]
            if len(velocities) >= 2:
                acc = [velocities[-1][j] - velocities[-2][j] for j in (0, 1)]
                v_mag = max(math.hypot(*last_velocity), math.hypot(*velocities[-2]), 1.0)
                a_mag = math.hypot(*acc)
                if a_mag > 1.5 * v_mag:
                    scale_a = 1.5 * v_mag / a_mag
                    acc = [acc[0] * scale_a, acc[1] * scale_a]
                kinematic = [loc[j] + last_velocity[j] + acc[j] for j in (0, 1)]
            else:
                kinematic = [loc[j] + 0.75 * last_velocity[j] for j in (0, 1)]
            damped = [loc[j] + 0.50 * vel[j] for j in (0, 1)]

            ego_hist = list(t.get("ego_v", [])) if contiguous else []
            if contiguous and prev_loc is not None:
                warped_prev = _apply_camera(prev_loc, camera_motion) if cam_valid else list(prev_loc)
                ego_v_now = [loc[0] - warped_prev[0], loc[1] - warped_prev[1]]
                ego_hist = (ego_hist + [ego_v_now])[-4:]
            ego_vel = (
                [median(v[j] for v in ego_hist) for j in (0, 1)]
                if ego_hist
                else [0.0, 0.0]
            )

            prop = {
                "hold": loc,
                "velocity": [loc[j] + vel[j] for j in (0, 1)],
                "world": native[eid],
                "recent": [loc[j] + 0.75 * last_velocity[j] for j in (0, 1)],
                "kinematic": kinematic,
                "damped": damped,
            }
            if cam_moving:
                ego_hold = _apply_camera(loc, camera_motion)
                if len(ego_hist) >= 2:
                    ego_acc = [ego_hist[-1][j] - ego_hist[-2][j] for j in (0, 1)]
                    ev_mag = max(math.hypot(*ego_hist[-1]), math.hypot(*ego_hist[-2]), 1.0)
                    ea_mag = math.hypot(*ego_acc)
                    if ea_mag > 1.5 * ev_mag:
                        scale_ea = 1.5 * ev_mag / ea_mag
                        ego_acc = [ego_acc[0] * scale_ea, ego_acc[1] * scale_ea]
                    ego_next_local = [loc[j] + ego_hist[-1][j] + ego_acc[j] for j in (0, 1)]
                else:
                    ego_next_local = [loc[j] + ego_vel[j] for j in (0, 1)]
                prop["ego_hold"] = ego_hold
                prop["ego_kinematic"] = _apply_camera(ego_next_local, camera_motion)
            prop = {
                k: _clamp_point(point, self.width, self.height)
                for k, point in prop.items()
            }
            mode = "hold"
            forecast = prop["hold"]
            n_res = len(t["residuals"])
            if n_res >= 3:
                best = min(prop, key=lambda k: t["errors"].get(k, float("inf")))
                best_err = t["errors"].get(best, 0.0)
                hold_err = t["errors"].get("hold", 0.0)
                if best != "hold" and best_err + 0.15 < 0.95 * hold_err:
                    if last_errs.get(best, float("inf")) <= 0.35:
                        mode = best
                        forecast = prop[best]
                    else:
                        cutoff = min(hold_err, 1.35 * best_err + 0.35)
                        tau = max(0.25, 0.45 * best_err)
                        weights = {
                            k: cred_factor(1.0 / tau, max(0.0, t["errors"].get(k, float("inf")) - best_err))
                            for k in prop
                            if k != "hold" and t["errors"].get(k, float("inf")) <= cutoff
                        }
                        wsum = sum(weights.values())
                        if wsum > 0:
                            forecast = _clamp_point(
                                [
                                    sum(w * prop[k][j] for k, w in weights.items()) / wsum
                                    for j in (0, 1)
                                ],
                                self.width,
                                self.height,
                            )
                            mode = "ensemble" if len(weights) >= 2 else best
                        else:
                            mode = best
                            forecast = prop[best]
            elif n_res >= 1 and prior_mode in prop and len(velocities) >= 1:
                # Memory-calibrated fast adaptation: prior proposes, live observation verifies!
                # Requires both live motion evidence and that the prior-preferred mode beats hold.
                pm_err = t["errors"].get(prior_mode, float("inf"))
                hold_err = t["errors"].get("hold", 0.0)
                if pm_err + 0.15 < 0.92 * hold_err:
                    mode = prior_mode
                    forecast = prop[prior_mode]
            elif cam_moving and n_res >= 1:
                # During cold start, only pure camera warp (ego_hold) may fire early;
                # ego_kinematic waits for the standard n_res >= 3 verification gate.
                eh_err = t["errors"].get("ego_hold", float("inf"))
                hold_err = t["errors"].get("hold", 0.0)
                if eh_err + 0.25 < 0.85 * hold_err:
                    mode = "ego_hold"
                    forecast = prop["ego_hold"]

            radius = _error_radius(t["residuals"], obs["box"], radius_scale=radius_scale)
            ego_step = ego_vel if cam_valid else [forecast[0] - loc[0], forecast[1] - loc[1]]
            t.update(
                path=path,
                box=obs["box"],
                forecast=forecast,
                proposals=prop,
                mode=mode,
                radius=round(radius, 4),
                scale=cur_scale,
                init_scale=init_scale,
                looming=looming,
                score_ema=score_ema,
                ego_v=ego_hist,
                ego_step=[round(ego_step[0], 5), round(ego_step[1], 5)],
            )
            obs.update(
                next_xy=t["forecast"],
                radius_px=t["radius"],
                mode=mode,
                evidence=n_res,
                native_next_xy=prop["world"],
                depth=depth_info,
            )
            if cam_valid:
                obs["ego_velocity_px"] = [round(ego_vel[0], 4), round(ego_vel[1], 4)]

        calibrate_radii(number, readings, self.tracks, self.radius_history, self.MAX_GAP)
        observed = {r["id"] for r in readings}
        missing = []
        latent = {}
        for eid in list(self.tracks):
            if eid in observed:
                continue
            gap = number - self.tracks[eid]["path"][-1][0]
            if gap > self.MAX_GAP:
                del self.tracks[eid]
            else:
                missing.append(eid)
        interactions = self._pair_interactions(number, readings, missing)
        for eid in missing:
            t = self.tracks[eid]
            gap = number - t["path"][-1][0]
            expected, _, _, latent_radius = self._latent_prediction(t, gap, camera_motion=camera_motion)
            t["latent_xy"] = expected
            prev_stopped = t.get("stopped_xy") if gap > 1 else t["path"][-1][1:3]
            if prev_stopped is None:
                prev_stopped = t["path"][-1][1:3]
            t["stopped_xy"] = _clamp_point(_apply_camera(prev_stopped, camera_motion), self.width, self.height) if cam_valid else list(prev_stopped)
            latent[eid] = {
                "gap_frames": gap,
                "expected_xy": expected,
                "radius_px": latent_radius,
                "observed": False,
                "occluded_by": t.get("occluded_by"),
                "ego_compensated": bool(cam_moving),
            }
        rec = {
            "n": number,
            "time": pts,
            "objects": readings,
            "unseen": missing,
            "latent": latent,
            "interactions": interactions,
        }
        if depth_m is not None:
            rec["registered_depth"] = depth_report(rec, measures)
        if camera_motion is not None:
            rec["camera"] = camera_motion
        return rec
