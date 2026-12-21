"""Short-horizon decisions on the calibrated marker plane, from observed positions only."""

import math

from lingshu.world.scene_simulator import ACTION_NAMES
from lingshu.world.seven_layer_loop import ActionDecision

from .marker_sensor import BODY_SIZE, HEIGHT, RING_WIDTH, TARGET_SIZE, WIDTH

HORIZON = 4
HISTORY = 24


def _project(camera, position, size):
    point = camera.project(position, WIDTH, HEIGHT)
    if point is None:
        return None
    x, y = map(round, point)
    r = size // 2
    if not (r < x < WIDTH - r and r < y < HEIGHT - r):
        return None
    return x, y


def visible_pixels(camera, body, target):
    """Count body pixels outside the forecast ring, including its empty center."""
    b = _project(camera, body, BODY_SIZE)
    t = _project(camera, target, TARGET_SIZE)
    if b is None or t is None:
        return None

    def overlap(size):
        side = (BODY_SIZE + size) // 2
        return math.prod(max(0, min(BODY_SIZE, size, side - abs(x - y))) for x, y in zip(b, t))

    return BODY_SIZE ** 2 - overlap(TARGET_SIZE) + overlap(TARGET_SIZE - 2 * RING_WIDTH)


def _positions(history, target, frame):
    """Only the consecutive suffix of this track is usable for local transitions."""
    points = []
    for entry in reversed(history[-HISTORY:]):
        observation = entry["entities"].get(target)
        if observation is None or entry["tick"] != frame + 1 - len(points):
            break
        points.append(tuple(round(x, 4) for x in observation["pos"]))
    return points[::-1]


def _fit_motion(points, pixel):
    """Longest recent straight segment consistent with one pixel of rounding."""
    if len(points) < 3:
        return None
    axes = [k for k in (0, 2) if points[-1][k] != points[-2][k]]
    if len(axes) != 1:
        return None
    axis = axes[0]
    direction = points[-1][axis] - points[-2][axis]
    samples = [points[-1][axis] / pixel]
    for point in points[-2::-1]:
        start = point[axis] / pixel
        if point[2 - axis] != points[-1][2 - axis] or (samples[-1] - start) * direction <= 0:
            break
        slope = (samples[0] - start) / len(samples)
        if any(abs(v - (samples[0] - i * slope)) > 1 for i, v in enumerate(samples)):
            break
        samples.append(start)
    if len(samples) < 3:
        return None
    # Least squares with sample times 0, -1, -2, ... in pixel coordinates.
    length = len(samples)
    mid = (length - 1) / 2
    velocity = sum((mid - i) * x for i, x in enumerate(samples)) / sum(
        (mid - i) ** 2 for i in range(length))
    origin = sum(samples) / length + mid * velocity
    return {"axis": axis, "samples": length, "origin": origin * pixel,
            "velocity": velocity * pixel, "pixel_size": pixel}


def _forecast(points, frame, pixel):
    # Use past continuations only when they agree. An observed transition
    # takes precedence over traversing a previously sampled segment in reverse.
    forward, backward = {}, {}
    for i, (a, b, c) in enumerate(zip(points, points[1:], points[2:])):
        end = frame - len(points) + i + 3
        forward.setdefault((a, b), {}).setdefault(c, []).append(end)
        backward.setdefault((c, b), {}).setdefault(a, []).append(end)
    fit = _fit_motion(points, pixel)
    b = points[-1]
    a = points[-2] if len(points) > 1 else b
    forecasts = []
    for step in range(1, HORIZON + 1):
        options = forward.get((a, b)) or backward.get((a, b), {})
        examples = []
        if len(options) == 1:
            c, examples = next(iter(options.items()))
            basis = "observed_transition" if (a, b) in forward else "reverse_hypothesis"
            fit = None
        elif fit:
            value = fit["origin"] + fit["velocity"] * step
            c = list(b)
            c[fit["axis"]] = round(value / pixel) * pixel
            c = tuple(c)
            basis = "fitted_velocity"
        else:
            c = tuple(2 * v - u for u, v in zip(a, b))
            basis = "hold" if a == b else "velocity"
        reading = {"for_frame": frame + step, "position": list(c), "basis": basis,
                   "example_end_frames": examples}
        if fit:
            reading["motion_fit"] = fit
        forecasts.append(reading)
        a, b = b, c
    return forecasts


def _reachable(body, point, steps):
    delta = [abs(y - x) for x, y in zip(body, point)]
    return sum(delta) <= steps and all(round(d) == d for d in delta)


def _choose(body, points, forecasts, candidates, size):
    """Preserve the last lateral step to avoid occluding the observer prematurely."""
    current = points[-1]
    nxt = forecasts[0]["position"]
    if len(points) == 1 or current == points[-2]:
        choice = min(candidates, key=lambda a: round(math.dist(candidates[a], current), 4))
        return choice, "current_position", current
    moving = [axis for axis in (0, 2) if current[axis] != points[-2][axis]]
    if len(moving) != 1:
        choice = min(candidates, key=lambda a: round(math.dist(candidates[a], nxt), 4))
        return choice, "diagonal_step", nxt
    along = moving[0]
    across = 2 - along

    def step(axis, goal):
        if goal == body[axis]:
            return "stay"
        return min(candidates, key=lambda a: (abs(candidates[a][axis] - goal), a != "stay"))

    lateral = abs(current[across] - body[across])
    if lateral > 1:
        return step(across, current[across]), "approach_lane", current
    if lateral == 0 and not _reachable(body, nxt, 1):
        value = body[across] + (1 if body[across] < size / 2 else -1)
        return step(across, value), "leave_lane", None
    for k, prediction in enumerate(forecasts, 1):
        point = prediction["position"]
        if _reachable(body, point, k):
            axis = across if k == 1 and point[across] != body[across] else along
            return step(axis, point[axis]), "meet", point

    # Reverse motion is a fallback staging point, never a predicted observation.
    speed = current[along] - points[-2][along]
    for k in range(1, HORIZON + 1):
        point = list(current)
        point[along] -= k * speed
        if _reachable(body, point, k):
            return step(along, point[along]), "allow_return", point
    previous = [p for p in points if _reachable(body, p, math.inf)]
    if previous:
        point = min(previous, key=lambda p: abs(p[along] - body[along]))
        return step(along, point[along]), "past_position", point
    return "stay", "wait", None


def plan_intercept(history, frame, actor, target, camera, size):
    """Replan from the current exposure. No scene poses, path or visibility schedule."""
    points = _positions(history, target, frame)
    body_reading = history[-1]["entities"].get(actor) if history else None
    if not points or body_reading is None:
        return None
    body = [round(x, 4) for x in body_reading["pos"]]
    pixel = round(camera.depth_of(points[-1]) / camera.focal(WIDTH), 10)
    forecasts = _forecast(points, frame, pixel)
    nxt = forecasts[0]["position"]
    candidates = {a: ActionDecision.predict_self(body, a, 1.0, size) for a in ACTION_NAMES}
    pixels = {a: visible_pixels(camera, p, nxt) for a, p in candidates.items()}
    proposed, rule, point = _choose(body, points, forecasts, candidates, size)
    action, reason = proposed, rule
    clear = [a for a, count in pixels.items() if count == BODY_SIZE ** 2]
    if len(points) == 1 and frame > 0 and math.dist(body, points[-1]) <= 2:
        # Near a reappearing target, take a second reading before closing.
        action, reason = "stay", "reobserve"
    elif rule in ("past_position", "wait") and len(points) >= HORIZON and clear:
        # No exact meeting or return in sight. Try a fully visible near pass.
        best = min(clear, key=lambda a: math.dist(candidates[a], nxt))
        if math.dist(candidates[best], nxt) <= 1:
            action, reason = best, "near"
    if action not in clear and clear:
        action = min(clear, key=lambda a: math.dist(candidates[a], nxt))
        reason = "preserve_visibility"
    return {"from_frame": frame, "for_frame": frame + 1, "target_track": target,
            "observed_body": body, "observed_target": list(points[-1]),
            "history_start": frame + 1 - len(points), "forecasts": forecasts,
            "rule": reason, "proposal_rule": rule, "waypoint": list(point) if point is not None else None,
            "proposed_action": proposed, "body_pixels_by_action": pixels,
            "action": action, "predicted_body": candidates[action]}


def verify_intercept(plan, view):
    """Settle only the first step against new pixels. The other steps are hypothetical."""
    result = {"target_error": None, "body_error": None, "pixel_error": None}
    if (view["frame"] != plan["for_frame"] or view["target_track"] != plan["target_track"]
            or view["action"] != plan["action"] or view["marker_evidence"].get("frame") != view["frame"]):
        return result
    if view["body_position"] is not None:
        result["body_error"] = round(math.dist(plan["predicted_body"], view["body_position"]), 4)
    if view["target_position"] is None:
        return result
    point = plan["forecasts"][0]["position"]
    result["target_error"] = round(math.dist(point, view["target_position"]), 4)
    evidence = view["marker_evidence"]
    predicted = plan["body_pixels_by_action"][plan["action"]]
    if predicted is not None and evidence.get("body_status") in ("partial", "observed"):
        result["pixel_error"] = evidence["body_pixels"] - predicted
    return result
