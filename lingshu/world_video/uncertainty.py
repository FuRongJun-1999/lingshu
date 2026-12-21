"""Causal calibration of the next detected center's empirical error radius."""

import math
from collections import defaultdict

MAX_SCORES = 256
MIN_SCORES = 24


def _basis(box, residuals):
    """A positive scale in pixel coordinates, computed before seeing the next error."""
    size = math.sqrt(max(1.0, *box[2:]))
    if not residuals:
        return "early", size
    mean = sum(residuals) / len(residuals)
    if len(residuals) < 3:
        return "early", (size + mean) / 2
    return "established", math.sqrt(size * max(1.0, mean))


def _estimate(base, count, scale, scores, box):
    if len(scores) < MIN_SCORES:
        return base, {"method": "track", "reason": "not_enough_samples"}
    # One-based finite-sample order statistic targeting 90% coverage.
    rank = math.ceil(0.9 * (len(scores) + 1))
    factor = scores[rank - 1]
    if factor == 0:
        return base, {"method": "track", "reason": "zero_quantile", "rank": rank}
    if not count:
        low, high = max(3.0, base / 4), 1.5 * base
    elif count < 3:
        # Stationary peers must not erase a new track's own measured motion.
        low, high = base, max(1.5 * base, 0.25 * max(box[2:]))
    else:
        low, high = max(2.0, base * 2 / 3), 1.5 * base
    radius = max(low, min(factor * scale, high))
    return round(radius, 4), {"method": "rolling_quantile", "rank": rank,
                              "factor": factor, "bounds_px": [low, high]}


def calibrate_radii(number, objects, tracks, history, max_gap):
    """Resolve all previous forecasts before issuing any new radii.

    Only real, contiguous observations of anonymous tracks can contribute.
    Template trackers have different error sources and keep their own radii.
    """
    updates = defaultdict(list)
    for obj in objects:
        track = tracks[obj["id"]]
        previous = track.pop("radius_basis", None)
        receipt = obj["verified"]
        if obj.get("template_id") or previous is None or receipt is None:
            continue
        phase, scale = previous
        score = receipt["error_px"] / scale
        updates[obj["label"], phase].append((obj["id"], score))

    # One queue per active class and phase. Discard stale evidence and
    # use track order within a frame, independent of the order of detections.
    for label, groups in list(history.items()):
        for phase, group in list(groups.items()):
            if number - group["frame"] > max_gap:
                del groups[phase]
        if not groups:
            del history[label]
    for (label, phase), values in updates.items():
        group = history.setdefault(label, {}).setdefault(phase, {"scores": []})
        new = [value for _, value in sorted(values)]
        group.update(frame=number, scores=(group["scores"] + new)[-MAX_SCORES:])

    ordered = {}
    for obj in objects:
        if obj.get("template_id"):
            continue
        track = tracks[obj["id"]]
        phase, scale = _basis(obj["box"], track["residuals"])
        track["radius_basis"] = [phase, scale]
        key = obj["label"], phase
        if key not in ordered:
            group = history.get(key[0], {}).get(phase, {})
            ordered[key] = sorted(group.get("scores", ()))
        scores = ordered[key]
        base = obj["radius_px"]
        radius, evidence = _estimate(base, len(track["residuals"]), scale, scores, obj["box"])
        obj["radius_evidence"] = dict(evidence, phase=phase, scale=scale, samples=len(scores),
                                      track_radius_px=base)
        obj["radius_px"] = track["radius"] = radius
