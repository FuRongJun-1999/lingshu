"""Conservative duplicate-lock rejection for independent, fixed-ID ROI trackers."""

import math
from collections import Counter
from typing import NamedTuple

from .geometry import center, iou


class _Motion(NamedTuple):
    # Distances are in box widths horizontally and box heights vertically.
    score: float
    gap: int
    step: float
    speed: float
    prediction_error: float
    velocity_change: float

    def continuous(self):
        return self.gap == 1 and self.score >= 0.6 and self.prediction_error <= 0.25

    def jumped(self):
        # A fast reversal can miss a velocity forecast by twice the speed.
        # Demand an exceptional displacement even under the stopped hypothesis.
        return (self.step >= self.gap * max(1.25, 2 * self.speed + 0.5)
                and self.prediction_error >= 1.25 * self.gap)


def _motion(reading, track, number):
    path = track.get("path", ())
    score = reading.get("score")
    if len(path) < 3 or score is None or not 0 <= score <= 1:
        return None
    a, b, c = path[-3:]
    gap = number - c[0]
    if not (1 <= gap <= 3 and c[0] - b[0] == b[0] - a[0] == 1):
        return None
    box = reading["box"]
    old = track["box"]
    # Clipping, rapid zoom or a scale change also make these tests unreliable.
    if any(not (0 < 0.75 * old[k] <= box[k] <= old[k] / 0.75) for k in (2, 3)):
        return None
    w, h = (max(old[k], box[k], 8) for k in (2, 3))

    def delta(p, q):
        return (p[0] - q[0]) / w, (p[1] - q[1]) / h

    velocity = delta(c[1:3], b[1:3])
    change = math.dist(velocity, delta(b[1:3], a[1:3]))
    if not change <= 0.25:
        return None
    point = center(box)
    step = delta(point, c[1:3])
    error = math.dist(step, [v * gap for v in velocity])
    if gap > 1:
        # A rejected observation itself creates a gap. Only continue rejecting
        # when the world's camera-adjusted latent position also remains far away.
        latent = track.get("latent_xy")
        if latent is None or not math.hypot(*delta(point, latent)) >= 1.25 * gap:
            return None
    result = _Motion(float(score), gap, math.hypot(*step), math.hypot(*velocity), error, change)
    return result if all(map(math.isfinite, result)) else None


def resolve_conflicts(readings, tracks, number, initial_boxes):
    """Return accepted readings in input order and deterministic rejection receipts.

    No tracker state is changed. A real crossing can yield identical boxes.
    A rejection needs both a discontinuity and one unambiguous, higher-scoring
    peer with continuous motion. Only that latter group can suppress anything.
    """
    if len(readings) < 2 or number < 3 or not initial_boxes:
        return readings, []
    seeds = {f"T{i:05d}": box for i, box in enumerate(initial_boxes, 1)}
    counts = Counter(r.get("template_id") for r in readings)
    stable, jumps = {}, {}
    for reading in readings:
        tid = reading.get("template_id")
        if counts[tid] != 1 or tid not in seeds or tid not in tracks:
            continue
        motion = _motion(reading, tracks[tid], number)
        if motion is None:
            continue
        if motion.continuous():
            stable[tid] = (reading["box"], motion)
        elif motion.jumped():
            jumps[tid] = (reading["box"], motion)

    rejected = set()
    decisions = []
    for tid, (box, motion) in sorted(jumps.items()):
        peers = [(key, iou(box, other)) for key, (other, _) in stable.items()]
        matches = [(key, overlap) for key, overlap in peers if overlap >= 0.9]
        if len(matches) != 1:
            continue
        key, overlap = matches[0]
        winner = stable[key][1]
        if winner.score - motion.score < 0.15 or iou(seeds[tid], seeds[key]) > 0:
            continue
        rejected.add(tid)
        decisions.append({
            "suppressed": tid,
            "kept": key,
            "reason": "duplicate_lock_motion_jump",
            "iou": overlap,
            "suppressed_box": list(box),
            "suppressed_evidence": motion._asdict(),
            "kept_evidence": winner._asdict(),
        })
    return [r for r in readings if r.get("template_id") not in rejected], decisions


def separate_targets(frame, readings, tracks, number, trackers):
    """Resolve a collision only against a unique, currently matching peer.

    Use a bounded search around the previous measurement or the collision.
    No latent point or previously rejected box can become an observation.
    All replacements are checked together before committing any of them.
    """
    if not readings or number < 3:
        return readings, []
    live = {r["template_id"]: r for r in readings}
    matches = {key: r for key, r in live.items() if trackers[key].visibility.streak}
    if not matches:
        return readings, []
    proposals, duplicates = {}, {}
    for tid, tracker in trackers.items():
        gate = tracker.visibility
        if tid in matches or gate.reference is None:
            continue
        r = live.get(tid) or tracker.rejection
        if not r or (tid not in live and r["reason"] != "texture_change"):
            continue
        peers = [key for key in matches if iou(matches[key]["box"], r["box"]) >= 0.45]
        if len(peers) != 1:
            continue
        owner = peers[0]
        if iou(tracker.roi, trackers[owner].roi) > 0:
            continue
        overlap = iou(matches[owner]["box"], r["box"])
        similarity = gate.current_similarity
        if tid in live and overlap >= 0.85 and similarity is not None and similarity < 0.25:
            duplicates[tid] = dict(reason="duplicate_texture", kept=owner, suppressed=tid,
                                   box=r["box"], score=r["score"], iou=overlap,
                                   similarity=round(similarity, 6),
                                   peer_similarity=round(trackers[owner].visibility.current_similarity, 6))
        previous = tracks.get(tid)
        recent = (previous and previous["path"][-1][0] == number - 1
                  and iou(previous["box"], matches[owner]["box"]) < 0.30)
        point = center(previous["box"] if recent else r["box"])
        hit = gate.locate_near(frame, tracker.roi, point, expand=not recent)
        if hit is None:
            continue
        box, score, other = hit
        if iou(box, r["box"]) >= 0.30 or any(
                iou(box, obj["box"]) > 0.05 for key, obj in live.items() if key != tid):
            continue
        receipt = dict(reason="distinct_texture", peer=owner, original_box=r["box"],
                       original_score=r["score"], similarity=score, runner_up=other)
        proposals[tid] = dict(template_id=tid, tracker_backend=tracker.version, label="target",
                              box=box, score=score, accepted=True, relocalization=receipt)
    for key, item in proposals.items():
        if not any(iou(item["box"], other["box"]) > 0.05
                   for peer, other in proposals.items() if peer != key):
            live[key] = item
            duplicates.pop(key, None)
    return [live[k] for k in trackers if k in live and k not in duplicates], list(duplicates.values())
