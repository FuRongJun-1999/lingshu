"""Frame-local geometry and optional one-to-one assignment for anonymous boxes."""

import math
from collections import Counter
from typing import NamedTuple

from .geometry import center, iou

# Leaving a detection unassigned must be cheaper than forcing a weak identity.
NEW_TRACK_COST = 1.5
OVERLAP_WEIGHT = 0.65
STOP_PENALTY = 0.65
RETRACE_PENALTY = 1.25


class Match(NamedTuple):
    gap: int
    stopped: bool
    distance: float
    overlap: float
    size_penalty: float
    forward_cost: float | None = None

    @property
    def age_penalty(self):
        return min(0.5, 0.05 * (self.gap - 1))

    @property
    def cost(self):
        iou_distance = 1.0 - self.overlap
        return (
            self.distance
            + OVERLAP_WEIGHT * iou_distance
            + (STOP_PENALTY if self.stopped else 0.0)
            + (RETRACE_PENALTY if self.forward_cost is not None else 0.0)
            + self.size_penalty
            + self.age_penalty
        )

    def evidence(self):
        data = {
            "source": "stopped" if self.stopped else "motion",
            "unseen_frames": self.gap - 1,
            "distance": round(self.distance, 5),
            "iou": round(self.overlap, 5),
            "size_penalty": round(self.size_penalty, 5),
            "age_penalty": round(self.age_penalty, 5),
            "cost": round(self.cost, 5),
        }
        if self.forward_cost is not None:
            data.update(source="retrace", forward_cost=round(self.forward_cost, 5),
                        retrace_penalty=RETRACE_PENALTY)
        return data


def search_radii(w, h, gap):
    growth = 1.25 + 0.12 * gap
    return max(18.0, w * growth), max(18.0, h * growth)


def measure(box, point, projected, expected, gap, *, stopped=False):
    """Compare a box with one motion hypothesis, keeping the two axes separate."""
    w, h = projected[2:]
    if min(w, h, box[2], box[3]) <= 0:
        return None
    dx, dy = point[0] - expected[0], point[1] - expected[1]
    rx, ry = search_radii(w, h, gap)
    # A tall box is not evidence for a large sideways jump between adjacent
    # frames. After a gap allow the original search radius in either direction.
    radius = max(rx, ry)
    gate = math.hypot(dx / rx, dy / ry) if gap == 1 else math.hypot(dx / radius, dy / radius)
    # Fractional coordinates can make the overlap of identical boxes exceed
    # one by a few ulps. Their cost must still be zero, never a missing edge.
    overlap = min(iou(box, projected), 1.0)
    if gate >= 1.0 and overlap <= 0.04:
        return None
    distance = math.hypot(dx / radius, dy / radius) if gap == 1 else gate
    size_agreement = (min(w, box[2]) / max(w, box[2])) * (min(h, box[3]) / max(h, box[3]))
    return Match(gap, stopped, distance, overlap, 1.0 - size_agreement)


def consider_retraces(matches, tracks, detections):
    """Reconsider an isolated rejected edge on a direct return to a measured position."""
    weak = [
        (key, match) for key, match in matches.items()
        if match.gap == 1 and match.cost >= NEW_TRACK_COST and match.size_penalty <= 0.1
    ]
    if not weak:
        return
    # Count even rejected edges. A reversal must never compete with another
    # association or weaken the normal geometry and no-match gates.
    per_track = Counter(t for t, _ in matches)
    per_detection = Counter(j for _, j in matches)
    for (t, j), forward in weak:
        if per_track[t] != 1 or per_detection[j] != 1:
            continue
        path = tracks[t]["path"]
        if (len(path) < 3 or path[-1][0] - path[-2][0] != 1
                or path[-2][0] - path[-3][0] != 1):
            continue
        a, b, c = (point[1:3] for point in path[-3:])
        velocity = [c[k] - b[k] for k in (0, 1)]
        speed = math.hypot(*velocity)
        previous = [b[k] - a[k] for k in (0, 1)]
        # Uniform axial motion on integer pixels can alternate between two
        # adjacent displacements. Do not extend this allowance to a turn.
        quantized = (all(x == round(x) for point in (a, b, c) for x in point)
                     and any(velocity[k] == previous[k] == 0 for k in (0, 1))
                     and sum(u * v for u, v in zip(velocity, previous)) > 0)
        tolerance = max(1.0 if quantized else 0.0, 0.1 * speed)
        if speed < 1 or math.dist(velocity, previous) > tolerance:
            continue
        box = detections[j]["box"]
        last = tracks[t]["box"]
        point = center(box)
        if math.dist(point, b) > 0.1 * speed or iou(box, last) <= 0.04:
            continue
        # Require a full step back to the penultimate observation, using
        # the last measured size. A merely slower forward step does not count.
        w, h = last[2:]
        prior = [b[0] - w / 2, b[1] - h / 2, w, h]
        reverse = measure(box, point, prior, b, 1)
        if reverse is not None and reverse.overlap >= 0.9:
            candidate = reverse._replace(forward_cost=forward.cost)
            if candidate.cost < NEW_TRACK_COST:
                matches[t, j] = candidate


def _minimum_columns(costs):
    """Rectangular Hungarian assignment. Return one column per row (rows <= columns)."""
    n, m = len(costs), len(costs[0])
    # Column zero is the root of each alternating tree. Potentials keep
    # reduced costs nonnegative while we find an unused column.
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    owner, parent = [0] * (m + 1), [0] * (m + 1)
    for row in range(1, n + 1):
        owner[0] = row
        slack = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        col = 0
        while owner[col]:
            used[col] = True
            i = owner[col]
            delta, next_col = math.inf, 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                reduced = costs[i - 1][j - 1] - u[i] - v[j]
                if reduced < slack[j]:
                    slack[j], parent[j] = reduced, col
                if slack[j] < delta:
                    delta, next_col = slack[j], j
            for j in range(m + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            col = next_col
        while col:
            prev = parent[col]
            owner[col] = owner[prev]
            col = prev
    return [(i - 1, j - 1) for j, i in enumerate(owner[1:], 1) if i]


def assign(costs):
    """Minimize matching cost with a fixed cost for starting a new track.

    Only eligible, strictly cheaper links have positive savings. A missing
    edge in the rectangular problem therefore has zero savings and can be
    discarded after solving. Ties use sorted track IDs and detection indices.
    """
    choices = {}
    for (track, index), cost in costs.items():
        if 0.0 <= cost < NEW_TRACK_COST:
            choices.setdefault(index, {})[track] = cost
    local = {j: min(row, key=lambda t: (row[t], t)) for j, row in choices.items()}
    if len(set(local.values())) == len(local):
        return local
    tracks = sorted({t for row in choices.values() for t in row})
    indices = sorted(choices)
    matrix = [[choices[j].get(t, NEW_TRACK_COST) for t in tracks] for j in indices]
    if len(indices) <= len(tracks):
        pairs = _minimum_columns(matrix)
    else:
        pairs = [(j, i) for i, j in _minimum_columns(list(zip(*matrix)))]
    return {indices[i]: tracks[j] for i, j in pairs if matrix[i][j] < NEW_TRACK_COST}
