"""Optional V6.4 observation filter. Rejection never steers the search arms."""

import base64
import hashlib
import math

import numpy as np

_LOCK = 4
_HOLD = 24
_SHAPE = (10, 10, 6)
_SIZE = math.prod(_SHAPE)


def _edges(frame, box, size=16):
    """Ternary local contrast in BGR, insensitive to a global brightness offset."""
    import cv2

    x, y, w, h = box
    grid = cv2.resize(frame[y:y+h, x:x+w], (size, size), interpolation=cv2.INTER_AREA)
    grid = grid.astype(np.int16)
    delta = np.concatenate((grid[1:-1, 2:] - grid[1:-1, :-2],
                            grid[2:, 1:-1] - grid[:-2, 1:-1]), axis=2)
    return np.where(abs(delta) >= 15, np.sign(delta), 0).astype(np.int8)


def _similarities(reference, field):
    windows = np.lib.stride_tricks.sliding_window_view(field, (10, 10), axis=(0, 1))
    windows = windows.transpose(0, 1, 3, 4, 2)
    dot = (windows * reference).sum(axis=(2, 3, 4))
    norms = np.count_nonzero(reference) * np.count_nonzero(windows, axis=(2, 3, 4))
    return dot / np.sqrt(np.maximum(norms, 1))


def _similarity(reference, field):
    # Allow shifts by up to two grid cells in either direction.
    return float(np.max(_similarities(reference, field)))


class Visibility:
    """Require repeatable texture before trusting a first-frame descriptor."""

    def __init__(self, frame, box):
        self.reference = None
        self.streak = self.held = 0
        if min(box[2:]) >= 16:
            anchor = _edges(frame, box)[2:-2, 2:-2].copy()
            if np.count_nonzero(anchor) >= 0.35 * _SIZE:
                self.reference = anchor

    def absent(self):
        if self.streak == _LOCK and self.held < _HOLD:
            self.held += 1
        else:
            self.streak = self.held = 0

    def check(self, frame, seed, box, score, evidence):
        self._previous = self.streak, self.held
        # cal_online records the two priors, branch IoU, selected route,
        # first-view similarity and slow-prototype similarity. Missing proposals
        # have zero similarity, not evidence of a strong lock on another object.
        recent = evidence[-5:]
        left, right, agreement, route, first, slow = map(float, recent[-1, [0, 1, 2, 6, 7, 8]])
        divergent = (recent[:, 7] < 0.20) & (recent[:, 8] > 0.80)
        uncertain = (recent[:, 6] < 0.20) & (recent[:, 8] < 0.55)
        drift = (score < 0.60 and route < 0.20 and divergent[-1]
                 and np.count_nonzero(divergent) >= 4)
        weak = (score < 0.20 and max(left, right, route) < 0.10 and agreement < 0.30
                and uncertain[-1] and np.count_nonzero(uncertain) >= 4)
        similarity = None
        comparable = self.reference is not None and all(
            0.8 * initial <= actual <= 1.25 * initial
            for initial, actual in zip(seed[2:], box[2:], strict=True)
        )
        if comparable:
            similarity = _similarity(self.reference, _edges(frame, box))
        self.current_similarity = similarity
        if similarity is not None and similarity >= 0.70 and not (weak or drift):
            self.streak = min(_LOCK, self.streak + 1)
            self.held = 0
        elif (self.streak == _LOCK and self.held < _HOLD and similarity is not None
              and similarity < (0.40 if self.held else 0.25)):
            self.held += 1
            return {"reason": "texture_change", "similarity": round(similarity, 6),
                    "held_frames": self.held}
        else:
            self.streak = self.held = 0
        if weak or drift:
            return {"reason": "anchor_drift" if drift else "weak_identity",
                    "support_frames": int(np.count_nonzero(divergent if drift else uncertain)),
                    "branch_scores": [round(left, 6), round(right, 6)],
                    "agreement": round(agreement, 6),
                    "route_score": round(route, 6), "first_similarity": round(first, 6),
                    "slow_similarity": round(slow, 6)}
        return None

    def locate_near(self, frame, seed, point, *, expand=False):
        """Local measurement at the original sampling pitch, at most 49² shifts."""
        if self.reference is None:
            return None
        height, width = frame.shape[:2]
        w, h = map(int, seed[2:])
        span = min(4 if expand else 2, width // w, height // h)
        if span < 2:
            return None
        x = min(width - span * w, max(0, round(point[0]) - span * w // 2))
        y = min(height - span * h, max(0, round(point[1]) - span * h // 2))
        # Remove the same two-cell border as in the seed.
        field = _edges(frame, (x, y, span*w, span*h), size=16*span)[2:-2, 2:-2]
        scores = _similarities(self.reference, field)
        v, u = map(int, np.unravel_index(scores.argmax(), scores.shape))
        best = float(scores[v, u])
        if best < 0.80:
            return None
        scores[max(0, v-2):v+3, max(0, u-2):u+3] = -1
        runner_up = float(scores.max())
        if best - runner_up < 0.20:
            return None
        box = [x + round(u*w/16), y + round(v*h/16), w, h]
        return box, round(best, 6), round(runner_up, 6)

    def discard_conflict(self):
        """A duplicate on another track must not build a texture lock."""
        self.streak, self.held = self._previous
        self.absent()

    def state(self, step, binding=b""):
        reference = b"" if self.reference is None else self.reference.tobytes()
        raw = bytes((self.streak, self.held)) + step.to_bytes(8, "little") + reference
        return {"data": base64.b64encode(raw).decode("ascii"),
                "sha": hashlib.sha256(binding + raw).hexdigest()}

    @classmethod
    def restore(cls, state, step, binding=b""):
        data = state.get("data") if isinstance(state, dict) else None
        if not isinstance(data, str) or len(data) > 816:
            raise ValueError("Invalid visibility checkpoint")
        raw = base64.b64decode(data, validate=True)
        if (len(raw) not in (10, 10 + _SIZE)
                or hashlib.sha256(binding + raw).hexdigest() != state.get("sha")
                or int.from_bytes(raw[2:10], "little") != step):
            raise ValueError("Invalid visibility state or frame index")
        obj = cls.__new__(cls)
        obj.streak, obj.held = raw[:2]
        obj.reference = None
        if len(raw) > 10:
            obj.reference = np.frombuffer(raw, dtype=np.int8, offset=10).reshape(_SHAPE)
            if (np.any(obj.reference < -1) or np.any(obj.reference > 1)
                    or np.count_nonzero(obj.reference) < 0.35 * _SIZE):
                raise ValueError("Invalid texture descriptor")
        if (obj.streak > _LOCK or obj.held > _HOLD or (obj.held and obj.streak != _LOCK)
                or (obj.streak and obj.reference is None) or obj.streak + obj.held > step):
            raise ValueError("Invalid visibility counters")
        return obj
