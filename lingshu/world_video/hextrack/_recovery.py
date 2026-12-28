"""Causal single-object recovery. No reference updates from search probes."""

import base64
import hashlib
import struct

import numpy as np

from ._control import IdentityMemory, MotionTrack, context, fresh, read_view

_SEARCH_AFTER = 12
_HEADER = struct.Struct("<QQBBB")
_TEXTURE = 32 * 32
_DESCRIPTOR = 160
_PROTO_OFFSET = _HEADER.size + _TEXTURE
_BOX_OFFSET = _PROTO_OFFSET + _DESCRIPTOR * 4


def _valid(box, shape):
    return (np.isfinite(box).all() and min(box[:2]) >= 0 and min(box[2:]) > 0
            and np.all(box[:2] + box[2:] <= shape))


def _gray(frame):
    import cv2

    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _template(frame, box):
    import cv2

    x, y, w, h = box
    if min(w, h) < 16:
        return np.zeros((32, 32), np.uint8)
    return cv2.resize(_gray(frame[y:y+h, x:x+w]), (32, 32), interpolation=cv2.INTER_AREA)


def _unique(gray, template, wh):
    """Two disjoint high peaks are evidence against a unique identity."""
    import cv2

    w, h = wh
    ref = cv2.resize(template, (w, h))
    scores = cv2.matchTemplate(gray, ref, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    if peak < .78:
        return None, False
    scores[max(0, y-h//2):y+h//2+1, max(0, x-w//2):x+w//2+1] = -1
    return np.float32([x, y, w, h]), peak - scores.max() < .10


def _motion(gray, previous, wh):
    """Isolated *new* contrast, discounting changes inside textured clutter."""
    import cv2

    w, h = (max(3, round(float(d) * .4)) for d in wh)
    # Use the same isotropic smoothing radius along both axes.
    contrast = cv2.absdiff(gray, cv2.blur(gray, (h, h)))
    signal = cv2.min(contrast, cv2.absdiff(gray, previous))
    inside = cv2.blur(signal, (w, h)).astype(np.float32)
    outside = cv2.blur(contrast, (2*w, 3*h)).astype(np.float32)
    _, peak, _, point = cv2.minMaxLoc(inside / (outside + 7))
    return np.float32(point) * 2 if peak >= .93 else None


def _recenter(pair, box, velocity):
    """Restore immutable search keys, discarding local motion and stale views."""
    for arm in (pair.a, pair.b):
        arm.wh = box[2:].copy()
        arm.c = box[:2] + .5 * arm.wh
        arm.velocity = velocity.clip(-arm.wh * .64, arm.wh * .64)
        arm.pending = None
        arm.lost = arm.updates = arm.protected = 0
        arm.streak = 1
        arm.last = box.copy()
        arm.last_update = arm.last_safe = arm.index
        arm.memory = arm.anchor.copy()
        arm.safe = arm.anchor.copy()
        arm.mb = arm.ma.copy()
        arm.ms = arm.ma.copy()
        arm.idm = arm.id0.copy()
        arm.ids = arm.id0.copy()
        arm.recent_geometry = fresh()
        arm.memory_net = IdentityMemory(arm.memory_net.v[0])
    # Keep lengths and clocks for the controller's fixed-size restore contract.
    pair.policy.motion.fill(0)
    pair.policy.evidence.fill(0)


class Recovery:
    """Keep the first view and one corroborated appearance outside both arms."""

    def __init__(self, frame, seed, arm):
        self.texture = _template(frame, seed)
        self.prototype = arm.memory_net.v[0].copy()
        self.gap = 0
        self.substitution = False
        self.pending = self.previous = None

    def _probe(self, frame, engine, arm, point):
        # Use a disposable arm so even the proposal's boundary taps cannot
        # mutate the live branch until a second frame confirms the candidate.
        probe = MotionTrack(arm.profile, arm.extent, arm.seed, arm.anchor)
        req = (point, context(probe.wh) * 2.3, arm.anchor, arm.ma, arm.anchor, arm.ma, 2)
        item = probe.propose(req, engine._estimate(frame, req, False))
        box, _, strength, _, _, presence = item[:6]
        if strength < .16 or presence < .70:
            return None
        return box

    def step(self, frame, pair, engine, pixels, box, score, reason, visibility):
        import cv2

        arm = pair.a
        ev = pair.policy.evidence[-1]
        agreement, first, slow = map(float, ev[[2, 7, 8]])
        wh = np.rint(arm.seed[2:]).astype(int)
        # Square neural crops contain too little foreground for thin targets.
        # Keep the V6.4 decision for tiny, large or elongated initial regions.
        if min(wh) < 16 or max(wh) > min(128, 3 * min(wh)):
            return None, False
        if reason and reason["reason"] == "texture_change":
            self.substitution = True
        if self.substitution and box is not None and reason is None:
            if ((visibility.current_similarity or 0) >= .65
                    or (visibility.current_similarity is None and first > .75
                        and agreement > .65 and score > .8)):
                self.substitution = False
        accepted = box is not None and reason is None
        suspect = (not accepted or self.substitution or score < .25
                   or (first < .55 and slow - first > .34))
        gray = None
        candidate = None
        if (self.gap >= _SEARCH_AFTER and visibility.reference is not None
                and (not suspect or self.substitution or self.pending is not None or self.gap % 4 == 0)
                and self.texture.std() > 12):
            gray = _gray(frame)
            candidate, ambiguous = _unique(gray, self.texture, tuple(wh))
            if ambiguous:
                self.pending = self.previous = None
                self.gap += 1
                return None, True
        if not suspect and self.gap < _SEARCH_AFTER:
            self.gap = 0
            if score > .85 and first > .6 and agreement > .7 and pair.index % 8 == 0:
                # cal_online column 4 identifies the secondary route. The
                # blended route uses the primary's evidence. Slot 4 holds
                # the current descriptor only if this arm produced a box.
                memory = (pair.b if ev[4] else pair.a).memory_net
                if memory.time == pair.index and memory.v[4] @ memory.v[0] > .6:
                    self.prototype = memory.v[4].copy()
            return None, False

        if not suspect and (first >= .55 or score > .8):
            self.gap = 0
            self.pending = self.previous = None
            return None, False
        self.gap += 1
        if self.gap < _SEARCH_AFTER:
            return None, self.substitution

        # Slowly adapting models can lock to a static distractor for
        # hundreds of frames. Demand a persistent identity split *and*
        # a severe mismatch in either shape or initial identity.
        hold = self.substitution
        if accepted and first < .5 and slow > .9 and score < .8:
            aspect = (box[2] / box[3]) / (wh[0] / wh[1])
            recent = pair.policy.evidence[-16:]
            split = recent[:, 8] - recent[:, 7]
            mismatch = first < .2 or max(aspect, 1 / aspect) > 1.8
            if mismatch and np.count_nonzero(split > .35) >= 12:
                hold = True
            if first < .32 and ev[6] < .1 and np.count_nonzero(split > .6) >= 12:
                hold = True
        if candidate is None and not self.substitution and visibility.reference is not None:
            if gray is None:
                gray = _gray(frame)
            small = cv2.resize(gray, (gray.shape[1]//2, gray.shape[0]//2),
                               interpolation=cv2.INTER_AREA)
            previous, self.previous = self.previous, small
            if self.pending is not None:
                point = self.pending[:2] + .5 * self.pending[2:]
                candidate = self._probe(frame, engine, arm, point)
            elif previous is not None and self.gap % 2 == 0:
                point = _motion(small, previous, wh)
                if point is not None:
                    candidate = self._probe(frame, engine, arm, point)
        else:
            self.previous = None
        prior, self.pending = self.pending, None
        if candidate is None or not _valid(candidate, arm.extent):
            return None, hold
        view = pixels(read_view(frame, candidate))
        desc = engine.appearance.run(None, {"image": view, "reference": arm.reference})[0][0][8:]
        base = float(arm.memory_net.v[0] @ desc)
        sim = .7 * base + .3 * float(self.prototype @ desc)
        if not (base >= .48 and sim >= .55):
            return None, hold
        if prior is not None:
            velocity = candidate[:2] - prior[:2] + .5 * (candidate[2:] - prior[2:])
            if (np.max(abs(velocity) / candidate[2:]) < 1.1
                    and np.max(abs(prior[2:] / candidate[2:] - 1)) < .35):
                _recenter(pair, candidate, velocity)
                self.gap = 0
                self.previous = None
                self.substitution = False
                return (candidate, min(1., sim)), False
        self.pending = candidate.copy()
        return None, hold

    def state(self, step, binding):
        flags = _HEADER.pack(step, self.gap, self.substitution,
                             self.pending is not None, self.previous is not None)
        raw = flags + self.texture.tobytes() + self.prototype.astype("<f4").tobytes()
        if self.pending is not None:
            raw += self.pending.astype("<f4").tobytes()
        if self.previous is not None:
            raw += self.previous.tobytes()
        return {"data": base64.b64encode(raw).decode("ascii"),
                "sha": hashlib.sha256(binding + raw).hexdigest()}

    @classmethod
    def restore(cls, state, step, binding, shape):
        data = state.get("data") if isinstance(state, dict) else None
        if not isinstance(data, str) or len(data) > 180000:
            raise ValueError("Invalid recovery checkpoint")
        raw = base64.b64decode(data, validate=True)
        if len(raw) < _HEADER.size or hashlib.sha256(binding + raw).hexdigest() != state.get("sha"):
            raise ValueError("Invalid recovery digest")
        obj = cls.__new__(cls)
        index, obj.gap, blocked, pending, previous = _HEADER.unpack_from(raw)
        if max(blocked, pending, previous) > 1 or (blocked and not obj.gap):
            raise ValueError("Invalid recovery flags")
        obj.substitution = bool(blocked)
        w, h = shape
        offset = _BOX_OFFSET + 16 * pending
        size = offset + previous * (w // 2) * (h // 2)
        if (index != step or obj.gap > step or len(raw) != size
                or ((pending or previous) and obj.gap < _SEARCH_AFTER)):
            raise ValueError("Invalid recovery state")
        obj.texture = np.frombuffer(raw, np.uint8, _TEXTURE, _HEADER.size).reshape(32, 32)
        obj.prototype = np.frombuffer(raw, "<f4", _DESCRIPTOR, _PROTO_OFFSET)
        if not abs(np.linalg.norm(obj.prototype) - 1) < .01:
            raise ValueError("Invalid identity prototype")
        obj.pending = obj.previous = None
        if pending:
            box = np.frombuffer(raw, "<f4", 4, _BOX_OFFSET)
            if not _valid(box, shape):
                raise ValueError("Invalid pending recovery")
            obj.pending = box
        if previous:
            obj.previous = np.frombuffer(raw, np.uint8, offset=offset).reshape(h//2, w//2)
        return obj
