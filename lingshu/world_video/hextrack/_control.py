"""Online causal controller for HexTrack. Pixels and frame-zero xywh only. No truth in state."""

import base64
import hashlib
import math
from functools import lru_cache

import numpy as np

from ...world.time_core import cred_step
from ._codec import controller as _controller


def grid(n):
    t = (np.arange(n, dtype=np.float32) + 0.5) / n
    return np.stack(np.meshgrid(t, t), -1).reshape(-1, 2)


XY = grid(28)
REF = grid(8) - 0.5 - 15 / 256
WIN = np.sin(np.pi * XY).prod(1) ** 2
D = np.max(abs(XY[:, None, :] - XY[None, :, :]), axis=2)
NEAR = [np.flatnonzero(r < 0.06) for r in D]
FAR = D > 0.13
del D


def context(wh):
    a, b = map(float, wh)
    return max(10.0, math.sqrt((1.5 * a + 0.5 * b) * (1.5 * b + 0.5 * a)))


def mask(wh):
    return (
        ((wh / context(wh) * 0.5 - abs(REF)) * 8 + 0.65).clip(0.01, 1.0).prod(-1)
    ).astype(np.float32)


def region(frame, c, side, n):
    a = side / n
    m = np.float32(
        [[a, 0, c[0] - 0.5 - a * (n - 1) / 2], [0, a, c[1] - 0.5 - a * (n - 1) / 2]]
    )
    import cv2

    return cv2.warpAffine(
        frame,
        m,
        (n, n),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def quote(frame, roi):
    return region(frame, roi[:2] + 0.5 * roi[2:], context(roi[2:]), 128)


def face(frame, roi):
    return region(frame, roi[:2] + 0.5 * roi[2:], context(roi[2:]) * 1.14, 160)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -32.0, 32.0)))


def xywh(pos, wh):
    return np.concatenate((pos - 0.5 * wh, wh)).astype(np.float32)


# zoom, window, size smoothing, center velocity, refresh period, gap search, verifier, evidence threshold
PROFILES = {
    "base": (2.10, 0.29, 0.46, 0.36, 0, False, False, 0.13),
    "near": (2.02, 0.30, 0.50, 0.39, 5, False, False, 0.12),
    "fast": (2.22, 0.23, 0.40, 0.51, 6, True, False, 0.16),
    "dual": (2.12, 0.26, 0.46, 0.42, 5, True, True, 0.163),
    "steady": (1.97, 0.34, 0.37, 0.32, 8, True, True, 0.127),
    "guard": (2.32, 0.22, 0.50, 0.5, 9, True, True, 0.22),
}
PROFILES.update(
    {
        "width": (2.60, 0.27, 0.32, 0.40, 6, True, True, 0.162),
        "elastic": (2.43, 0.28, 0.23, 0.40, 7, True, True, 0.162),
        "self": (2.32, 0.26, 0.32, 0.42, 7, True, True, 0.16),
        "spring": (2.38, 0.30, 0.19, 0.40, 7, True, True, 0.16),
        "swift": (2.38, 0.30, 0.19, 0.40, 7, True, False, 0.16),
        "still": (2.34, 0.28, 0.0, 0.40, 7, True, False, 0.17),
    }
)
CALIBRATED = ("elastic", "self", "spring", "swift")


class MotionTrack:
    """Propose search regions, verify identity, then update motion and protected templates."""

    def __init__(self, profile, extent, roi, key, idkey=None):
        self.profile = profile
        self.config = PROFILES[profile]
        self.extent = np.array(extent, np.float32)
        self.seed = np.array(roi, np.float32)
        assert self.seed.shape == (4,) and min(self.seed[2:]) > 0
        self.wh = self.seed[2:].copy()
        self.c = self.seed[:2] + 0.5 * self.wh
        self.velocity = np.zeros(2, np.float32)
        self.anchor = key.copy()
        self.ma = mask(self.wh)
        self.memory = key.copy()
        self.mb = self.ma.copy()
        self.safe = key.copy()
        self.ms = self.ma.copy()
        self.id0 = np.zeros(512, np.float32) if idkey is None else idkey.copy()
        self.idm = self.id0.copy()
        self.ids = self.id0.copy()
        self.index = self.lost = self.updates = self.protected = self.last_update = (
            self.last_safe
        ) = 0
        self.streak = 1
        self.pending = None
        self.correction = np.zeros(4, np.float32)

    def calibrate(self, req, out):
        # Estimate scale bias on the given frame-zero ROI only.
        h, b, q, _p = out
        pk = sigmoid(h)
        quality = sigmoid(q)
        votes = pk * (0.38 + 0.62 * quality) + 0.24 * WIN
        index = int(votes.argmax())
        pos = 0.5 * (b[index, 2:] + b[index, :2])
        size = b[index, 2:] - b[index, :2]
        dc = (pos - 0.5) * req[1] / self.wh
        logscale = np.log((size * req[1]).clip(1.0) / self.wh)
        if (
            abs(dc).max() < 0.34
            and abs(logscale).max() < 0.55
            and float(quality[index]) > 0.38
        ):
            self.correction[:2] = dc.clip(-0.085, 0.085)
            self.correction[2:] = logscale.clip(-0.17, 0.17)

    def requests(self):
        zoom, _window, _, motion, _, wide, _verify, _ = self.config
        gap = self.lost
        c = (
            self.c + self.velocity * (motion if not gap else min(gap + 1, 4) * 0.6)
        ).clip(0, self.extent)
        side = context(self.wh) * zoom
        z, m = self.memory, self.mb
        if gap > 2 and self.protected:
            z, m = self.safe, self.ms
        if gap > 4 and gap % 4 == 1:
            z, m = self.anchor, self.ma
        req = [(c, side * (1.0 + min(0.44, 0.11 * gap)), self.anchor, self.ma, z, m, 0)]
        if self.pending is not None:
            req.append(
                (
                    self.pending[:2].copy(),
                    context(self.pending[2:]) * 2.20,
                    self.anchor,
                    self.ma,
                    z,
                    m,
                    1,
                )
            )
        if wide and gap >= 2:
            # Multi-scale coverage. Anchor remains intact at every scale.
            edge = float(max(self.extent))
            phase = (gap - 2) % 10
            if phase in (0, 5):
                q = c if phase == 0 else self.extent * 0.5
                span = min(1.22 * edge, side * 1.95) if phase == 0 else edge * 1.04
            else:
                tile = phase - 1 if phase < 5 else phase - 6
                q = self.extent * np.float32(
                    [0.25 + 0.5 * (tile % 2), 0.25 + 0.5 * (tile // 2)]
                )
                span = min(
                    1.18 * edge, max(side * 1.1, edge * (0.68 if phase <= 4 else 0.53))
                )
            zz, mm = (self.anchor, self.ma) if gap // 10 % 2 else (z, m)
            req.append((q, span, self.anchor, self.ma, zz, mm, 2))
        return req

    def propose(self, req, outputs):
        center, side, _, _, _, _, which = req
        heat, boxes, quality, pres = outputs
        gap = self.lost
        _, window, smooth, _, refresh, _, verify, _threshold = self.config
        local = which == 0
        wh = (boxes[:, 2:] - boxes[:, :2]).clip(0.002, 1.1)
        discrepancy = abs(np.log((wh * side) / self.wh)).sum(1)
        quality = sigmoid(quality)
        pk = sigmoid(heat)
        presence = float(sigmoid(pres))
        # Both penalties below depend on box scale within this frame, not elapsed time.
        log_scale_prior = -(0.18 if not gap else 0.10) * discrepancy
        weights = pk * (0.38 + 0.62 * quality) * np.exp(log_scale_prior)
        bias = (
            window * (0.7 if gap else 1.0) if local else (0.12 if which == 1 else 0.0)
        )
        chosen = (weights + min(float(weights.max()) * 0.64, bias) * WIN).argmax()
        near = NEAR[chosen]
        w = weights[near] ** 3
        w /= max(float(w.sum()), 1.0e-15)
        z = w @ boxes[near]
        centerpoint = (center + ((z[:2] + z[2:]) * 0.5 - 0.5) * side).clip(
            0, self.extent
        )
        rawwh = ((z[2:] - z[:2]) * side).clip(3.0, self.extent)
        # Independent tap. Its values never reenter the primary localization state.
        if not hasattr(self, "edge_data"):
            self.edge_data = {}
        self.edge_data[which] = (
            centerpoint,
            rawwh,
            self.wh,
            self.velocity,
            float(side),
            self.correction,
            boxes[near],
            w,
        )
        peak = float(pk[chosen])
        quality1 = float(quality[chosen])
        conflict = float(weights[FAR[chosen]].max())
        margin = (float(weights[chosen]) - conflict) / (float(weights[chosen]) + 0.002)
        variation = float(discrepancy[chosen])
        evidence = (
            (peak**0.56)
            * (quality1**0.72)
            * (0.09 + 0.91 * presence) ** 0.58
            * (1.0 - 0.135 * max(0.0, 0.80 - margin))
        )
        log_scale_penalty = -min(3.0, variation) * (0.075 if gap else 0.13)
        evidence = evidence * math.exp(log_scale_penalty)
        rate = smooth * (0.72 + 0.45 * peak) if not gap else 0.69 if local else 0.86
        ratio = 1.48 if not gap else 3.5
        wh = (
            self.wh * cred_step(1.0, rate)
            + rawwh.clip(self.wh / ratio, self.wh * ratio) * rate
        ).clip(3.0, self.extent)
        if self.profile in CALIBRATED:
            corr = 0.92 if self.profile == "self" else 0.56
            scale0 = self.seed[2:].clip(3.0, self.extent)
            # Damped log-space update with a bounded pull to initial geometry.
            dlog = np.log(rawwh / self.wh) - self.correction[2:] * corr
            prior = np.log(self.wh / scale0)
            k = (
                0.24
                if self.profile in ("spring", "swift")
                else 0.12
                if self.profile == "elastic"
                else 0.048
            )
            delta = dlog.clip(-0.39, 0.39) - k * prior.clip(-0.47, 0.47)
            robust = 1.0 / (1.0 + (np.max(np.abs(dlog)) / 0.30) ** 2)
            correction_scale = (
                smooth * (0.35 + 0.65 * robust) * (0.62 + 0.66 * quality1)
            )
            if gap >= 2 and which != 0:
                correction_scale = 0.52
                delta = dlog.clip(-0.93, 0.93)
            wh = (self.wh * np.exp(correction_scale * delta)).clip(3.0, self.extent)
            centerpoint = (centerpoint - 0.4 * self.correction[:2] * wh).clip(
                0, self.extent
            )
        prop = xywh(centerpoint, wh)
        periodic = refresh and (
            self.index + 1 - self.last_update >= refresh and self.streak >= 3
        )
        check = bool(
            verify
            and (
                evidence >= 0.06
                and (
                    gap
                    or periodic
                    or evidence < 0.33
                    or margin < 0.14
                    or variation > 0.75
                )
            )
        )
        return [
            prop,
            which,
            evidence,
            peak,
            quality1,
            presence,
            margin,
            variation,
            check,
            None,
        ]

    def resolve(self, candidates):
        self.index += 1
        gap = self.lost
        _, _, _, _, refresh, _wide, verify, threshold = self.config
        best = None
        value = -10.0
        for item in candidates:
            prop, which, evidence, peak, q, p, margin, variation, check, key = item
            if check:
                assert key is not None
                identity = float(self.id0 @ key)
                recent = max(float(self.idm @ key), float(self.ids @ key))
                sim = 0.42 * identity + 0.58 * max(identity, recent)
            else:
                identity = recent = sim = -1.0
            score = evidence * (0.93 if which == 2 else 1.06 if which == 1 else 1.0)
            if check:
                score = score * max(0.47, min(1.24, 0.51 + 0.85 * sim))
            if score > value:
                value = score
                best = item, identity, recent, sim
        item, identity, recent, sim = best
        prop, which, evidence, peak, q, p, margin, variation, check, key = item
        center = prop[:2] + prop[2:] * 0.5
        raw = float(
            np.clip(0.38 * peak + 0.34 * q + 0.24 * p + 0.04 * max(0.0, margin), 0, 1)
        )
        feature = np.asarray(
            [
                peak,
                q,
                p,
                margin,
                variation,
                identity,
                recent,
                evidence,
                which,
                gap,
                self.streak,
                float(check),
            ],
            np.float32,
        )
        pending = self.pending
        self.pending = None
        # Looser motion tracking and a stricter output gate guard against permanent refusal.
        coherent = (
            which == 1
            and pending is not None
            and (abs(center - pending[:2]) / (pending[2:] + 1)).max() < 1.35
        )
        adequate = evidence >= threshold and q > 0.285 and p > 0.23
        if gap >= 2 or which:
            adequate = adequate and (not verify or (check and sim >= 0.24))
            ok = adequate and (
                coherent
                or (value > threshold + 0.09 and p > 0.58 and margin > -0.04)
                or (which == 0 and value > threshold + 0.015)
            )
            if adequate and not ok:
                self.pending = np.concatenate([center, prop[2:]])
        else:
            ok = adequate or (
                not gap
                and evidence > 0.11
                and q > 0.48
                and p > 0.74
                and variation < 0.65
            )
            if check and sim < 0.16 and p < 0.55:
                ok = False
        move = ok or (
            not gap
            and evidence >= threshold * 0.76
            and p > 0.26
            and q > 0.37
            and variation < 0.66
        )
        if move:
            v = center - self.c
            self.velocity = (
                (cred_step(1.0, 0.58) * self.velocity + 0.58 * v).clip(
                    -self.wh * 0.64, self.wh * 0.64
                )
                if not gap
                else np.zeros(2, np.float32)
            )
            self.wh = prop[2:].copy()
            self.c = center.copy()
        if ok:
            self.lost = 0
            self.streak = self.streak + 1 if not gap else 1
            self.pending = None
        else:
            self.lost += 1
            self.streak = 0
            if self.lost >= 3:
                self.velocity = self.velocity * cred_step(1.0, 0.42)
        reliable = bool(
            ok
            and evidence > 0.295
            and peak > 0.31
            and q > 0.55
            and p > 0.72
            and margin > 0.17
            and variation < 0.66
            and (not verify or (check and sim >= 0.32))
        )
        learn = bool(
            refresh
            and reliable
            and self.streak >= 4
            and self.index - self.last_update >= refresh
        )
        if learn:
            self.chosen = (identity, sim, key, evidence)
        return prop, bool(ok), raw, learn, feature

    def commit(self, key):
        identity, sim, idkey, evidence = self.chosen
        m = mask(self.wh)
        self.memory = key.copy()
        self.mb = m
        self.last_update = self.index
        self.updates += 1
        if idkey is not None:
            self.idm = idkey.copy()
        if (
            self.streak >= 14
            and self.index - self.last_safe >= 29
            and evidence > 0.39
            and (not self.config[6] or (identity > 0.35 and sim > 0.48))
        ):
            self.safe = key.copy()
            self.ms = m.copy()
            self.protected += 1
            self.last_safe = self.index
            self.ids = self.idm.copy()
        del self.chosen

    arrays = (
        "c",
        "wh",
        "velocity",
        "anchor",
        "ma",
        "memory",
        "mb",
        "safe",
        "ms",
        "id0",
        "idm",
        "ids",
        "correction",
    )
    fields = (
        "index",
        "lost",
        "updates",
        "protected",
        "streak",
        "last_update",
        "last_safe",
    )

    def state(self):
        raw = b"".join(
            np.asarray(getattr(self, k), "<f4").tobytes() for k in self.arrays
        )
        return dict(
            **{k: int(getattr(self, k)) for k in self.fields},
            pending=self.pending.tolist() if self.pending is not None else None,
            sha=hashlib.sha256(raw).hexdigest(),
            blob=base64.b64encode(raw).decode("ascii"),
        )

    @classmethod
    def restore(cls, profile, extent, roi, d):
        if (
            not isinstance(d, dict)
            or not isinstance(d.get("blob"), str)
            or len(d["blob"]) > 146000
        ):
            raise ValueError("Invalid state")
        raw = base64.b64decode(d["blob"], validate=True)
        if hashlib.sha256(raw).hexdigest() != d["sha"]:
            raise ValueError("Invalid state checksum")
        data = np.frombuffer(raw, "<f4")
        if data.size != 10 + 3 * (64 * 128 + 64 + 512) or not np.isfinite(data).all():
            raise ValueError("Invalid state shape")
        self = cls(profile, extent, roi, np.zeros((64, 128), np.float32))
        off = 0
        for k in self.arrays:
            a = getattr(self, k)
            setattr(self, k, data[off : off + a.size].reshape(a.shape).copy())
            off += a.size
        for k in self.fields:
            if type(d[k]) != int or not 0 <= d[k] <= 2**40:
                raise ValueError("Invalid timestamp")
            setattr(self, k, d[k])
        if (self.wh <= 0).any() or (self.wh > self.extent + 1).any():
            raise ValueError("Invalid dimensions")
        if d["pending"] is not None:
            self.pending = np.asarray(d["pending"], dtype=np.float32)
            if (
                self.pending.shape != (4,)
                or not np.isfinite(self.pending).all()
                or min(self.pending[2:]) <= 0
            ):
                raise ValueError("Invalid proposal")
        return self


def read_signal(tr, z):
    c, r, wh, v, span, corr, candidates, w = tr.edge_data[int(z[8])]
    sizes = (candidates[:, 2:] - candidates[:, :2]) * span
    spread = (w[:, None] * ((sizes - r) / np.maximum(3.0, r)) ** 2).sum(0)
    strength = float(w.max())
    return np.array([*c, *r, *wh, *v, span, *corr, *spread, strength], np.float32)


CROP = 96
WIDTH = 2.18


def read_view(im, box):
    x, y, w, h = map(float, box)
    sx = w * WIDTH / CROP
    sy = h * WIDTH / CROP
    mat = np.float32(
        [
            [sx, 0, x + 0.5 * w - 0.5 - 0.5 * sx * (CROP - 1)],
            [0, sy, y + 0.5 * h - 0.5 - 0.5 * sy * (CROP - 1)],
        ]
    )
    import cv2

    return cv2.warpAffine(
        im,
        mat,
        (CROP, CROP),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


# Controller extensions shared by Torch and the isolated ONNX adapter. Inputs are online tracker signals only.
def redundant(gap, a, b, c, d, e, h):
    # At gap=0 there is only one search, no pending hypothesis. Verification cannot veto
    # when presence >=.55 and cannot write any template when these inequalities hold.
    return (
        (gap == 0)
        & (c > 0.551)
        & (
            (h < 0.294)
            | (a < 0.309)
            | (b < 0.549)
            | (c < 0.719)
            | (d < 0.169)
            | (e > 0.661)
        )
    )


def confidence(z, t, w):
    a, b, c, d, e, f, g, h, i, j, k, l = map(float, z)
    m = math.log1p(min(t, 2000)) / 7.6
    x = (
        w[0]
        + w[1] * a
        + w[2] * b
        + w[3] * c
        + w[4] * max(-1.0, min(1.0, d))
        + w[5] * min(2.0, max(0.0, e))
        + w[6] * min(1.0, max(0.0, f))
        + w[7] * min(1.0, max(0.0, g))
        + w[8] * h
        + w[9] * i * 0.5
        + w[10] * math.log1p(min(j, 60.0)) * 0.25
        + w[11] * math.log1p(min(k, 80.0)) * 0.25
        + w[12] * l
        + w[13] * (b - 0.65) ** 2
        + w[14] * (a - 0.5) ** 2
        + w[15] * a * b
        + w[16] * m
        + w[17] * m * b
        + w[18] * m * h
        + w[19] * max(0.0, g - f) * l
    )
    return 1.0 / (1.0 + math.exp(-max(-26.0, min(26.0, x))))


def make_track(cls, mode, coef=None):
    assert mode in ("safe", "search")
    if coef is not None:
        assert len(coef) == 20 and np.isfinite(coef).all()

    class Controlled(cls):
        def propose(self, req, out):
            item = super().propose(req, out)
            _, wh, h, a, b, c, d, e, check, _ = item
            if (
                check
                and not self.lost
                and self.pending is None
                and wh == 0
                and c > 0.551
                and (mode == "search" or redundant(0, a, b, c, d, e, h))
            ):
                item[-2] = False
            return item

        def resolve(self, cands):
            box, ok, p, learn, z = super().resolve(cands)
            if mode == "search":
                learn = False
            if coef is not None:
                p = confidence(z, self.index, coef)
            return box, ok, p, learn, z

    return Controlled


# Causal summaries of the primary track and pre-smoothing measurements. No lookup by sequence or frame identity.
def motion_features(history, b, z, seed, extent, t):
    # Use only the primary, uncorrected boxes in the last eight consecutive accepted frames.
    if z[9] > 0.5:
        history.clear()
    x, y, w, h = map(float, b)
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    sx, sy = map(float, seed[2:])
    W, H = map(float, extent)
    pk, q, p, m, v, first, recent, e, how, gap, streak, checked = map(float, z)
    m = min(1.0, max(-2.0, m))
    f = [
        pk,
        q,
        p,
        m,
        min(3.0, v),
        max(0.0, first),
        max(0.0, recent),
        e,
        how / 2.0,
        math.log1p(gap),
        math.log1p(streak),
        checked,
        math.log1p(t),
        math.log(w / sx),
        math.log(h / sy),
        math.log(w / h),
        math.log(w / W),
        math.log(h / H),
        cx / W - 0.5,
        cy / H - 0.5,
        min(1.0, x / w),
        min(1.0, (W - x - w) / w),
        min(1.0, y / h),
        min(1.0, (H - y - h) / h),
        len(history) * 0.125,
    ]
    for r in [1, 3, 8]:
        if not history:
            f.extend([0.0] * 8)
            continue
        a, d, i, j, oldq, olde = history[-min(len(history), r)]
        dx = (cx - a) / w
        dy = (cy - d) / h
        f.extend(
            [
                dx,
                dy,
                abs(dx),
                abs(dy),
                math.log(w / i),
                math.log(h / j),
                q - oldq,
                e - olde,
            ]
        )
    history.append([cx, cy, w, h, q, e])
    if len(history) > 8:
        history.pop(0)
    return np.asarray(f, np.float32)


def mem_update(hist, x, off):
    # Two causal time scales. Rows store mean and absolute discrepancy for the four geometric signals.
    x = np.asarray(x, np.float32)
    if hist[off] is None:
        u = x.copy()
        v = x.copy()
        r = x * 0
    else:
        u = hist[off][0] * 0.53 + x * 0.47
        v = hist[off][1] * 0.88 + x * 0.12
        r = hist[off][2] * 0.78 + abs(x - v) * 0.22
    hist[off] = np.stack([u, v, r])
    return hist[off].reshape(-1)


def fresh():
    return [[], None, None]


def view_delta(data):
    x, y, r, b = map(float, data[:4])
    return np.array(
        [
            ((x + r) / 2 - 0.5) * 2.18,
            ((y + b) / 2 - 0.5) * 2.18,
            math.log(max(0.08, (r - x) * 2.18)),
            math.log(max(0.08, (b - y) * 2.18)),
        ],
        np.float32,
    )


def input_vec(hist, b, z, seed, extent, t, s, view=None, ref=None):
    if z[9] > 0.5:
        hist[:] = fresh()
    old = motion_features(hist[0], b, z, seed, extent, t)
    x, y, w, h = map(float, b)
    cx, cy, a, d, j, k, vx, vy, span, ox, oy, ow, oh, rx, ry, strength = map(float, s)
    v = np.float32(
        [
            (cx - x) / w - 0.5,
            (cy - y) / h - 0.5,
            math.log(a / w),
            math.log(d / h),
            math.sqrt(max(0.0, rx)),
            math.sqrt(max(0.0, ry)),
            strength,
            math.log(span / (w + h)),
            vx / w,
            vy / h,
            math.log(w / j),
            math.log(h / k),
            ox,
            oy,
            ow,
            oh,
        ]
    )
    parts = [old, v, mem_update(hist, v[:4], 1)]
    if view is not None:
        edges = view_delta(view)
        bias = view_delta(ref)
        parts.extend([edges, view[4:], bias, ref[4:], mem_update(hist, edges, 2)])
    return np.concatenate(parts)


def inside(x):
    values = [np.zeros_like(x[..., 49:53]), x[..., 49:53], x[..., 65:69]]
    if x.shape[-1] > 77:
        u = x[..., 77:81]
        a = x[..., 85:89]
        values.extend([u, x[..., 93:97], u - a])
    return np.clip(
        np.stack(values, -2),
        np.float32([-0.31, -0.31, -0.63, -0.63]),
        np.float32([0.31, 0.31, 0.63, 0.63]),
    )


def sigmoid6(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -32.0, 32.0)))


def geometry_model(m):
    avg = np.array(m["avg"], np.float32)
    std = np.array(m["std"], np.float32)
    nets = [[np.asarray(t, np.float32) for t in net] for net in m["params"]]

    def run(x):
        a = np.clip((x - avg) / std, -4.0, 4.0)
        scores = 0.0
        for wa, ba, wb, bb, wc, bc in nets:
            u = a @ wa + ba
            u = u * sigmoid6(u)
            v = u @ wb + bb
            v = v * sigmoid6(v)
            scores = scores + (v @ wc + bc)
        raw = scores / len(nets)
        base = inside(x)
        logits = raw[..., 4:].reshape(base.shape)
        weight = np.exp(logits - logits.max(axis=-2, keepdims=True))
        direct = (weight * base).sum(-2) / weight.sum(-2)
        residual = np.tanh(raw[..., :4]) * np.float32([0.081, 0.081, 0.155, 0.155])
        return np.clip(
            direct + residual,
            np.float32([-0.21, -0.21, -0.44, -0.44]),
            np.float32([0.21, 0.21, 0.44, 0.44]),
        )

    return run


def corrected(b, y, correction_scale):
    z = y * np.float32(correction_scale)
    wh = b[..., 2:]
    size = wh * np.exp(z[..., 2:])
    return np.concatenate(
        [b[..., :2] + wh * z[..., :2] + 0.5 * (wh - size), size], axis=-1
    )


def features_prob(x, d):
    idx = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        24,
        27,
        28,
        35,
        36,
        43,
        44,
        53,
        54,
        55,
        56,
        73,
        74,
        75,
        76,
    ]
    z = x[..., idx]
    peak = z[..., 0]
    q = z[..., 1]
    items = [
        z,
        abs(d),
        abs(x[..., 51:53]),
        abs(x[..., 13:15]),
        abs(x[..., 57:59]),
        np.stack([peak * q, peak**2, q**2, q * z[..., 12]], -1),
    ]
    if x.shape[-1] > 77:
        items.extend(
            [
                x[..., 81:85],
                abs(x[..., 77:81]),
                x[..., 101:105],
                abs(x[..., 77:81] - x[..., 49:53]),
            ]
        )
    return np.concatenate(items, axis=-1)


def calibrator(cfg):
    m = np.asarray(cfg["mean"], np.float32)
    s = np.asarray(cfg["std"], np.float32)
    w = np.asarray(cfg["weight"], np.float32)
    return lambda x, d: sigmoid6(
        np.clip((features_prob(x, d) - m) / s, -4.0, 4.0) @ w[1:] + w[0]
    )


# Runtime state for read-only visual and emitted-box correction.
def edge_control(base, info):
    estimate = geometry_model(info["geom"])
    calibrate = calibrator(info["cal"])
    visual = info["mode"] == "visual"
    correction_scale = info["alpha"]

    class Refined(base):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.recent_geometry = fresh()
            self.reference = None
            self.selfbox = None

        def finish_box(self, b, ok, z, image=None):
            if not ok:
                self.recent_geometry = fresh()
                return b, 0.0
            x = input_vec(
                self.recent_geometry,
                b,
                z,
                self.seed,
                self.extent,
                self.index,
                read_signal(self, z),
                image,
                self.selfbox,
            )
            d = estimate(x)
            return corrected(b, d, correction_scale), float(
                calibrate(x, d * correction_scale)
            )

        def state(self):
            data = super().state()
            past, early, latest = self.recent_geometry
            data["boundary_history"] = [
                list(past),
                None if early is None else early.tolist(),
                None if latest is None else latest.tolist(),
            ]
            if visual:
                raw = (
                    np.asarray(self.reference, dtype="<f4").tobytes()
                    + np.asarray(self.selfbox, dtype="<f4").tobytes()
                )
                data["boundary_ref"] = base64.b64encode(raw).decode("ascii")
                data["boundary_sha"] = hashlib.sha256(raw).hexdigest()
            return data

        @classmethod
        def restore(cls, profile, extent, roi, d):
            obj = super().restore(profile, extent, roi, d)
            h, lo, hi = d["boundary_history"]
            if (
                len(h) > 8
                or any(len(x) != 6 or min(x[2:4]) <= 0 for x in h)
                or not np.isfinite(h).all()
            ):
                raise ValueError("Motion history mismatch")

            def clean(z):
                if z is None:
                    return None
                a = np.asarray(z, dtype=np.float32)
                if a.shape != (3, 4) or not np.isfinite(a).all():
                    raise ValueError("Invalid scale evidence")
                return a

            obj.recent_geometry = [h, clean(lo), clean(hi)]
            if visual:
                s = d["boundary_ref"]
                if not isinstance(s, str) or len(s) > 50000:
                    raise ValueError("Expected encoded visual template")
                raw = base64.b64decode(s, validate=True)
                if hashlib.sha256(raw).hexdigest() != d["boundary_sha"]:
                    raise ValueError("Incorrect reference digest")
                a = np.frombuffer(raw, "<f4")
                if a.size != 64 * 144 + 8 or not np.isfinite(a).all():
                    raise ValueError("Bad visual template")
                obj.reference = a[:-8].copy().reshape(1, 64, 144)
                obj.selfbox = a[-8:].copy()
            return obj

    return Refined


# Short, medium and conservative appearance memories driven only by the current and earlier tracker outputs.
# Calibration never mutates the parent localization or its acceptance policy.
class IdentityMemory:
    """Keep short, medium and conservative target appearance histories."""

    def __init__(self, initial):
        self.v = np.tile(np.asarray(initial, np.float32), (10, 1))
        self.h = None
        self.age = self.time = self.count = 0

    def state(self):
        raw = np.asarray(self.v, "<f4").tobytes()
        return [
            base64.b64encode(raw).decode("ascii"),
            hashlib.sha256(raw).hexdigest(),
            self.age,
            self.time,
            self.count,
            None if self.h is None else self.h.tolist(),
        ]

    @classmethod
    def restore(cls, state):
        s, d, a, t, n, h = state
        if len(s) > 9000:
            raise ValueError("Bad memory length")
        raw = base64.b64decode(s, validate=True)
        if len(raw) != 6400 or hashlib.sha256(raw).hexdigest() != d:
            raise ValueError("Invalid memory signature")
        v = np.frombuffer(raw, "<f4").reshape(10, 160).copy()
        if (
            not np.isfinite(v).all()
            or np.max(np.abs(np.linalg.norm(v, axis=1) - 1.0)) > 0.01
        ):
            raise ValueError("Invalid embedding")
        if (
            not all(type(x) == int and 0 <= x <= 2**40 for x in (a, t, n))
            or a > t
            or n > t
        ):
            raise ValueError("Invalid history")
        m = cls(v[0])
        m.v = v
        m.age = a
        m.count = n
        m.time = t
        if h is not None:
            m.h = np.asarray(h, np.float32)
            if m.h.shape != (3, 9) or not np.isfinite(m.h).all():
                raise ValueError("Invalid evidence")
        return m

    def add(self, x, desc, t):
        # Fixed first template, early prototype, conservative, recent, previous and five long-lived views.
        t = int(t)
        if t <= self.time:
            raise ValueError("Non-causal timestamp")
        sim = self.v @ desc
        base, early, slow, fast, prev = sim[:5]
        bank = sim[5:]
        n = min(self.count, 5)
        best = bank.max()
        m = bank.mean()
        q, p, e, margin, gap = x[1], x[2], x[7], x[3], x[9]
        start = gap > 0.001 or self.time + 1 != t
        stale = min(1200, t - self.age)
        # Reinitialize short-term comparisons following omissions, retaining trusted long-term prototypes.
        recent = np.float32([q, p, e, margin, x[81], x[82], base, slow, best])
        if self.h is None or start:
            self.h = np.stack([recent.copy(), recent.copy(), recent * 0.0])
        else:
            self.h[0] += (recent - self.h[0]) * 0.30
            self.h[1] += (recent - self.h[1]) * 0.047
            self.h[2] += (abs(recent - self.h[1]) - self.h[2]) * 0.13
        extra = np.float32(
            [
                base,
                early,
                slow,
                fast,
                prev,
                best,
                m,
                best - base,
                best - fast,
                slow - fast,
                prev - base,
                base * q,
                base * e,
                base * x[81],
                best * x[82],
                base * base,
                slow * slow,
                math.log1p(stale),
                float(start),
                n * 0.2,
                float(self.count >= 5),
            ]
        )
        u = np.r_[extra, self.h.reshape(-1)]

        def update(i, r):
            z = self.v[i] * cred_step(1.0, r) + desc * r
            self.v[i] = z / max(float(np.linalg.norm(z)), 1.0e-6)

        if (
            p > 0.70
            and q > 0.55
            and e > 0.275
            and x[81] > 0.58
            and margin > 0.05
            and max(base, early) > 0.23
        ):
            if t <= 35 and base > 0.39:
                update(1, 0.14)
            if max(base, early) > 0.32 or (slow > 0.55 and best > 0.49):
                update(2, 0.058)
                if t - self.age >= 18 and (best < 0.80 or stale > 140):
                    self.v[5 + self.count % 5] = desc
                    self.age = t
                    self.count += 1
        if start:
            self.v[3] = desc
        else:
            update(3, 0.25)
        self.v[4] = desc
        self.time = t
        return u


def memory_features(x, d, entries):
    return np.concatenate([features_prob(x, d), entries], -1).astype(np.float32)


def _silu(x):
    return x * sigmoid6(x)


def reliability(config):
    avg = np.asarray(config["mean"], np.float32)
    dev = np.asarray(config["sd"], np.float32)
    full = np.asarray(config["linear"], np.float32)
    nets = [[np.array(v, np.float32) for v in model] for model in config["nets"]]
    mix = config["mix"]
    bias = np.asarray(config["bias"], np.float32)
    gain = np.asarray(config["gain"], np.float32)

    def forward(row):
        x = np.clip((row - avg) / dev, -4.0, 4.0)
        simple = x @ full[1:] + full[0]
        y = 0.0
        for wa, ba, wb, bb, wc, bc in nets:
            h = _silu(x @ wa + ba)
            u = _silu(h @ wb + bb)
            y = y + (u @ wc + bc)
        v = simple * (1.0 - mix) + mix * y / len(nets)
        return sigmoid6(v * gain + bias)

    return forward


# Identical localization and issuance to the visual variant, with a causally updated confidence head.
def add_memory(base, geom, policy):
    estimate = geometry_model(geom["geom"])
    correction_scale = geom["alpha"]
    cal = reliability(policy["cfg"])

    class MemoryTrack(base):
        def initialize_memory(self, data):
            self.selfbox = data[:8].copy()
            self.memory_net = IdentityMemory(data[8:])

        def finish_box(self, b, ok, z, view=None):
            if not ok:
                self.recent_geometry = fresh()
                return b, 0.0
            x = input_vec(
                self.recent_geometry,
                b,
                z,
                self.seed,
                self.extent,
                self.index,
                read_signal(self, z),
                view[:8],
                self.selfbox,
            )
            d = estimate(x)
            short = self.memory_net.add(x, view[8:], self.index)
            p = cal(memory_features(x, d * correction_scale, short))
            return corrected(b, d, correction_scale), float(p[0])

        def state(self):
            state = super().state()
            state["identity_history"] = self.memory_net.state()
            return state

        @classmethod
        def restore(cls, profile, extent, roi, d):
            obj = super().restore(profile, extent, roi, d)
            obj.memory_net = IdentityMemory.restore(d["identity_history"])
            if obj.memory_net.time > obj.index:
                raise ValueError("Future observations in memory")
            return obj

    return MemoryTrack


# Independent motion/appearance hypothesis. Never updates its parent. Current and past observations only.
def make_scout(base, mask_fn):
    class Scout(base):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            # More reactive velocity and reduced centre prior diversify the static-template hypothesis.
            self.config = (2.13, 0.245, 0.325, 0.635, 13, True, True, 0.152)

        def requests(self):
            req = super().requests()
            gap = self.lost
            # Alternate a conservative long-term template with the original on repeated scene scans.
            if gap >= 2:
                for j, row in enumerate(req):
                    if row[-1] == 2:
                        center, span, a, ma, key, m, route = row
                        if gap % 5 == 2:
                            origin = self.c if gap % 10 == 2 else self.extent * 0.5
                            center = (0.78 * origin + 0.22 * self.extent * 0.5).astype(
                                np.float32
                            )
                        else:
                            u = (gap - 3) % 5
                            center = self.extent * np.float32(
                                [0.30 + 0.40 * (u // 2), 0.30 + 0.40 * (u % 2)]
                            )
                            span = min(
                                1.15 * max(self.extent),
                                max(
                                    context_scout(self.seed[2:]) * 2.4,
                                    0.52 * max(self.extent),
                                ),
                            )
                        if (gap // 5) % 2 or not self.protected:
                            key, m = self.anchor, self.ma
                        else:
                            key, m = self.safe, self.ms
                        req[j] = (center, span, a, ma, key, m, route)
            elif (
                gap == 0 and self.updates and self.streak >= 8 and self.index % 31 == 0
            ):
                # Periodic re-lock to the first frame, with no accumulated appearance bias.
                req[0] = (*req[0][:4], self.anchor, self.ma, 0)
            return req

        def propose(self, req, output):
            item = super().propose(req, output)
            _prop, which, e, pk, q, p, mar, var, checked, _ = item
            # A confident detection needs no expensive verification unless an actual write is possible.
            if (
                checked
                and self.lost == 0
                and self.pending is None
                and not which
                and p > 0.551
            ):
                ready = (
                    self.streak >= 6
                    and self.index + 1 - self.last_update >= 13
                    and e > 0.32
                    and pk > 0.33
                    and q > 0.57
                    and p > 0.76
                    and mar > 0.21
                    and var < 0.59
                )
                if not ready:
                    item[-2] = False
            return item

        def resolve(self, items):
            b, ok, s, learn, z = super().resolve(items)
            if learn:
                i, sim, _key, e = self.chosen
                learn = bool(
                    self.streak >= 7
                    and i > 0.28
                    and sim > 0.38
                    and e > 0.32
                    and z[0] > 0.33
                    and z[1] > 0.57
                    and z[2] > 0.76
                    and z[3] > 0.21
                    and z[4] < 0.59
                )
                if not learn:
                    del self.chosen
            return b, ok, s, learn, z

        def commit(self, key):
            ident, _sim, _emb, _e = self.chosen
            # Keep identity tied to the original even if recent observations have drifted.
            blend = 0.72 if ident > 0.4 else 0.55
            view = (key * blend + self.anchor * (1.0 - blend)).astype(np.float32)
            super().commit(view)

    return Scout


def context_scout(wh):
    a, b = map(float, wh)
    return max(10.0, math.sqrt((1.5 * a + 0.5 * b) * (1.5 * b + 0.5 * a)))


# Frame-causal mixing of two independent trajectories. No label, dataset, sequence identifier or clip length is an input.
def iou_pairs(x, y):
    left = np.maximum(x[:, :2], y[:, :2])
    area = np.maximum(
        0.0, np.minimum(x[:, :2] + x[:, 2:], y[:, :2] + y[:, 2:]) - left
    ).prod(-1)
    return area / (x[:, 2:].prod(-1) + y[:, 2:].prod(-1) - area).clip(1.0e-6)


def route_model(config):
    mean = np.array(config["mean"], np.float32)
    std = np.array(config["std"], np.float32)
    nets = [[np.asarray(u, np.float32) for u in m] for m in config["nets"]]

    def call(z):
        x = ((z - mean) / std).clip(-4.0, 4.0)
        out = 0.0
        for w1, b1, w2, b2, w3, b3 in nets:
            a = x @ w1 + b1
            a = a * sigmoid6(a)
            b = a @ w2 + b2
            b = b * sigmoid6(b)
            out = out + sigmoid6(b @ w3 + b3)
        return out / len(nets)

    return call


def actions(raw, ok, overlap, prior, settings):
    # Frames without a verified alternative always remain on the parent.
    v = raw[:, :3] - 0.68 * raw[:, 3:6] + 0.66 * raw[:, 6:9]
    agree = ok[:, 2] & (overlap > 0.34)
    switch = ok[:, 2] & (v[:, 1] > v[:, 0] + settings["switch"])
    mix = agree & (v[:, 2] > np.maximum(v[:, 0] + settings["blend"], v[:, 1] - 0.04))
    rescue = (
        (~ok[:, 0])
        & ok[:, 1]
        & (raw[:, 1] > settings["rescue"])
        & (raw[:, 9] < 0.04)
        & (prior[:, 3] > 0.57)
    )
    choice = np.where(rescue | switch, 1, np.where(mix, 2, 0))
    issued = ok[:, 0] | rescue
    return choice, issued


def output(raw, boxes, ok, overlap, prior, settings):
    j, yes = actions(raw, ok, overlap, prior, settings)
    t = np.arange(len(raw))
    p = raw[t, j]
    old = np.where(
        j == 0,
        prior[:, 0],
        np.where(j == 1, prior[:, 3], 0.5 * (prior[:, 0] + prior[:, 3])),
    )
    confidence = old + settings["probability"] * (p - old)
    return boxes[t, j], yes, confidence, j


# Reliability is fitted to the chosen action on out-of-fold traffic. It cannot change its box or decision.
def probability(config):
    mu = np.array(config["avg"], "f4")
    sd = np.array(config["sd"], "f4")
    w = np.array(config["w"], "f4")
    nets = [[np.array(a, "f4") for a in row] for row in config["models"]]
    mix = np.array(config["mix"], "f4")

    def call(feat):
        z = ((feat - mu) / sd).clip(-4.0, 4.0)
        lin = sigmoid6(z @ w[1:] + w[0])
        pred = 0.0
        for w0, b0, w1, b1 in nets:
            h = _silu(z @ w0 + b0)
            pred = pred + sigmoid6((h @ w1 + b1)[..., 0])
        p = pred / len(nets)
        return (
            np.stack([feat[..., 3], feat[..., 2], feat[..., 5], lin, p], axis=-1) @ mix
        )

    return call


# Bounded recurrent implementation of the trajectory and calibration heads; no retained images beyond the immutable template.
def branch_row(b, ok, z, seed, q, sketch, previous):
    x = np.empty(36, np.float32)
    x[0] = ok
    x[1:13] = z
    x[10:12] = np.log1p(x[10:12])
    x[13:15] = np.abs(np.log(b[2:] / seed[2:]))
    x[15:18] = q
    x[18:34] = sketch
    x[34:] = 0.0
    if ok and previous is not None:
        x[34:] = np.clip(
            abs((b[:2] + b[2:] * 0.5 - (previous[:2] + previous[2:] * 0.5)) / b[2:]),
            0.0,
            2.0,
        )
    return np.r_[b, x].astype(np.float32)


def pair_online(r, s, past):
    a, b = r[:4], s[:4]
    x, y = r[4:], s[4:]
    ok = bool(x[0])
    show = bool(y[0])
    same = ok and show
    rel = iou_pairs(a[None], b[None])[0]
    distance = abs(a[:2] - b[:2] + 0.5 * (a[2:] - b[2:]))
    d = (
        np.r_[
            rel, np.log1p(distance / np.sqrt(a[2:] * b[2:])), abs(np.log(a[2:] / b[2:]))
        ]
        if same
        else np.zeros(5, np.float32)
    )
    cols = [0, 1, 2, 3, 4, 8, 15, 16, 18, 20, 22, 30, 31, 34, 35]
    row = np.r_[x[cols], y[cols], d[0], np.float32(same)].astype(np.float32)
    z = np.concatenate([past[-89:], row[None]], axis=0)
    ts = [z[-n:].mean(axis=0, dtype=np.float64).astype(np.float32) for n in (5, 24, 90)]
    f = np.concatenate([x, y, d, x[cols] - y[cols], *ts]).astype(np.float32)
    mid = np.sqrt((a[2:] * b[2:]).clip(1.0e-6))
    mix = np.r_[(a[:2] + b[:2] + 0.5 * (a[2:] + b[2:])) * 0.5 - 0.5 * mid, mid]
    return (
        f[None],
        np.stack((a, b, mix))[None],
        np.array([[ok, show, same]]),
        np.r_[x[15:18], y[15:18]][None],
        np.array([rel]),
        z,
    )


def cal_online(x, ok, rel, prior, raw, which, t, history):
    i = int(which)
    p, s = prior[0], prior[3]
    c = i == 1
    u = i == 2
    sel = x[36:72] if c else x[:36]
    both = float(ok[2])
    agreement = float(rel) * both
    selected = s if c else 0.5 * (p + s) if u else p
    clip = np.clip(np.array([p, s], np.float32), 0.001, 0.999)
    conf, alt = np.log(clip / (1.0 - clip))
    z = math.log1p(t) / 8.0
    est = raw[i]
    mid = np.float32([p, s, agreement, ok[1], c, u, est, sel[18], sel[20], sel[8]])
    hist = np.concatenate([history[-48:], mid[None]], axis=0)
    features = np.float32(
        [
            conf,
            alt * ok[1],
            selected,
            p,
            s,
            est,
            agreement,
            ok[1],
            c,
            u,
            z,
            z * z,
            z * p,
            z * selected,
            z * agreement,
            (p - s) * ok[1],
            (s - p) * c,
            (s - p) * u,
            p * s,
            (p - 0.5) ** 2,
            (s - 0.5) ** 2,
            agreement**2,
            x[2],
            x[3],
            x[4],
            x[8],
            x[18],
            x[20],
            x[22],
            sel[2],
            sel[18],
            sel[20],
            sel[22],
            sel[30],
            raw[3 + i],
            raw[6 + i],
            raw[9],
        ]
    )
    return np.r_[
        features, hist[-7:].mean(0, dtype=np.float64), hist.mean(0, dtype=np.float64)
    ].astype(np.float32), hist


class DualRolling:
    """Choose a proposal using bounded motion history and calibrate its confidence."""

    def __init__(self, route, config, cal):
        self.predict = route
        self.config = config
        self.cal = cal
        self.index = -1
        self.motion = np.zeros((0, 32), np.float32)
        self.evidence = np.zeros((0, 10), np.float32)

    def step(self, r, s):
        self.index += 1
        x, boxes, ok, p, d, self.motion = pair_online(r, s, self.motion)
        pred = self.predict(x)
        b, emit, score, j = output(pred, boxes, ok, d, p, self.config)
        if self.cal is not None:
            u, self.evidence = cal_online(
                x[0], ok[0], d[0], p[0], pred[0], j[0], self.index, self.evidence
            )
            score[0] = self.cal(u)
        return b[0], bool(emit[0]), float(score[0]), int(j[0])

    def state(self):
        raw = (
            self.motion.astype("<f4").tobytes() + self.evidence.astype("<f4").tobytes()
        )
        return {
            "t": self.index,
            "data": base64.b64encode(raw).decode("ascii"),
            "sha": hashlib.sha256(raw).hexdigest(),
        }

    def restore(self, state):
        t = state["t"]
        if type(t) != int or not 0 <= t < 2**40 or len(state["data"]) > 19000:
            raise ValueError("Invalid time or memory size")
        raw = base64.b64decode(state["data"], validate=True)
        if hashlib.sha256(raw).hexdigest() != state["sha"]:
            raise ValueError("Invalid state digest")
        z = np.frombuffer(raw, "<f4").copy()
        n = min(90, t + 1) * 32
        m = min(49, t + 1) * 10 if self.cal is not None else 0
        if len(z) != n + m or not np.isfinite(z).all():
            raise ValueError("Malformed memory")
        self.index = t
        self.motion = z[:n].reshape(-1, 32)
        self.evidence = z[n:].reshape(-1, 10)


# Streaming candidate with two independent motion models. It never changes the original registered tracker.
def paired_class(plain, visual, quality, gate, router, calibration):
    """Compose the primary and wide-search arms. Each target owns both memories."""
    geo = geometry_model(visual["geom"])
    correction_scale = visual["alpha"]
    trust = reliability(quality["cfg"])
    head = route_model(router)
    settings = gate["settings"]
    prob = probability(calibration)

    def member(base):
        parent = add_memory(edge_control(base, visual), visual, quality)

        class Arm(parent):
            def init_pair(self, key, first):
                self.reference = key.copy()
                self.initialize_memory(first)
                self.last = self.seed.copy()

            def row(self, b, ok, z, view):
                q = np.zeros(3, np.float32)
                h = np.zeros(16, np.float32)
                if ok:
                    x = input_vec(
                        self.recent_geometry,
                        b,
                        z,
                        self.seed,
                        self.extent,
                        self.index,
                        read_signal(self, z),
                        view[:8],
                        self.selfbox,
                    )
                    d = geo(x)
                    mem = self.memory_net.add(x, view[8:], self.index)
                    q = trust(memory_features(x, d * correction_scale, mem))
                    h[:8] = mem[:8]
                    h[8:12] = abs(d)
                    h[12:] = view[4:8]
                    b = corrected(b, d, correction_scale)
                else:
                    self.recent_geometry = fresh()
                result = branch_row(b, ok, z, self.seed, q, h, self.last)
                self.last = b.copy() if ok else None
                return result

            def state(self):
                state = super().state()
                state["previous"] = None if self.last is None else self.last.tolist()
                return state

            @classmethod
            def restore(cls, profile, extent, roi, d):
                obj = super().restore(profile, extent, roi, d)
                obj.last = (
                    None
                    if d["previous"] is None
                    else np.array(d["previous"], np.float32)
                )
                if obj.last is not None and (
                    obj.last.shape != (4,)
                    or not np.isfinite(obj.last).all()
                    or min(obj.last[2:]) <= 0
                ):
                    raise ValueError("Invalid last detection")
                return obj

        return Arm

    Primary = member(make_track(plain, "search"))
    Secondary = member(make_scout(plain, mask))

    class Pair:
        def __init__(self, *args):
            self.a = Primary(*args)
            self.b = Secondary(*args)
            self.policy = DualRolling(head, settings, prob)

        @property
        def index(self):
            return self.a.index

        def initialize(self, frame, engine, view):
            for arm in (self.a, self.b):
                req = arm.requests()[0]
                arm.calibrate(req, engine.localize(frame, req))
            first = engine.boundaryRef.run(None, {"image": view})[0]
            data = engine.appearance.run(None, {"image": view, "reference": first})[0][
                0
            ]
            for arm in (self.a, self.b):
                arm.init_pair(first, data)
            r = branch_row(
                self.a.seed,
                True,
                np.ones(12, "f4"),
                self.a.seed,
                np.ones(3, "f4"),
                np.zeros(16, "f4"),
                None,
            )
            self.policy.step(r, r)

        def state(self):
            return {
                "primary": self.a.state(),
                "secondary": self.b.state(),
                "controller": self.policy.state(),
            }

        @classmethod
        def restore(cls, profile, extent, roi, d):
            pair = cls.__new__(cls)
            pair.a = Primary.restore(profile, extent, roi, d["primary"])
            pair.b = Secondary.restore(profile, extent, roi, d["secondary"])
            pair.policy = DualRolling(head, settings, prob)
            pair.policy.restore(d["controller"])
            if pair.a.index != pair.b.index or pair.index != pair.policy.index:
                raise ValueError("Unaligned track clocks")
            return pair

    return Pair


@lru_cache(maxsize=1)
def track_type():
    return paired_class(MotionTrack, *_controller())
