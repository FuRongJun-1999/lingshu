"""CPU HexTrack backends for first-frame ROI tracking.

All releases share the same proposal and memory tensors. V6.3 refines
the box and score. V6.4 additionally filters observations. Neither operation
feeds back into the search state that will produce the next frame. V6.5 can
recenter both arms after independent multi-frame verification.
"""

import hashlib
from functools import lru_cache, partial

import numpy as np

from ..geometry import clip_box
from . import _readout
from ._codec import Decoder, manifest, read_blob
from ._control import face, quote, read_view, region, track_type
from ._visibility import Visibility
from ._recovery import Recovery

# The release identifiers are intentionally independent of the packaging
# of the shared graph archive. Old portable sessions use the same IDs.
RELEASES = {
    "hex63-lite": (
        "hextrack-v63-kd63-b61cc6987c21",
        "451dfdc575d98464b079fabd3b5a5240806513bc6ef7b8c1c155fd322deb8fc0",
    ),
    "hex62-lite": (
        "hextrack62-own-compact-v2",
        "44c039711461b8b5c5a5c839f0926960ed876a93e75647a6e4a40b1a004271ef",
    ),
}
# The readout and graph weights are identical. Pin the new policy separately.
RELEASES["hex64-lite"] = ("hextrack-v64-visibility-1", RELEASES["hex63-lite"][1])
RELEASES["hex65-lite"] = ("hextrack-v65-recovery-1", RELEASES["hex63-lite"][1])
PRE_RELEASE_63 = "5d8b0780922b2c32dc5f7cc023df415e30108ea1f04a7b7db9bdfe562c41d4ae"


def img(x):
    return (x.transpose(2, 0, 1)[None].astype(np.float32) * (1.0 / 127.5) - 1.0).copy(
        order="C"
    )


def _token(value):
    x = np.asarray(value)
    return x.shape, x.dtype.str, x.tobytes()


def _memoize_frame():
    # The two proposals often request the very same crops and identity
    # descriptors. The cache belongs to one frame of one target only.
    cache = {}

    def reuse(key, compute, templates=()):
        if templates:
            key = (key, tuple(map(_token, templates)))
        if key not in cache:
            cache[key] = compute()
        return cache[key]

    return reuse


class Engine:
    def __init__(self):
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        spec = manifest()
        decoder = Decoder(read_blob("graphs.htu", spec["model_blob"]))
        self.variant = spec["profile"]
        for name in (
            "template",
            "frame",
            "recover",
            "boundaryRef",
            "appearance",
            "frameStep",
            "framePrepare",
            "recoverStep",
            "recoverPrepare",
            "identity",
        ):
            raw = decoder.graph(name)
            if (
                len(raw) != spec[name]["size"]
                or hashlib.sha256(raw).hexdigest() != spec[name]["sha"]
            ):
                raise ValueError("Invalid ONNX weights: " + name)
            setattr(
                self,
                name,
                ort.InferenceSession(raw, opt, providers=["CPUExecutionProvider"]),
            )

        # Bound the template cache to this engine's lifetime.
        self._cached_prepare = lru_cache(maxsize=12)(self._prepare)

    def key(self, frame, box):
        return self.template.run(None, {"crop": img(quote(frame, box))})[0][0]

    def signature(self, frame, box):
        return self.identity.run(None, {"patch": img(face(frame, box))})[0][0]

    def localize(self, frame, req, recover=False):
        c, span, a, ma, k, m, _ = req
        feed = {
            "image": img(region(frame, c, span, 224)),
            "anchor": a[None],
            "mask": ma[None],
            "memory": k[None],
            "recent": m[None],
        }
        return [x[0] for x in (self.recover if recover else self.frame).run(None, feed)]

    @staticmethod
    def _prepare(sess, a, ma):
        z = np.frombuffer(a, dtype="<f4").reshape(1, 64, 128)
        mask = np.frombuffer(ma, dtype="<f4").reshape(1, 64)
        return dict(
            zip(
                [x.name for x in sess.get_outputs()],
                sess.run(None, {"anchor": z, "mask": mask}),
                strict=True,
            )
        )

    def _estimate(self, frame, req, recover):
        c, span, a, ma, k, m, _ = req
        # Reuse constant tensors only on the exact immutable branch of a
        # validated FP32 graph, including both masks. Dynamic templates keep
        # using the unmodified graph.
        if (
            a.shape == k.shape == (64, 128)
            and ma.shape == m.shape == (64,)
            and a.dtype == k.dtype == ma.dtype == m.dtype == np.dtype("<f4")
        ):
            raw = a.tobytes()
            mask = ma.tobytes()
            if raw == k.tobytes() and mask == m.tobytes():
                prepare = self.recoverPrepare if recover else self.framePrepare
                feed = self._cached_prepare(prepare, raw, mask).copy()
                feed["image"] = img(region(frame, c, span, 224))
                sess = self.recoverStep if recover else self.frameStep
                return [x[0] for x in sess.run(None, feed)]
        return self.localize(frame, req, recover)

    def _arm(self, frame, arm, reuse):
        items = []
        for req in arm.requests():
            c, span, a, ma, k, m, _ = req
            recover = arm.lost >= 2
            # Geometry is only a first-level index. Consult full template bytes
            # on collisions, using the original dtype and shape.
            index = ("loc", recover, _token(c), type(span), _token(span))
            values = reuse(
                index, partial(self._estimate, frame, req, recover), (a, ma, k, m)
            )
            items.append(arm.propose(req, values))
        # A checked candidate has a score factor in [.47,1.24]. Discard
        # candidates strictly below the best lower bound only. The previous
        # proposal taps in edge_data and original order for ties are intact.
        if len(items) > 1:
            scores = [
                x[2] * (0.93 if x[1] == 2 else 1.06 if x[1] == 1 else 1.0)
                for x in items
            ]
            if all(np.isfinite(v) and v >= 0.0 for v in scores):
                lb = max(v * (0.47 if x[-2] else 1.0) for x, v in zip(items, scores))
                items = [
                    x
                    for x, v in zip(items, scores)
                    if v * (1.24 if x[-2] else 1.0) + 1.0e-6 >= lb
                ]
        for item in items:
            if item[-2]:
                item[-1] = reuse(
                    ("id", _token(item[0])), partial(self.signature, frame, item[0])
                )
        b, ok, _, commit, z = arm.resolve(items)
        if not np.isfinite(z).all() or not np.isfinite(b).all():
            raise FloatingPointError("Invalid trace")
        view = None
        if ok:
            view = reuse(
                ("view", _token(b)),
                lambda: self.appearance.run(
                    None,
                    {"image": img(read_view(frame, b)), "reference": arm.reference},
                )[0][0],
                (arm.reference,),
            )
        row = arm.row(b, ok, z, view)
        if commit:
            arm.commit(reuse(("template", _token(b)), lambda: self.key(frame, b)))
        return row

    def step(self, frame, track, refine):
        reuse = _memoize_frame()
        left = self._arm(frame, track.a, reuse)
        right = self._arm(frame, track.b, reuse)
        box, issued, score, j = track.policy.step(left, right)
        if refine and issued and min(box[2:]) > 0:
            box, score = _readout.apply(frame, track.a.seed, left, right, box, score, j)
        return box, issued, score


@lru_cache(maxsize=1)
def _engine():
    return Engine()


class LiteTracker:
    """One mutable tracker state per target. The ONNX sessions are shared."""

    def __init__(self, roi, mode, saved=None):
        self.version, self.digest = RELEASES[mode]
        self.recover = mode == "hex65-lite"
        self.recovery = None
        self.guarded = self.recover or mode == "hex64-lite"
        self.refine = self.guarded or mode == "hex63-lite"
        self.visibility = None
        self.rejection = None
        if self.refine:
            _readout.params()
        self.roi = [float(v) for v in roi]
        self.obj = None
        self.e = _engine()
        if saved is not None:
            allowed = {self.digest}
            if mode == "hex63-lite":
                allowed.add(PRE_RELEASE_63)
            if (
                saved.get("version") != self.version
                or saved.get("mode") != "hex61-track"
                or not isinstance(saved.get("weights"), str)
                or saved.get("weights") not in allowed
                or self.roi != saved.get("roi")
            ):
                raise ValueError("HexTrack 模型、权重或初始框与原会话不符")
            size = saved.get("size")
            if (
                not isinstance(size, list)
                or len(size) != 2
                or not all(type(k) == int and 5 <= k <= 65535 for k in size)
            ):
                raise ValueError("Invalid frame shape")
            self.dim(*size)
            try:
                self.obj = track_type().restore(
                    self.e.variant, self.shape, self.seed, saved["state"]
                )
            except (
                KeyError,
                TypeError,
                AttributeError,
                IndexError,
                OverflowError,
            ) as exc:
                raise ValueError("Invalid HexTrack checkpoint") from exc
            if type(saved["step"]) is not int or self.obj.index != saved["step"]:
                raise ValueError("Incorrect state index")
            if self.guarded:
                self.visibility = Visibility.restore(
                    saved.get("visibility"), self.obj.index, self.visibility_binding
                )
            elif "visibility" in saved:
                raise ValueError("Incompatible visibility checkpoint")

            if self.recover:
                self.recovery = Recovery.restore(
                    saved.get("recovery"), self.obj.index, self.visibility_binding, self.shape
                )
            elif "recovery" in saved:
                raise ValueError("Incompatible recovery checkpoint")

    def dim(self, w, h):
        self.orig = [w, h]
        if self.guarded:
            # Reject accidentally swapped same-frame descriptors in multi-ROI saves.
            self.visibility_binding = np.asarray([w, h, *self.roi], dtype="<f8").tobytes()
        r = min(1.0, 720 / max(w, h))
        self.shape = max(1, int(w * r + 0.5)), max(1, int(h * r + 0.5))
        self.scale = np.array([self.shape[0] / w, self.shape[1] / h] * 2)
        self.seed = (np.array(self.roi) * self.scale).astype(np.float32)

    def state(self):
        if self.obj is None:
            return None
        state = {
            "step": self.obj.index,
            "version": self.version,
            "mode": "hex61-track",
            "weights": self.digest,
            "roi": self.roi,
            "size": list(self.orig),
            "state": self.obj.state(),
        }

        if self.guarded:
            state["visibility"] = self.visibility.state(self.obj.index, self.visibility_binding)
        if self.recover:
            state["recovery"] = self.recovery.state(self.obj.index, self.visibility_binding)
        return state

    def observe(self, frame):
        if self.recover and (frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3):
            raise ValueError("hex65-lite requires a uint8 BGR frame")
        self.rejection = None
        recovery = None
        original = frame
        h, w = frame.shape[:2]
        if self.obj is None:
            self.dim(w, h)
        if self.orig != [w, h]:
            raise ValueError("Video dimensions changed")
        if (w, h) != self.shape:
            import cv2

            frame = cv2.resize(frame, self.shape, interpolation=cv2.INTER_AREA)
        if self.obj is None:
            self.obj = track_type()(
                self.e.variant,
                self.shape,
                self.seed,
                self.e.key(frame, self.seed),
                self.e.signature(frame, self.seed),
            )
            self.obj.initialize(frame, self.e, img(read_view(frame, self.seed)))
            b = clip_box(self.roi, w, h)
            s = 1.0
            if self.guarded:
                self.visibility = Visibility(original, b)
            if self.recover:
                self.recovery = Recovery(frame, clip_box(self.seed, *self.shape), self.obj.a)
        else:
            rect, accept, s = self.e.step(frame, self.obj, self.refine)
            b = clip_box(rect / self.scale, w, h) if accept else None
            reason = None
            if b is None or min(b[2:]) <= 0:
                b = None
                if self.guarded:
                    self.visibility.absent()
            elif self.guarded:
                reason = self.visibility.check(original, self.roi, b, s, self.obj.policy.evidence)
            if self.recover:
                recovery, hold = self.recovery.step(
                    frame, self.obj, self.e, img, b, s, reason, self.visibility
                )
                if recovery is not None:
                    rect, s = recovery
                    b = clip_box(rect / self.scale, w, h)
                    self.visibility.streak = self.visibility.held = 0
                    reason = None
                elif hold and reason is None:
                    reason = {"reason": "unverified_identity"}
            if b is None or min(b[2:]) <= 0:
                return []
            if reason is not None:
                self.rejection = dict(reason, box=b, score=round(s, 6))
                return []
        return [
            {
                **({"relocalization": {"reason": "confirmed_identity", "similarity": round(s, 6)}}
                   if recovery is not None else {}),
                "label": "target",
                "box": b,
                "score": round(s, 6),
                "template_id": "T00001",
                "tracker_backend": self.version,
                "accepted": True,
            }
        ]
