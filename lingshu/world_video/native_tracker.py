"""First-frame region tracking with three locally trained hex-lattice observers."""

import base64
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from typing import NamedTuple

import numpy as np

from lingshu.nn.hex_cnn import kernel_center_surround
from lingshu.world.time_core import cred_blend, cred_step

from .geometry import center, clip_box, iou
from .identity import COLOR_RING, AppearanceMemory, color_bins, contrast_regions, foreground_regions

ASSETS = Path(__file__).parent / "assets"
LEGACY_MODEL_VERSION = "hex-region-1-c17d0d94-e4d15ad1-0ce9486e"
V2_MODEL_VERSION = "hex-region-2-c17d0d94-e4d15ad1-0ce9486e"
MODEL_VERSION = "hex-region-3-c17d0d94-e4d15ad1-0ce9486e"
LONGTERM_MODEL_VERSION = "hex-region-4-c17d0d94-e4d15ad1-0ce9486e"
V5_MODEL_VERSION = "hex-region-5-c17d0d94-e4d15ad1-0ce9486e"
V6_MODEL_VERSION = "hex-region-6-c17d0d94-e4d15ad1-0ce9486e"
V7_MODEL_VERSION = "hex-region-7-c17d0d94-e4d15ad1-0ce9486e"
V8_MODEL_VERSION = "hex-region-8-c17d0d94-e4d15ad1-0ce9486e"
V9_MODEL_VERSION = "hex-region-9-c17d0d94-e4d15ad1-0ce9486e"
V10_MODEL_VERSION = "hex-region-10-c17d0d94-e4d15ad1-0ce9486e"
V11_MODEL_VERSION = "hex-region-11-c17d0d94-e4d15ad1-0ce9486e"
CONTRAST_MODELS = (V10_MODEL_VERSION, V11_MODEL_VERSION)
FOREGROUND_MODELS = (V9_MODEL_VERSION, *CONTRAST_MODELS)
EDGE_MODELS = (V8_MODEL_VERSION, *FOREGROUND_MODELS)
MEMORY_MODELS = (V6_MODEL_VERSION, V7_MODEL_VERSION, *EDGE_MODELS)
VERIFIED_MODELS = (V5_MODEL_VERSION, *MEMORY_MODELS)
LONGTERM_MODELS = (LONGTERM_MODEL_VERSION, *VERIFIED_MODELS)
APPEARANCE_PERIOD = 4
# The executor starts threads on demand. Share its budget across simultaneous sessions.
_WORKERS = ThreadPoolExecutor(max_workers=3, thread_name_prefix="native-observer")
TARGET_PIXELS = 30.24  # Apparent width and height of the nominal training box.
GRID = 32
CONTEXT = 2.8
AXIS = (np.arange(GRID, dtype=np.float32) - 15.5) * 4
POSITION = np.exp(-(AXIS[:, None] ** 2 + AXIS**2) / (2 * 23**2))
WINDOW = np.outer(np.hanning(GRID), np.hanning(GRID)).astype(np.float32)
UNIT_COLOR = np.arange(256, dtype=np.float32) / 255
DIRECTION_BIN = np.arange(256, dtype=np.uint8) % 6
SURROUND_WEIGHT = kernel_center_surround()[1]
FREQUENCY = np.fft.fftfreq(GRID) * GRID
LABEL = np.fft.rfft2(
    np.exp(-(FREQUENCY[:, None] ** 2 + FREQUENCY**2) / (2 * 1.45**2)).astype(np.float32)
)
CELL_XY = (np.arange(128) - 63.5) / (128 / CONTEXT)
INSIDE = (abs(CELL_XY[:, None]) < 0.50) & (abs(CELL_XY) < 0.50)
OUTSIDE = (abs(CELL_XY[:, None]) > 0.60) | (abs(CELL_XY) > 0.60)
INSIDE_MASK = INSIDE.astype(np.uint8)
OUTSIDE_MASK = OUTSIDE.astype(np.uint8)
INSIDE_SUPPORT = INSIDE.astype(np.float32)
COLOR_SMOOTH = np.array([0.25, 0.50, 0.25], dtype=np.float32)
COLOR_AXIS = (np.arange(10, 30) - 19.5) * (CONTEXT / 40)
COLOR_WINDOW = np.exp(-2 * (COLOR_AXIS[:, None] ** 2 + COLOR_AXIS**2))


def _crop(frame, xy, units_per_pixel, side):
    import cv2

    sx, sy = units_per_pixel
    mid = (side - 1) / 2
    matrix = np.float32(
        [[sx, 0, xy[0] - 0.5 - sx * mid], [0, sy, xy[1] - 0.5 - sy * mid]]
    )
    return cv2.warpAffine(
        frame,
        matrix,
        (side, side),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _center_surround(lattice):
    import cv2

    h, w = lattice.shape[:2]
    padded = cv2.copyMakeBorder(lattice, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    result = lattice.copy()
    # Preserve hex_conv's float32 accumulation order, including its odd-row correction.
    for y, x, odd_x in ((1, 0, 0), (1, 2, 2), (0, 0, 1), (0, 1, 2), (2, 0, 1), (2, 1, 2)):
        even = padded[y : y + h, x : x + w]
        result += SURROUND_WEIGHT * even
        if odd_x != x:
            odd = padded[y + 1 : y + h : 2, odd_x : odd_x + w]
            result[1::2] += SURROUND_WEIGHT * (odd - even[1::2])
    return result


def _cells(patch):
    import cv2

    gray = cv2.LUT(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), UNIT_COLOR)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    magnitude, angle = cv2.cartToPolar(dx, dy)
    angle *= 6 / np.pi
    lower = angle.astype(np.uint8)
    bins, fraction = cv2.LUT(lower, DIRECTION_BIN), angle - lower
    lower_votes, upper_votes = magnitude * (1 - fraction), magnitude * fraction
    masks = [cv2.compare(bins, i, cv2.CMP_EQ) for i in range(6)]
    hist = np.empty((6, GRID, GRID), np.float32)
    votes = np.empty_like(magnitude)
    for direction in range(6):
        votes.fill(0)
        cv2.copyTo(lower_votes, masks[direction], votes)
        cv2.copyTo(upper_votes, masks[direction - 1], votes)
        cv2.resize(votes, (GRID, GRID), dst=hist[direction], interpolation=cv2.INTER_AREA)
    energy = cv2.blur(np.square(hist).sum(axis=0), (3, 3))
    hist /= np.sqrt(energy + 0.00015)
    color = cv2.LUT(
        cv2.resize(patch, (GRID, GRID), interpolation=cv2.INTER_AREA), UNIT_COLOR
    )
    lattice = color.copy()
    lattice[1::2, :-1] = 0.5 * (color[1::2, :-1] + color[1::2, 1:])
    surround = _center_surround(lattice)
    color -= color.mean(axis=(0, 1))
    channels = np.empty((12, GRID, GRID), np.float32)
    np.minimum(hist, 0.9, out=channels[:6])
    np.multiply(color.transpose(2, 0, 1), 1.8, out=channels[6:9])
    np.multiply(surround.transpose(2, 0, 1), 2.5, out=channels[9:])
    channels *= WINDOW
    return channels


def _fit_filter(patch):
    import cv2

    rgb = (patch >> 4).astype(np.int32)
    bins = rgb[:, :, 0] * 256 + rgb[:, :, 1] * 16 + rgb[:, :, 2]

    def density(mask):
        hist = cv2.calcHist([patch], [0, 1, 2], mask, [16] * 3, [0, 256] * 3)
        # Smooth the first two axes as a 16-channel image, then the last axis
        # as rows. These small integer counts and dyadic weights are exact in float32.
        hist = cv2.sepFilter2D(
            hist, -1, COLOR_SMOOTH, COLOR_SMOOTH, borderType=cv2.BORDER_REPLICATE,
        )
        hist = cv2.filter2D(
            hist.reshape(-1, 16), -1, COLOR_SMOOTH[None, :], borderType=cv2.BORDER_REPLICATE,
        )
        return hist.ravel() / hist.sum()

    fg, bg = density(INSIDE_MASK), density(OUTSIDE_MASK)
    probability = (fg / (fg + bg + 0.00006))[bins]
    support = cv2.resize(
        INSIDE_SUPPORT * (0.35 + 0.65 * probability),
        (GRID, GRID),
        interpolation=cv2.INTER_AREA,
    )
    # Convolution stores the spatial filter in reversed coordinates.
    support = np.roll(support[::-1, ::-1], (1, 1), axis=(0, 1))
    spectrum = np.fft.rfft2(_cells(patch))
    energy = (spectrum.real**2 + spectrum.imag**2).sum(axis=0)
    estimate = dual = 0.0
    for penalty in (4.0, 12.0, 36.0):
        prior = estimate - dual
        residual = LABEL - (spectrum * prior).sum(axis=0)
        unconstrained = prior + spectrum.conj() * (residual / (energy + penalty))
        spatial = np.fft.irfft2(unconstrained + dual, s=(GRID, GRID), axes=(-2, -1))
        estimate = np.fft.rfft2(spatial * support)
        dual = (dual + unconstrained - estimate) / 3.0
    return estimate.astype(np.complex64)


def _signature(pixels):
    bins = (pixels >> 5).astype(np.int32)
    indices = bins[:, :, 0] * 64 + bins[:, :, 1] * 8 + bins[:, :, 2]
    hist = np.bincount(indices.ravel(), minlength=512).astype(np.float32)
    return np.sqrt(hist / hist.sum())


def _color_grid(crop):
    import cv2

    return cv2.resize(crop, (40, 40), interpolation=cv2.INTER_AREA)


def _foreground_moments(evidence):
    mass = np.maximum(0, evidence[10:30, 10:30]) * COLOR_WINDOW
    area = mass.sum()
    if area == 0:
        return None
    marginals = np.stack((mass.sum(axis=0), mass.sum(axis=1)), axis=1) / area
    position = COLOR_AXIS @ marginals
    spread = np.sqrt(np.maximum(0.0001, COLOR_AXIS**2 @ marginals - position**2))
    return position, spread, area


def scene_features(frame):
    import cv2

    scene = _signature(cv2.resize(frame, (56, 40), interpolation=cv2.INTER_AREA))
    background = cv2.cvtColor(
        cv2.resize(frame, (32, 24), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    return scene, background


def _appearance(crop):
    import cv2

    # The central 50 of 128 samples contain the selected object and its immediate edge.
    return cv2.resize(crop[39:89, 39:89], (32, 32), interpolation=cv2.INTER_AREA)


def _region_vote(rank, gx, gy, log_size, pool):
    """Decode the neighboring cells trained to predict the same region center."""
    import cv2

    response = rank
    if pool:
        response = 0.65 * rank + 0.35 * cv2.GaussianBlur(rank, (3, 3), 0.9)
    row, col = np.unravel_index(response.argmax(), response.shape)
    if not pool:
        return row, col, np.array([gx[row, col], gy[row, col]]), log_size[:, row, col]
    rows = slice(max(0, row - 1), row + 2)
    cols = slice(max(0, col - 1), col + 2)
    x, y = gx[rows, cols], gy[rows, cols]
    distance = (x - gx[row, col]) ** 2 + (y - gy[row, col]) ** 2
    weights = rank[rows, cols]
    maximum = weights.max()
    if maximum <= 0:
        return row, col, np.array([gx[row, col], gy[row, col]]), log_size[:, row, col]
    weights = (weights / maximum) ** 5 * np.exp(-distance / 90)
    weights /= weights.sum()
    point = np.array([(x * weights).sum(), (y * weights).sum()])
    return row, col, point, (weights * log_size[:, rows, cols]).sum(axis=(1, 2))


def _detail(patch):
    import cv2

    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    edges = gray - cv2.GaussianBlur(gray, (0, 0), 1.3)
    return float(np.sqrt(np.square(edges).mean()))


def _encode(array, dtype):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype)).decode("ascii")


def _restore(value, dtype, shape):
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if not isinstance(value, str) or len(value) != 4 * ((size + 2) // 3):
        raise ValueError("原生跟踪检查点尺寸错误")
    result = (
        np.frombuffer(base64.b64decode(value, validate=True), dtype=dtype)
        .reshape(shape)
        .copy()
    )
    if not np.isfinite(result).all():
        raise ValueError("原生跟踪检查点包含非有限数")
    return result


class _Candidate(NamedTuple):
    box: list
    score: float
    xy: np.ndarray
    size: np.ndarray
    patch: np.ndarray
    training_crop: np.ndarray | None


def _load_network(path, backend):
    if backend == "onnxruntime":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )

        def forward(inputs):
            return session.run(None, inputs)[0]

        return forward

    import cv2

    network = cv2.dnn.readNetFromONNX(np.fromfile(path, np.uint8))

    def forward(inputs):
        for name, tensor in inputs.items():
            network.setInput(tensor, name)
        return network.forward()

    return forward


class _Observer:
    def __init__(self, roi, name, state=None, *, pool_votes, backend):
        self.roi = roi
        self.name = name
        self.pool_votes = pool_votes
        self.xy = None
        self.misses = 0
        self.velocity = np.zeros(2)
        self.template_net, self.search_net = [
            _load_network(ASSETS / f"{name}-{role}.onnx", backend)
            for role in ("template", "search")
        ]
        if state is None:
            return
        for field in ("xy", "size", "velocity", "size_bias", "center_bias"):
            # Restore the precision of the live calibration arrays. A float64 log of
            # a float32 bias changes rankings after a long occlusion or a close tie.
            single = field in ("center_bias", "size_bias") and (
                name != "native-shape" or (field == "center_bias" and not pool_votes)
            )
            value = np.asarray(state[field], dtype=np.float32 if single else np.float64)
            if value.shape != (2,) or not np.isfinite(value).all():
                raise ValueError("原生跟踪检查点中的几何量无效")
            setattr(self, field, value)
        self.ref_score, self.misses = state["ref_score"], state["misses"]
        if (
            np.min(self.size) <= 0
            or np.min(self.size_bias) <= 0
            or type(self.misses) is not int
            or self.misses < 0
            or not 0 <= self.ref_score <= 1
        ):
            raise ValueError("原生跟踪检查点参数无效")
        self.first = _restore(state["first"], "<f4", (1, 16, 32))
        self.recent = _restore(state["recent"], "<f4", (1, 16, 32))
        self.anchor_crop = _restore(state["anchor_crop"], "u1", (128, 128, 3))
        self.adaptive = _restore(state["adaptive"], "<c8", (12, GRID, GRID // 2 + 1))
        self.previous_patch = _restore(state["previous_patch"], "u1", (32, 32, 3))
        self.scene = _restore(state["scene"], "<f4", (512,))
        self._prepare_anchor()
        self._refresh_search()

    def _prepare_anchor(self):
        self.fixed = _fit_filter(self.anchor_crop)
        patch = self.anchor_view = _appearance(self.anchor_crop)
        self.anchor_signature = _signature(patch)
        self.anchor_detail = _detail(patch)
        self.anchor_keys = self.first / np.maximum(np.linalg.norm(self.first, axis=2, keepdims=True), 1e-5)

    def _refresh_search(self):
        keys = 0.38 * self.first + 0.62 * self.recent
        self.search_keys = keys / np.maximum(np.linalg.norm(keys, axis=2, keepdims=True), 1e-5)
        self.search_filter = 0.12 * self.fixed + 0.88 * self.adaptive

    def state(self):
        if self.xy is None:
            return None
        return {
            "xy": self.xy.tolist(),
            "size": self.size.tolist(),
            "velocity": self.velocity.tolist(),
            "size_bias": self.size_bias.tolist(),
            "center_bias": self.center_bias.tolist(),
            "ref_score": self.ref_score,
            "misses": self.misses,
            "first": _encode(self.first, "<f4"),
            "recent": _encode(self.recent, "<f4"),
            "anchor_crop": _encode(self.anchor_crop, "u1"),
            "adaptive": _encode(self.adaptive, "<c8"),
            "previous_patch": _encode(self.previous_patch, "u1"),
            "scene": _encode(self.scene, "<f4"),
        }

    def _units(self, size):
        if self.name != "native-shape":
            return size
        aspect = np.clip(size[0] / size[1], 0.16, 6.0) ** 0.34
        return size / np.array([aspect, 1 / aspect])

    def _describe(self, frame):
        import cv2

        pixels = _crop(frame, self.xy, self._units(self.size) / TARGET_PIXELS, 64)
        blob = cv2.dnn.blobFromImage(pixels, 1 / 127.5, mean=(127.5,) * 3)
        return self.template_net({"template": blob}).reshape(1, 16, 32).copy()

    def _response(self, frame, origin, extent, *, anchor=False):
        import cv2

        pixels = _crop(frame, origin, self._units(extent) / TARGET_PIXELS, 128)
        keys = self.anchor_keys if anchor else self.search_keys
        blob = cv2.dnn.blobFromImage(pixels, 1 / 127.5, mean=(127.5,) * 3)
        return self.search_net({"search": blob, "keys": keys})[0]

    def _initialize(self, frame, scene):
        h, w = frame.shape[:2]
        box = clip_box(self.roi, w, h)
        if min(box[2:]) < 8:
            raise ValueError("目标框需要位于画面内，宽高至少 8 像素")
        self.xy, self.size = np.array(center(box)), np.array(box[2:], dtype=float)
        self.anchor_crop = _crop(frame, self.xy, self.size * (CONTEXT / 128), 128)
        if self.anchor_crop.std(axis=(0, 1)).max() < 2:
            raise ValueError("请选中有可见纹理或边缘的物体")
        self.first = self._describe(frame)
        self.recent = self.first.copy()
        self._prepare_anchor()
        self.adaptive = self.fixed.copy()
        self._refresh_search()
        self.previous_patch = _appearance(self.anchor_crop)
        self.scene = scene
        raw = self._response(frame, self.xy, self.size)
        confidence = 1 / (1 + np.exp(-np.clip(raw[0], -60, 60)))
        if self.name == "native-shape":
            log_size = (
                np.clip(raw[3:5], -1.8, 1.8)
                + np.log(self._units(self.size) / self.size)[:, None, None]
            )
        else:
            log_size = np.clip(raw[3:5], -1.3, 1.3)
        rank = (
            confidence * np.exp(-0.22 * abs(log_size).sum(0)) * (0.78 + 0.22 * POSITION)
        )
        gx, gy = AXIS[None, :] + 8 * raw[1], AXIS[:, None] + 8 * raw[2]
        r, c, point, measure = _region_vote(rank, gx, gy, log_size, self.pool_votes)
        self.size_bias = np.clip(np.exp(measure), 0.58, 1.62)
        self.center_bias = np.clip(point / TARGET_PIXELS, -0.24, 0.24)
        self.ref_score = float(confidence[r, c])
        return box

    def _locate(self, frame, origin, extent, *, anchor=False):
        import cv2

        raw = self._response(frame, origin, extent, anchor=anchor)
        units = self._units(extent)
        confidence = 1 / (1 + np.exp(-np.clip(raw[0], -60, 60)))
        gx, gy = AXIS[None, :] + 8 * raw[1], AXIS[:, None] + 8 * raw[2]
        patch = _crop(frame, origin, extent * (CONTEXT / 128), 128)
        weights = self.fixed if anchor else self.search_filter
        spectrum = (weights * np.fft.rfft2(_cells(patch))).sum(axis=0)
        response = np.fft.fftshift(
            np.fft.irfft2(spectrum, s=(GRID, GRID), axes=(-2, -1))
        ).astype(np.float32)
        to_grid = GRID / (TARGET_PIXELS * CONTEXT)
        support = cv2.remap(
            response,
            GRID / 2 + gx * np.float32(to_grid * units[0] / extent[0]),
            GRID / 2 + gy * np.float32(to_grid * units[1] / extent[1]),
            cv2.INTER_LINEAR,
        )
        log_size = raw[3:5] - np.log(self.size_bias)[:, None, None]
        log_size_delta = log_size + np.log(units / (extent if anchor else self.size))[:, None, None]
        penalty = np.exp(-0.26 * np.abs(log_size_delta).sum(0))
        rank = (
            (confidence + 0.65 * np.clip(support, 0, 0.7))
            * penalty
            * (0.72 + 0.28 * POSITION)
        )
        r, c, point, measure = _region_vote(rank, gx, gy, log_size, self.pool_votes)
        score = float(confidence[r, c])
        offset = (point / TARGET_PIXELS - 0.7 * self.center_bias) * (units / extent)
        ir, ic = np.unravel_index(response.argmax(), response.shape)
        peak = float(response[ir, ic])
        contrast = (peak - float(response.mean())) / max(float(response.std()), 1e-6)
        local = (np.array([ic, ir]) - GRID / 2) * (CONTEXT / GRID)
        if np.linalg.norm(local - offset) < 0.44 and contrast > 5:
            amount = min(0.68, 0.15 + 1.7 * peak)
            offset += amount * (local - offset)
        elif score < 0.45 and contrast > 7 and peak > 0.12:
            offset = local
        return (
            score,
            origin + offset * extent,
            units * np.exp(np.clip(measure, -1.8, 1.8)),
            peak,
            contrast,
        )

    def _recover(self, frame):
        import cv2

        # Compare in the object's coordinate system and bound the full-frame search cost.
        height, width = frame.shape[:2]
        source_size = np.array([width, height])
        ratio = np.minimum(28 / self.size, 576 / source_size)
        dims = np.maximum(1, np.rint(ratio * source_size)).astype(int)
        ratio = dims / source_size
        image = cv2.resize(frame, tuple(dims), interpolation=cv2.INTER_AREA)
        views = (
            (_appearance(self.anchor_crop), np.array(self.roi[2:])),
            (self.previous_patch, self.size),
        )
        best = 0.70
        proposal = None
        for view, extent in views:
            if _detail(view) < 1.0:
                continue
            for zoom in (0.82, 1.0, 1.22):
                patch_size = np.rint(
                    ratio * extent * (50 * CONTEXT / 128) * zoom
                ).astype(int)
                if min(patch_size) < 7 or (patch_size > dims).any():
                    continue
                template = cv2.resize(
                    view, tuple(patch_size), interpolation=cv2.INTER_AREA
                )
                similarity = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
                _, score, _, point = cv2.minMaxLoc(similarity)
                if score > best:
                    best = score
                    proposal = (
                        (np.asarray(point) + patch_size / 2) / ratio,
                        extent * zoom,
                    )
        if proposal is None:
            return None
        origin, extent = proposal
        score, xy, size, peak, contrast = self._locate(frame, origin, extent)
        if np.linalg.norm((xy - origin) / extent) > 0.42 or score < 0.48:
            return None
        mid = 0.5 * (xy + origin)
        appearance = _appearance(_crop(frame, mid, extent * (CONTEXT / 128), 128))
        signature = _signature(appearance)
        identity = max(
            signature @ self.anchor_signature,
            signature @ _signature(self.previous_patch),
        )
        if identity < 0.60 or (best < 0.79 and peak < 0.11):
            return None
        return max(score, best), mid, np.sqrt(size * extent), max(peak, 0.14), contrast

    def propose(self, frame, scene, legacy):
        h, w = frame.shape[:2]
        origin = np.clip(self.xy + 0.64 * self.velocity, (0, 0), (w - 1, h - 1))
        extent = self.size * min(1.55, 1 + 0.06 * self.misses)
        score, xy, size, peak, contrast = self._locate(frame, origin, extent)
        if (
            self.name == "native-shape"
            and self.misses >= 2
            and (self.misses <= 4 or self.misses % 6 == 0)
        ):
            recovered = self._recover(frame)
            if recovered is not None:
                score, xy, size, peak, contrast = recovered
        xy = np.clip(xy, (0, 0), (w - 1, h - 1))
        change = np.log(np.clip(size / self.size, 0.62, 1.58))
        change = np.sign(change) * np.maximum(0, abs(change) - 0.025)
        original = np.array(self.roi[2:] if legacy else clip_box(self.roi, w, h)[2:])
        # A persistent size bias can progressively shrink the crop onto a small part.
        adjustment = (
            0.22 * change
            if legacy
            else 0.21 * change + 0.035 * np.log(original / self.size)
        )
        size = np.clip(
            self.size * np.exp(adjustment),
            np.maximum(6, original * 0.25),
            np.minimum((w, h), original * 4),
        )
        crop = _crop(frame, xy, size * (CONTEXT / 128), 128)
        patch = _appearance(crop)
        if score < max(0.31, 0.43 * self.ref_score) and (peak < 0.12 or contrast < 5.5):
            return None
        if self.name == "native-shape":
            color = _signature(patch)
            identity = max(
                color @ self.anchor_signature, color @ _signature(self.previous_patch)
            )
            texture_floor = min(self.anchor_detail, _detail(self.previous_patch))
            changed_scene = scene @ self.scene < 0.63 and (
                identity < 0.68 or peak < 0.085
            )
            if (
                changed_scene
                or _detail(patch) < max(0.8, 0.17 * texture_floor)
                or (identity < 0.34 and peak < 0.14 and score < 0.83)
            ):
                return None
        box = clip_box((*(xy - size / 2), *size), w, h)
        can_learn = score > 0.50 and (peak > 0.07 or score > 0.76)
        return _Candidate(box, score, xy, size, patch, crop if can_learn else None)

    def damp_velocity(self, decay):
        self.velocity[:] = [cred_step(v, decay) for v in self.velocity]

    def miss(self):
        self.misses += 1
        self.damp_velocity(0.45)

    def accept(self, candidate, scene):
        incoming = 0.5 * (candidate.xy - self.xy) / (1 + self.misses)
        self.velocity[:] = [
            cred_blend(previous, step, retain=0.5)
            for previous, step in zip(self.velocity, incoming, strict=True)
        ]
        self.xy, self.size = candidate.xy, candidate.size
        self.previous_patch, self.scene = candidate.patch, scene
        self.misses = 0

    def learn(self, frame, crop, legacy):
        self.recent += (0.10 if legacy else 0.22) * (
            self._describe(frame) - self.recent
        )
        self.adaptive += (0.075 if legacy else 0.17) * (
            _fit_filter(crop) - self.adaptive
        )
        self._refresh_search()


def verified_v12_available():
    """与新建遮挡核验会话共用 ONNX Runtime 探测。"""
    return find_spec("onnxruntime") is not None


class NativeTracker:
    """Follow a single ROI using appearance, video-pair and aspect-preserving observers."""

    def __init__(self, roi, state=None, *, longterm=False, verify_identity=False, model=None):
        self._v2 = None
        if state is not None and isinstance(state, dict) and state.get("model") == VERIFIED_MODEL_VERSION:
            self.model = VERIFIED_MODEL_VERSION
            self.legacy = False
            self.backend = state.get("backend")
            if self.backend != "onnxruntime":
                raise ValueError("原生跟踪检查点的推理引擎无效")
            if find_spec("onnxruntime") is None:
                raise ValueError("此会话需要 ONNX Runtime CPU，请安装 lingshu[video]")
            self._v2 = _HexTrackV2(roi, state)
            self.frames = self._v2.frames
            self.misses = self._v2.misses
            return
        if state is None and (
            model == VERIFIED_MODEL_VERSION
            or (model is None and verify_identity and verified_v12_available())
        ):
            if find_spec("onnxruntime") is None:
                raise ValueError("此会话需要 ONNX Runtime CPU，请安装 lingshu[video]")
            self.model = VERIFIED_MODEL_VERSION
            self.legacy = False
            self.backend = "onnxruntime"
            self._v2 = _HexTrackV2(roi, None)
            self.frames = 0
            self.misses = 0
            return
        names = ("native", "native-motion", "native-shape")
        if state is not None:
            if not isinstance(state, dict) or state.get("model") not in (
                LEGACY_MODEL_VERSION,
                V2_MODEL_VERSION,
                MODEL_VERSION,
                *LONGTERM_MODELS,
            ):
                raise ValueError("原生跟踪检查点的模型版本不符")
            branches = state.get("observers")
            counters = state.get("divergence")
            if (
                not isinstance(branches, dict)
                or set(branches) != set(names)
                or not all(isinstance(branch, dict) for branch in branches.values())
                or not isinstance(counters, list)
                or len(counters) != len(names)
                or any(
                    type(n) is not int or n < 0
                    for n in [state.get("misses"), *counters]
                )
            ):
                raise ValueError("原生跟踪检查点状态无效")
        if model is not None:
            if model not in (LEGACY_MODEL_VERSION, V2_MODEL_VERSION, MODEL_VERSION, *LONGTERM_MODELS):
                raise ValueError("原生跟踪检查点的模型版本不符")
            initial_model = model
        else:
            initial_model = LONGTERM_MODEL_VERSION if longterm else MODEL_VERSION
            if verify_identity:
                initial_model = V11_MODEL_VERSION
        self.model = state["model"] if state is not None else initial_model
        self.legacy = self.model == LEGACY_MODEL_VERSION
        self.backend = "opencv"
        pool_votes = self.model in (MODEL_VERSION, *LONGTERM_MODELS)
        if pool_votes:
            if state is None:
                if find_spec("onnxruntime") is not None:
                    self.backend = "onnxruntime"
            else:
                self.backend = state.get("backend")
                if self.backend not in ("opencv", "onnxruntime"):
                    raise ValueError("原生跟踪检查点的推理引擎无效")
                if self.backend == "onnxruntime" and find_spec("onnxruntime") is None:
                    raise ValueError(
                        "此会话需要 ONNX Runtime CPU，请安装 lingshu[video]"
                    )
        self.frames = state.get("frames") if state and not self.legacy else 0
        if type(self.frames) is not int or self.frames < (
            1 if state and not self.legacy else 0
        ):
            raise ValueError("原生跟踪检查点帧序号无效")
        self.observers = [
            _Observer(
                roi,
                name,
                state["observers"][name] if state else None,
                pool_votes=pool_votes,
                backend=self.backend,
            )
            for name in names
        ]
        self.misses = state["misses"] if state else 0
        self.view = _restore(state["view"], "u1", (32, 32, 3)) if state else None
        self.background = (
            _restore(state["background"], "u1", (24, 32)) if state else None
        )
        self.full_color = (
            _restore(state["full_color"], "<f4", (512,)) if state else None
        )
        self.divergence = list(state["divergence"]) if state else [0, 0, 0]
        self.search_after_exit = (
            self.model in EDGE_MODELS and state is not None and "edge_search" in state
        )
        self.reentry_box = state["edge_search"] if self.search_after_exit else None
        self.unobserved = 0
        self.contrast_box = None
        if state is not None and self.model in CONTRAST_MODELS:
            self.unobserved = state.get("unobserved", 0)
            self.contrast_box = state.get("contrast_box")
            if type(self.unobserved) is not int or not 0 <= self.unobserved < self.frames:
                raise ValueError("小目标重搜的缺失计数无效")
            if self.contrast_box is not None and (
                self.unobserved <= 6 or not isinstance(self.contrast_box, list) or len(self.contrast_box) != 4
                or any(type(v) is not int or v < 0 for v in self.contrast_box) or min(self.contrast_box[2:]) < 1
            ):
                raise ValueError("小目标重搜的候选框无效")
        if self.reentry_box is not None and (
            not isinstance(self.reentry_box, list) or len(self.reentry_box) != 4
            or any(type(v) is not int or v < 0 for v in self.reentry_box)
            or min(self.reentry_box[2:]) < 1
        ):
            raise ValueError("原生跟踪检查点中的出画重搜状态无效")
        if state and self.model in VERIFIED_MODELS:
            self._prepare_identity(state)

    def _prepare_identity(self, state=None):
        grid = _color_grid(self.observers[0].anchor_crop)
        if self.model in CONTRAST_MODELS:
            import cv2
            gray = cv2.cvtColor(grid, cv2.COLOR_BGR2GRAY)
            self.anchor_contrast = gray[14:26, 14:26].mean() - gray[COLOR_RING].mean()
        bins = color_bins(grid)
        target, surround = bins[14:26, 14:26], bins[COLOR_RING]
        fg = np.bincount(target.ravel(), minlength=512) / target.size
        bg = np.bincount(surround, minlength=512) / surround.size
        self.color_weights = (fg - bg) / (fg + bg + 0.0005)
        self.color_separation = float((fg - bg) @ self.color_weights)
        self.first_moments = _foreground_moments(self.color_weights[bins])
        if self.model in MEMORY_MODELS:
            samples = None
            if state is not None:
                entries = state.get("identity_samples")
                if not isinstance(entries, list) or not 1 <= len(entries) <= AppearanceMemory.MAX_SAMPLES:
                    raise ValueError("原生跟踪检查点的外观样本数量无效")
                samples = []
                for entry in entries:
                    if (not isinstance(entry, list) or len(entry) != 2 or type(entry[0]) is not int
                            or not 1 <= entry[0] <= self.frames or
                            (samples and entry[0] - samples[-1][0] < AppearanceMemory.SAMPLE_INTERVAL)):
                        raise ValueError("原生跟踪检查点的外观样本帧号无效")
                    samples.append((entry[0], _restore(entry[1], "u1", (16, 16, 3))))
            self.identity_memory = AppearanceMemory(
                grid, samples, use_foreground_margin=self.model in (V7_MODEL_VERSION, *EDGE_MODELS)
            )

    def _verified_box(self, frame, box, bins, view):
        import cv2

        if self.color_separation >= 0.50:
            evidence = self.color_weights[bins]
            separation = self.color_separation
            contrast = evidence[14:26, 14:26].mean() - evidence[COLOR_RING].mean()
            if contrast < 0.55 * (separation - 0.50):
                pattern = cv2.matchTemplate(view, self.observers[0].anchor_view, cv2.TM_CCOEFF_NORMED).item()
                if pattern < min(0.35, 0.15 + 0.25 * (separation - 0.50)):
                    return None
            if separation >= 1.0 and contrast > 0 and self.first_moments is not None:
                current = _foreground_moments(evidence)
                initial_center, initial_spread, initial_area = self.first_moments
                if current is not None and current[2] > 0.25 * initial_area:
                    size = np.asarray(box[2:])
                    offset = np.clip(current[0] - initial_center, -0.20, 0.20) * size
                    extent = np.sqrt(np.clip(current[1] / initial_spread, 0.75, 1.30)) * size
                    origin = center(box) + offset - extent / 2
                    box = clip_box((*origin, *extent), frame.shape[1], frame.shape[0])
        return box

    def _observation(self, frame, box, score, crop, view):
        """Refine only the reported observation. Search state keeps its own trajectory."""
        if self.model in VERIFIED_MODELS:
            grid = _color_grid(crop)
            bins = color_bins(grid)
            measured = self._verified_box(frame, box, bins, view)
            if self.model in MEMORY_MODELS:
                if not self.identity_memory.accepts(grid, bins, self.frames, measured is not None):
                    return []
            elif measured is None:
                return []
            if measured is not None:
                box = measured
        return [{"label": "target", "box": box, "score": score, "template_id": "T00001"}]

    def state(self):
        if self._v2 is not None:
            return self._v2.state()
        if self.observers[0].xy is None:
            return None
        return {
            "model": self.model,
            **(
                {"backend": self.backend}
                if self.model in (MODEL_VERSION, *LONGTERM_MODELS)
                else {}
            ),
            **({} if self.legacy else {"frames": self.frames}),
            **({"identity_samples": [[s.frame, _encode(s.tile, "u1")] for s in self.identity_memory.samples]}
               if self.model in MEMORY_MODELS else {}),
            **({"edge_search": self.reentry_box} if self.search_after_exit else {}),
            **({"unobserved": self.unobserved, "contrast_box": self.contrast_box}
               if self.model in CONTRAST_MODELS and self.unobserved else {}),
            "misses": self.misses,
            "observers": {o.name: o.state() for o in self.observers},
            "view": _encode(self.view, "u1"),
            "background": _encode(self.background, "u1"),
            "full_color": _encode(self.full_color, "<f4"),
            "divergence": self.divergence,
        }

    def _miss(self):
        self.misses += 1
        if not self.legacy:
            for obs in self.observers:
                obs.miss()
        return []

    def _find_after_cut(self, frame, *, anchor_only=False):
        """Locate a saved appearance without using the preceding shot's coordinates."""
        import cv2

        key = self.observers[0]
        dims = np.array([frame.shape[1], frame.shape[0]])
        first_box = clip_box(key.roi, *dims)
        first_size = np.array(first_box[2:])
        ratio = np.minimum(24 / first_size, 320 / dims)
        small = np.maximum(1, np.rint(dims * ratio)).astype(int)
        ratio = small / dims
        image = cv2.resize(frame, tuple(small), interpolation=cv2.INTER_AREA)
        if cv2.meanStdDev(image)[1].max() < 1.0:
            return None
        # A returning shot may put the object near its original location. Only
        # the immutable first-frame keys and filter may corroborate this guess.
        origin = np.asarray(center(first_box))
        confidence, position, measured, peak, contrast = key._locate(
            frame, origin, first_size, anchor=True
        )
        extent = np.sqrt(
            first_size * np.clip(measured, 0.55 * first_size, 1.8 * first_size)
        )
        crop = _crop(frame, position, extent * (CONTEXT / 128), 128)
        view = _appearance(crop)
        color = float(_signature(view) @ key.anchor_signature)
        pattern = cv2.matchTemplate(view, key.anchor_view, cv2.TM_CCOEFF_NORMED).item()
        if (
            confidence > 0.55
            and contrast > 5
            and peak > 0.085
            and color > 0.61
            and (pattern > 0.30 or color > 0.76 and peak > 0.15)
            and (position >= 0).all()
            and (position < dims).all()
        ):
            return position, extent, crop, view, confidence
        references = [(key.anchor_view, first_size)]
        if not anchor_only:
            references.append((self.view, key.size))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        best = None
        best_score = 0.69
        for view, extent in references:
            if _detail(view) < 1.0:
                continue
            reference_color = _signature(view)
            for zoom in (0.72, 1.0, 1.42, 2.0):
                size = extent * zoom
                if (size < np.maximum(6, first_size * 0.25)).any() or (
                    size > np.minimum(dims, first_size * 4)
                ).any():
                    continue
                pixels = np.rint(size * ratio * (50 * CONTEXT / 128)).astype(int)
                if min(pixels) < 6 or (pixels > small).any():
                    continue
                template = cv2.resize(view, tuple(pixels), interpolation=cv2.INTER_AREA)
                gray_template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
                if cv2.meanStdDev(gray_template)[1].item() < 1.0:
                    continue
                similarity = cv2.matchTemplate(
                    gray,
                    gray_template,
                    cv2.TM_CCOEFF_NORMED,
                )
                _, correlation, _, point = cv2.minMaxLoc(similarity)
                if correlation < 0.45:
                    continue
                xy = (np.asarray(point) + pixels / 2) / ratio
                crop = _crop(frame, xy, size * (CONTEXT / 128), 128)
                appearance = _appearance(crop)
                color = float(_signature(appearance) @ reference_color)
                if correlation < 0.60:
                    # The outer samples include a sliver of the old background.
                    interior = cv2.matchTemplate(
                        appearance[2:-2, 2:-2], view[2:-2, 2:-2], cv2.TM_CCOEFF_NORMED
                    ).item()
                    if (
                        interior < 0.80
                        or color < 0.68
                        or _detail(view[2:-2, 2:-2]) < 1.0
                    ):
                        continue
                    correlation = interior
                score = 0.65 * correlation + 0.35 * color
                if color >= 0.59 and score > best_score:
                    best_score = score
                    best = xy, size, crop, appearance, score
        return best

    def _reacquire(self, frame, scene, background):
        found = self._find_after_cut(frame)
        if found is None:
            return self._miss()
        return self._accept_recovery(frame, scene, background, found)

    def _after_exit(self, frame):
        # Keep local tracking live and confirm a distant proposal on the very next frame.
        if self.reentry_box is None and self.frames % 6:
            return None
        found = self._find_after_cut(frame, anchor_only=True)
        if found is None or found[-1] < 0.82:
            found = None
            if self.model in FOREGROUND_MODELS and (self.misses >= 2 or self.reentry_box is not None):
                found = self._foreground_recovery(frame)
        if found is None:
            self.reentry_box = None
            return None
        xy, size = found[:2]
        box = clip_box((*(xy - size / 2), *size), frame.shape[1], frame.shape[0])
        if self.reentry_box is None or iou(self.reentry_box, box) < 0.5:
            self.reentry_box = box
            return None
        self.search_after_exit = False
        self.reentry_box = None
        if not self.misses:
            tracked = [(*(o.xy - o.size / 2), *o.size) for o in self.observers]
            if sum(iou(previous, box) >= 0.5 for previous in tracked) >= 2:
                return None
        return found

    def _foreground_recovery(self, frame):
        import cv2

        key = self.observers[0]
        dims = frame.shape[1::-1]
        first_size = np.array(clip_box(key.roi, *dims)[2:])
        regions = []
        for strength, box, xy, extent in foreground_regions(frame, self.color_weights, first_size):
            view = _appearance(_crop(frame, xy, extent * (CONTEXT / 128), 128))
            color = float(_signature(view) @ key.anchor_signature)
            pattern = cv2.matchTemplate(view, key.anchor_view, cv2.TM_CCOEFF_NORMED).item()
            rank = 0.40 * strength + 0.35 * color + 0.25 * max(0, pattern)
            regions.append((rank, box, xy, extent))
        checked = []
        best = None
        best_rank = 0.0
        for _, box, xy, extent in sorted(regions, key=lambda region: region[0], reverse=True):
            if any(iou(box, previous) > 0.45 for previous in checked):
                continue
            if len(checked) == 3:
                break
            checked.append(box)
            conf, pos, measured, peak, contrast = key._locate(frame, xy, extent, anchor=True)
            if (conf < 0.65 or peak <= 0.12 or contrast < 5 or
                    np.linalg.norm((pos - xy) / extent) > 0.50 or (pos < 0).any() or (pos >= dims).any()):
                continue
            size = np.sqrt(extent * np.clip(measured, 0.55 * extent, 1.8 * extent))
            crop = _crop(frame, pos, size * (CONTEXT / 128), 128)
            view = _appearance(crop)
            pattern = cv2.matchTemplate(view, key.anchor_view, cv2.TM_CCOEFF_NORMED).item()
            rank = conf * (0.5 + 0.5 * pattern)
            if pattern >= 0.22 and rank > best_rank:
                best_rank = rank
                best = pos, size, crop, view, conf
        return best

    def _contrast_recovery(self, frame):
        import cv2

        key = self.observers[0]
        dims = frame.shape[1::-1]
        first_size = np.asarray(clip_box(key.roi, *dims)[2:])
        if first_size.prod() > 0.012 * dims[0] * dims[1] or abs(self.anchor_contrast) < 15:
            return None
        candidates = []
        for strength, box, xy, extent in contrast_regions(frame, first_size, np.sign(self.anchor_contrast)):
            view = _appearance(_crop(frame, xy, extent * (CONTEXT / 128), 128))
            pattern = cv2.matchTemplate(view, key.anchor_view, cv2.TM_CCOEFF_NORMED).item()
            color = float(_signature(view) @ key.anchor_signature)
            rank = 0.35 * strength + 0.4 * max(0, pattern) + 0.25 * color
            candidates.append((rank, box, xy, extent))
        checked = []
        best, best_rank = None, 0.0
        for rank, box, xy, extent in sorted(candidates, key=lambda c: c[0], reverse=True):
            if any(iou(box, previous) > 0.4 for previous in checked):
                continue
            checked.append(box)
            score, pos, measured, peak, contrast = key._locate(frame, xy, extent, anchor=True)
            if score >= 0.45 and peak >= 0.25 and contrast >= 4.5 and (pos >= 0).all() and (pos < dims).all():
                size = np.sqrt(extent * np.clip(measured, 0.55 * extent, 1.8 * extent))
                crop = _crop(frame, pos, size * (CONTEXT / 128), 128)
                view = _appearance(crop)
                pattern = cv2.matchTemplate(view, key.anchor_view, cv2.TM_CCOEFF_NORMED).item()
                color = float(_signature(view) @ key.anchor_signature)
                quality = 0.3 * (pattern + color) + 0.15 * rank + 0.25 * score
                if pattern >= 0.28 and color >= 0.63 and quality > best_rank:
                    best, best_rank = (pos, size, crop, view, score), quality
            if len(checked) == 4:
                break
        return best

    def _accept_recovery(self, frame, scene, background, found):
        xy, size, crop, view, score = found
        box = clip_box((*(xy - size / 2), *size), frame.shape[1], frame.shape[0])
        adaptive = _fit_filter(crop)
        for observer in self.observers:
            observer.xy, observer.size = xy.copy(), size.copy()
            observer.velocity.fill(0)
            observer.misses = 0
            observer.previous_patch, observer.scene = view, scene
            observer.recent = 0.5 * observer.first + 0.5 * observer._describe(frame)
            observer.adaptive = 0.55 * observer.fixed + 0.45 * adaptive
            observer._refresh_search()
        self.misses = 0
        self.divergence = [0, 0, 0]
        self.view, self.background, self.full_color = view, background, scene
        if self.model in VERIFIED_MODELS:
            crop = _crop(frame, center(box), np.asarray(box[2:]) * (CONTEXT / 128), 128)
            view = _appearance(crop)
        return self._observation(frame, box, score, crop, view)

    def _commit(self, frame, scene, candidates, box):
        training = []
        for obs, item in zip(self.observers, candidates, strict=True):
            if item is None:
                obs.miss()
                continue
            obs.accept(item, scene)
            if item.training_crop is not None and (
                self.legacy
                or (self.frames % APPEARANCE_PERIOD == 0 and iou(item.box, box) >= 0.35)
            ):
                training.append(
                    _WORKERS.submit(obs.learn, frame, item.training_crop, self.legacy)
                )
        for future in training:
            future.result()

    def observe(self, frame, *, features=None):
        if self._v2 is not None:
            result = self._v2.observe(frame, features=features)
            self.frames = self._v2.frames
            self.misses = self._v2.misses
            return result
        scene, background = scene_features(frame) if features is None else features
        observed = self._observe_local(frame, scene, background)
        if self.model not in CONTRAST_MODELS:
            return observed
        if observed:
            self.unobserved = 0
            self.contrast_box = None
            return observed
        self.unobserved += 1
        if self.unobserved <= 6 or (self.contrast_box is None and self.frames % 6):
            return []
        # Recheck the immutable anchor on every supplementary observation. A
        # distant lookalike must never move or train the three local observers.
        previous, self.contrast_box = self.contrast_box, None
        found = self._contrast_recovery(frame)
        if found is None:
            return []
        xy, size, crop, view, score = found
        box = clip_box((*(xy - size / 2), *size), *frame.shape[1::-1])
        measured = self._verified_box(frame, box, color_bins(_color_grid(crop)), view)
        if measured is None:
            return []
        self.contrast_box = measured
        if previous is None or iou(previous, measured) < 0.5:
            return []
        # Retain the next-frame search for weak proposals, and require visible
        # texture before reporting a match based on coarse luminance and color.
        if self.model == V11_MODEL_VERSION and _detail(view) < 0.5 * self.observers[0].anchor_detail:
            return []
        return [{"label": "target", "box": measured, "score": score, "template_id": "T00001"}]

    def _observe_local(self, frame, scene, background):
        import cv2

        if self.view is None:
            futures = [
                _WORKERS.submit(obs._initialize, frame, scene) for obs in self.observers
            ]
            initial_boxes = [future.result() for future in futures]
            box = initial_boxes[0]
            if self.model in VERIFIED_MODELS:
                self._prepare_identity()
            self.view = _appearance(self.observers[0].anchor_crop)
            self.background, self.full_color = background, scene
            self.frames = 1
            return [
                {"label": "target", "box": box, "score": 1.0, "template_id": "T00001"}
            ]

        self.frames += 1
        if self.model in EDGE_MODELS and self.misses == 2 and not self.search_after_exit:
            dims = np.asarray([frame.shape[1], frame.shape[0]])
            # A clipped target can leave a confident local match on nearby scenery.
            edges = [np.r_[o.xy / o.size, (dims - o.xy) / o.size] < 0.25 for o in self.observers]
            self.search_after_exit = bool(np.any(np.sum(edges, axis=0) >= 2))
        if self.search_after_exit:
            found = self._after_exit(frame)
            if found is not None:
                return self._accept_recovery(frame, scene, background, found)
        brightness_change = cv2.absdiff(background, self.background).mean()
        structure = cv2.matchTemplate(
            background, self.background, cv2.TM_CCOEFF_NORMED
        ).item()
        if self.model in LONGTERM_MODELS and (
            (brightness_change > 20 and structure < 0.55)
            or (self.misses >= 2 and structure < 0.70)
        ):
            return self._reacquire(frame, scene, background)
        futures = [
            _WORKERS.submit(obs.propose, frame, scene, self.legacy)
            for obs in self.observers
        ]
        candidates = [future.result() for future in futures]
        if self.legacy:
            # An unfinished v1 session keeps its original per-observer update order.
            self._commit(frame, scene, candidates, None)
        results = [item for item in candidates if item is not None]
        if not results:
            return self._miss()
        overlap = np.array(
            [[iou(left.box, right.box) for right in results] for left in results]
        )
        closest = np.argmax(overlap.sum(axis=1))
        weights = np.maximum(0, overlap[closest] - 0.12) ** 2
        boxes = np.asarray([item.box for item in results])
        box = clip_box(
            np.average(boxes, weights=weights, axis=0), frame.shape[1], frame.shape[0]
        )
        score = float(np.average([item.score for item in results], weights=weights))
        crop = _crop(frame, center(box), np.asarray(box[2:]) * (CONTEXT / 128), 128)
        view = _appearance(crop)
        key = self.observers[0]
        signature = _signature(view)
        identity = max(
            signature @ key.anchor_signature, signature @ _signature(self.view)
        )
        changed = scene @ self.full_color < 0.66 or (
            brightness_change > 31 and structure < 0.33
        )
        same_view = max(
            cv2.matchTemplate(view, prior, cv2.TM_CCOEFF_NORMED).item()
            for prior in (self.view, key.anchor_view)
        )
        if (
            _detail(view) < max(0.75, 0.18 * min(key.anchor_detail, _detail(self.view)))
            or (changed and (identity < 0.56 or same_view < 0.30))
            or identity < 0.30
            and same_view < 0.18
        ):
            return self._miss()
        if not self.legacy:
            self._commit(frame, scene, candidates, box)
        self.misses = 0
        self.background = background
        self.view = view
        self.full_color = scene
        if (overlap[closest] > 0.58).sum() >= 2:
            mid, extent = np.asarray(center(box)), np.asarray(box[2:], dtype=float)
            for index, (branch, observer) in enumerate(
                zip(candidates, self.observers, strict=True)
            ):
                far = branch is None or iou(branch.box, box) < 0.15
                self.divergence[index] = self.divergence[index] + 1 if far else 0
                if self.divergence[index] >= 4 and self.divergence[index] % 4 == 0:
                    confidence, position, measured, _peak, _contrast = observer._locate(
                        frame, mid, extent
                    )
                    if (
                        confidence > 0.60
                        and np.linalg.norm((position - mid) / extent) < 0.46
                    ):
                        observer.xy = 0.65 * mid + 0.35 * position
                        observer.size = np.sqrt(
                            extent * np.clip(measured, 0.58 * extent, 1.7 * extent)
                        )
                        observer.damp_velocity(1.0)
                        observer.misses = 0
                        observer.scene = scene
                        observer.previous_patch = view.copy()
                        observer.recent = (
                            0.5 * observer.first + 0.5 * observer._describe(frame)
                        )
                        observer.adaptive = 0.55 * observer.fixed + 0.45 * _fit_filter(
                            _crop(
                                frame, observer.xy, observer.size * (CONTEXT / 128), 128
                            )
                        )
                        observer._refresh_search()
                        self.divergence[index] = 0
        else:
            self.divergence = [0, 0, 0]
        return self._observation(frame, box, score, crop, view)


VERIFIED_MODEL_VERSION = "hex-region-12-e1ab8dcf-ae736e44"
_V2_TEMPLATE_SIZE = 128
_V2_SEARCH_SIZE = 256
_V2_GRID = _V2_SEARCH_SIZE // 16
_V2_DIM = 112
_V2_KEYS_SHAPE = (1, (_V2_TEMPLATE_SIZE // 16) ** 2, _V2_DIM)
_V2_NORM_LUT = (np.arange(256, dtype=np.float32) - np.float32(127.5)) * np.float32(1.0 / 127.5)
_V2_H1D = np.hanning(_V2_GRID).astype(np.float32)
_V2_HANNING = np.outer(_V2_H1D, _V2_H1D)
_V2_COORDS = (np.arange(_V2_GRID, dtype=np.float32) + np.float32(0.5)) / np.float32(_V2_GRID)
_V2_GY, _V2_GX = np.meshgrid(_V2_COORDS, _V2_COORDS, indexing="ij")
_V2_ORT_CACHE = {}
_V2_ORT_LOCK = None


def scene_features_fast(frame):
    """Downsample large frames once before computing the coarse shot-cut thumbnail."""
    import cv2

    h, w = frame.shape[:2]
    sy, sx = max(1, h // 160), max(1, w // 224)
    sub = frame[::sy, ::sx] if (sy > 1 or sx > 1) else frame
    small = cv2.resize(sub, (56, 40), interpolation=cv2.INTER_AREA)
    scene = _signature(small)
    background = cv2.cvtColor(
        cv2.resize(small, (32, 24), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    return scene, background


def _v2_ort_session(filename, threads=1):
    global _V2_ORT_LOCK
    import threading

    if _V2_ORT_LOCK is None:
        _V2_ORT_LOCK = threading.Lock()
    key = (filename, threads)
    with _V2_ORT_LOCK:
        sess = _V2_ORT_CACHE.get(key)
        if sess is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            sess = ort.InferenceSession(
                str(ASSETS / filename), opts, providers=["CPUExecutionProvider"]
            )
            _V2_ORT_CACHE[key] = sess
        return sess


def _v2_context_sz(w, h):
    import math

    pad = 0.5 * (w + h)
    return float(math.sqrt(max(1.0, (w + pad) * (h + pad))))


def _v2_iso_crop(frame, cx, cy, span, out_side):
    import cv2

    scale = span / out_side
    mid = (out_side - 1) / 2.0
    mat = np.float32(
        [[scale, 0.0, cx - 0.5 - scale * mid], [0.0, scale, cy - 0.5 - scale * mid]]
    )
    return cv2.warpAffine(
        frame,
        mat,
        (out_side, out_side),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _v2_blob(crop):
    import cv2

    return np.ascontiguousarray(cv2.LUT(crop, _V2_NORM_LUT).transpose(2, 0, 1))[None]


def _v2_sigmoid(x):
    return 1.0 / (1.0 + 1.0 / np.exp(np.clip(x, -40.0, 40.0)))


def _v2_blend_keys(previous, fresh):
    mixed = np.add(np.multiply(previous, np.float32(0.35)), np.multiply(fresh, np.float32(0.65)))
    norm = np.maximum(np.linalg.norm(mixed, axis=-1, keepdims=True), np.float32(1e-5))
    return (mixed / norm).astype(np.float32)


def _v2_valid_pair(value, *, positive=False):
    import math

    if not isinstance(value, list) or len(value) != 2:
        return False
    for item in value:
        if type(item) is bool or not isinstance(item, (int, float)):
            return False
        if not math.isfinite(item) or (positive and item <= 0.0):
            return False
    return True


class _HexTrackV2:
    """Single-backbone odd-r Hex-Lattice + Dual-Template Cross-Attention + SRA tracker (v12)."""

    def __init__(self, roi, state=None, *, threads=1):
        self.roi = list(roi)
        self.bb = _v2_ort_session("native-v2-backbone.onnx", threads=threads)
        self.hd = _v2_ort_session("native-v2-head.onnx", threads=threads)
        self.cx = self.cy = 0.0
        self.w = self.h = 0.0
        self.init_w = self.init_h = 0.0
        self.sb_w = self.sb_h = 1.0
        self.vx = self.vy = 0.0
        self.anchor_keys = None
        self.recent_keys = None
        self.background = None
        self.frames = 0
        self.misses = 0
        self.last_update = 0
        self.has_recent = False
        if state is not None:
            self._load_state(state)

    def _load_state(self, state):
        frames = state.get("frames")
        misses = state.get("misses")
        last_update = state.get("last_update")
        has_recent = state.get("has_recent")
        if type(frames) is not int or frames < 1:
            raise ValueError("原生跟踪检查点帧序号无效")
        if type(misses) is not int or misses < 0:
            raise ValueError("原生跟踪检查点状态无效")
        if type(last_update) is not int or not 1 <= last_update <= frames:
            raise ValueError("原生跟踪检查点模板更新帧号无效")
        if type(has_recent) is not bool:
            raise ValueError("原生跟踪检查点状态无效")
        xy = state.get("xy")
        size = state.get("size")
        init_size = state.get("init_size")
        size_bias = state.get("size_bias")
        velocity = state.get("velocity")
        if (
            not _v2_valid_pair(xy)
            or not _v2_valid_pair(velocity)
            or not _v2_valid_pair(size, positive=True)
            or not _v2_valid_pair(init_size, positive=True)
            or not _v2_valid_pair(size_bias, positive=True)
        ):
            raise ValueError("原生跟踪检查点几何状态无效")
        self.anchor_keys = _restore(state.get("anchor_keys"), "<f4", _V2_KEYS_SHAPE)
        self.recent_keys = _restore(state.get("recent_keys"), "<f4", _V2_KEYS_SHAPE)
        self.background = _restore(state.get("background"), "u1", (24, 32))
        self.frames = frames
        self.misses = misses
        self.last_update = last_update
        self.has_recent = has_recent
        self.cx, self.cy = float(xy[0]), float(xy[1])
        self.w, self.h = float(size[0]), float(size[1])
        self.init_w, self.init_h = float(init_size[0]), float(init_size[1])
        self.sb_w, self.sb_h = float(size_bias[0]), float(size_bias[1])
        self.vx, self.vy = float(velocity[0]), float(velocity[1])

    def state(self):
        if self.anchor_keys is None:
            return None
        return {
            "model": VERIFIED_MODEL_VERSION,
            "backend": "onnxruntime",
            "frames": self.frames,
            "misses": self.misses,
            "last_update": self.last_update,
            "has_recent": self.has_recent,
            "xy": [self.cx, self.cy],
            "size": [self.w, self.h],
            "init_size": [self.init_w, self.init_h],
            "size_bias": [self.sb_w, self.sb_h],
            "velocity": [self.vx, self.vy],
            "anchor_keys": _encode(self.anchor_keys, "<f4"),
            "recent_keys": _encode(self.recent_keys, "<f4"),
            "background": _encode(self.background, "u1"),
        }

    def _encode_template(self, frame, cx, cy, w, h):
        crop = _v2_iso_crop(frame, cx, cy, max(12.0, _v2_context_sz(w, h)), _V2_TEMPLATE_SIZE)
        feat, _ = self.bb.run(None, {"image": _v2_blob(crop)})
        keys = feat.reshape(1, _V2_DIM, -1).transpose(0, 2, 1)
        norm = np.maximum(np.linalg.norm(keys, axis=-1, keepdims=True), np.float32(1e-5))
        return (keys / norm).astype(np.float32)

    def _run_head(self, feat, mdet, *, use_recent=True):
        rk = self.recent_keys if use_recent else self.anchor_keys
        cl, lb, pl, _ = self.hd.run(
            None,
            {"feat": feat, "mask_detail": mdet, "anchor_keys": self.anchor_keys, "recent_keys": rk},
        )
        return _v2_sigmoid(cl[0, 0]), lb[0], float(_v2_sigmoid(pl[0, 0]))

    def _search(self, frame, cx, cy, span, *, use_recent=True):
        crop = _v2_iso_crop(frame, cx, cy, span, _V2_SEARCH_SIZE)
        feat, mdet = self.bb.run(None, {"image": _v2_blob(crop)})
        cp, lb, pp = self._run_head(feat, mdet, use_recent=use_recent)
        return cp, lb, pp, feat, mdet

    def _decode(self, cls_p, ltrb, cx, cy, span, ref_w, ref_h, *, win_w=0.35, pen_k=0.32, apply_sb=True):
        bw_map = np.maximum(4.0, (ltrb[0] + ltrb[2]) * span)
        bh_map = np.maximum(4.0, (ltrb[1] + ltrb[3]) * span)
        if apply_sb:
            bw_map = bw_map / self.sb_w
            bh_map = bh_map / self.sb_h
        if pen_k > 0.0 and ref_w > 0.0 and ref_h > 0.0:
            s_ref = _v2_context_sz(ref_w, ref_h)
            p_map = 0.5 * (bw_map + bh_map)
            s_map = np.sqrt(np.maximum(1.0, (bw_map + p_map) * (bh_map + p_map)))
            s_r = np.maximum(s_map / s_ref, s_ref / np.maximum(s_map, 1.0))
            r_ref = ref_w / max(1.0, ref_h)
            r_map = bw_map / np.maximum(1.0, bh_map)
            r_r = np.maximum(r_map / r_ref, r_ref / np.maximum(r_map, 1e-4))
            pen = 1.0 / np.exp(np.minimum(20.0, pen_k * (s_r * r_r - 1.0)))
        else:
            pen = 1.0
        ps = cls_p * pen
        if win_w > 0.0:
            base_w = 1.0 - win_w
            rank = ps * (base_w + win_w * _V2_HANNING)
        else:
            rank = ps
        idx = int(np.argmax(rank))
        r, c = divmod(idx, _V2_GRID)
        rc = float(cls_p[r, c])
        r0, r1 = max(0, r - 1), min(_V2_GRID, r + 2)
        c0, c1 = max(0, c - 1), min(_V2_GRID, c + 2)
        w_nb = np.maximum(ps[r0:r1, c0:c1], 0.0) ** 3
        ws = float(w_nb.sum())
        if ws > 1e-8:
            w_nb = w_nb / ws
            gx, gy = _V2_GX[r0:r1, c0:c1], _V2_GY[r0:r1, c0:c1]
            x0 = float(((gx - ltrb[0, r0:r1, c0:c1]) * w_nb).sum())
            y0 = float(((gy - ltrb[1, r0:r1, c0:c1]) * w_nb).sum())
            x1 = float(((gx + ltrb[2, r0:r1, c0:c1]) * w_nb).sum())
            y1 = float(((gy + ltrb[3, r0:r1, c0:c1]) * w_nb).sum())
        else:
            x0 = float(_V2_GX[r, c] - ltrb[0, r, c])
            y0 = float(_V2_GY[r, c] - ltrb[1, r, c])
            x1 = float(_V2_GX[r, c] + ltrb[2, r, c])
            y1 = float(_V2_GY[r, c] + ltrb[3, r, c])
        bx0, by0 = cx + (x0 - 0.5) * span, cy + (y0 - 0.5) * span
        bx1, by1 = cx + (x1 - 0.5) * span, cy + (y1 - 0.5) * span
        bw, bh = max(4.0, bx1 - bx0), max(4.0, by1 - by0)
        if apply_sb:
            bw, bh = max(4.0, bw / self.sb_w), max(4.0, bh / self.sb_h)
        return rc, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bw, bh

    @staticmethod
    def _clip_cand(bcx, bcy, bw, bh, fw, fh):
        x0, y0 = max(0.0, bcx - 0.5 * bw), max(0.0, bcy - 0.5 * bh)
        x1, y1 = min(float(fw), bcx + 0.5 * bw), min(float(fh), bcy + 0.5 * bh)
        return 0.5 * (x0 + x1), 0.5 * (y0 + y1), max(4.0, x1 - x0), max(4.0, y1 - y0)

    def _verify_anchor(self, frame, bcx, bcy, bw, bh, *, strict=True):
        import math

        fh, fw = frame.shape[:2]
        if not (0.0 <= bcx < fw and 0.0 <= bcy < fh):
            return None
        rw = math.sqrt(max(4.0, bw) * max(4.0, self.init_w))
        rh = math.sqrt(max(4.0, bh) * max(4.0, self.init_h))
        sp = 2.08 * max(12.0, _v2_context_sz(rw, rh))
        cp, lb, pp, _, _ = self._search(frame, bcx, bcy, sp, use_recent=False)
        rc, x2, y2, w2, h2 = self._decode(
            cp, lb, bcx, bcy, sp, rw, rh, win_w=0.10, pen_k=0.14, apply_sb=True
        )
        c2 = 0.55 * rc + 0.45 * pp
        mc, mrc, mpp = (0.52, 0.36, 0.50) if strict else (0.44, 0.30, 0.38)
        if c2 >= mc and rc >= mrc and pp >= mpp:
            x2, y2, w2, h2 = self._clip_cand(x2, y2, w2, h2, fw, fh)
            return c2, rc, pp, x2, y2, w2, h2
        return None

    def _global_research(self, frame):
        fh, fw = frame.shape[:2]
        full = float(max(fw, fh))
        isz = _v2_context_sz(self.init_w, self.init_h)
        wins = [(fw * 0.5, fh * 0.5, full)]
        if isz < 0.36 * full:
            ts = 0.56 * full
            for tx in (0.26 * fw, 0.74 * fw):
                for ty in (0.26 * fh, 0.74 * fh):
                    wins.append((tx, ty, ts))
        if isz < 0.16 * full and (self.misses <= 4 or self.misses % 15 == 0):
            fs = 0.36 * full
            for tx in (0.18 * fw, 0.50 * fw, 0.82 * fw):
                for ty in (0.28 * fh, 0.72 * fh):
                    wins.append((tx, ty, fs))
        props = []
        for wx, wy, ws in wins:
            cp, lb, pp, _, _ = self._search(frame, wx, wy, ws, use_recent=False)
            rc, x, y, w, h = self._decode(
                cp, lb, wx, wy, ws, self.init_w, self.init_h, win_w=0.0, pen_k=0.10, apply_sb=True
            )
            sc = 0.55 * rc + 0.45 * pp
            if sc >= 0.27 and rc >= 0.21:
                props.append((sc, x, y, w, h))
        if not props:
            return None
        props.sort(key=lambda item: item[0], reverse=True)
        tested = []
        best = None
        for _, x, y, w, h in props:
            if any(
                abs(x - tx) < 0.5 * max(w, tw) and abs(y - ty) < 0.5 * max(h, th)
                for tx, ty, tw, th in tested
            ):
                continue
            tested.append((x, y, w, h))
            ver = self._verify_anchor(frame, x, y, w, h, strict=True)
            if ver is not None and (best is None or ver[0] > best[0]):
                best = ver
            if len(tested) >= 2:
                break
        return best

    def _emit(self, fw, fh, score):
        box = clip_box([self.cx - 0.5 * self.w, self.cy - 0.5 * self.h, self.w, self.h], fw, fh)
        if min(box[2:]) < 1:
            return []
        clamped = float(min(1.0, max(0.0, score)))
        return [{"label": "target", "box": box, "score": clamped, "template_id": "T00001"}]

    def observe(self, frame, *, features=None):
        import math
        import cv2
        from .geometry import MIN_VERIFIED_TARGET_SIDE

        fh, fw = frame.shape[:2]
        _, bg = scene_features_fast(frame) if features is None else features
        if self.anchor_keys is None:
            box = clip_box(self.roi, fw, fh)
            if min(box[2:]) < MIN_VERIFIED_TARGET_SIDE:
                raise ValueError(
                    f"目标框需要位于画面内，宽高至少 {MIN_VERIFIED_TARGET_SIDE} 像素"
                )
            self.cx = box[0] + 0.5 * box[2]
            self.cy = box[1] + 0.5 * box[3]
            self.w = self.init_w = float(box[2])
            self.h = self.init_h = float(box[3])
            self.vx = self.vy = 0.0
            self.anchor_keys = self._encode_template(frame, self.cx, self.cy, self.w, self.h)
            self.recent_keys = self.anchor_keys.copy()
            self.has_recent = False
            self.sb_w = self.sb_h = 1.0
            span0 = 2.08 * max(12.0, _v2_context_sz(self.w, self.h))
            cp0, lb0, _, _, _ = self._search(frame, self.cx, self.cy, span0, use_recent=False)
            _, _, _, w0p, h0p = self._decode(
                cp0, lb0, self.cx, self.cy, span0, self.w, self.h,
                win_w=0.35, pen_k=0.25, apply_sb=False,
            )
            rw = float(np.clip(w0p / max(4.0, self.w), 0.78, 1.32))
            rh = float(np.clip(h0p / max(4.0, self.h), 0.78, 1.32))
            self.sb_w = float(math.exp(0.80 * math.log(rw)))
            self.sb_h = float(math.exp(0.80 * math.log(rh)))
            self.background = bg
            self.frames = 1
            self.misses = 0
            self.last_update = 1
            return [{"label": "target", "box": box, "score": 1.0, "template_id": "T00001"}]

        self.frames += 1
        diff = float(cv2.absdiff(bg, self.background).mean())
        struct = float(cv2.matchTemplate(bg, self.background, cv2.TM_CCOEFF_NORMED).item())
        self.background = bg

        if diff > 18.0 and struct < 0.55:
            self.misses = max(self.misses, 3)
            self.vx = self.vy = 0.0
            self.recent_keys = self.anchor_keys.copy()
            self.has_recent = False
            found = self._global_research(frame)
            if found is not None:
                c2, _, _, x2, y2, w2, h2 = found
                self.cx, self.cy, self.w, self.h = x2, y2, w2, h2
                self.misses = 0
                self.last_update = self.frames
                return self._emit(fw, fh, c2)
            self.misses += 1
            return []

        vel_w = 0.45 if self.misses == 0 else 0.20
        pcx = float(np.clip(self.cx + vel_w * self.vx, 0.0, fw - 1.0))
        pcy = float(np.clip(self.cy + vel_w * self.vy, 0.0, fh - 1.0))
        sz = max(12.0, _v2_context_sz(self.w, self.h))
        span = 2.08 * sz * min(1.55, 1.0 + 0.12 * self.misses)
        win_w = 0.35 if self.misses == 0 else max(0.08, 0.35 - 0.08 * self.misses)
        pen_k = 0.32 if self.misses == 0 else 0.16
        use_rec = (self.misses < 3) and self.has_recent

        cp, lb, pp, feat, mdet = self._search(frame, pcx, pcy, span, use_recent=use_rec)
        rc, bcx, bcy, bw, bh = self._decode(
            cp, lb, pcx, pcy, span, self.w, self.h, win_w=win_w, pen_k=pen_k, apply_sb=True
        )
        conf = 0.55 * rc + 0.45 * pp

        if self.misses <= 1:
            ok = conf >= 0.35 and rc >= 0.22 and pp >= 0.22
        else:
            ok = conf >= 0.48 and rc >= 0.34 and pp >= 0.46

        if ok and use_rec and (self.frames % 10 == 0 or pp < 0.65):
            acp, alb, app = self._run_head(feat, mdet, use_recent=False)
            arc, _, _, _, _ = self._decode(
                acp, alb, pcx, pcy, span, self.w, self.h, win_w=0.15, pen_k=0.16, apply_sb=True
            )
            if (0.55 * arc + 0.45 * app) < 0.28 or (app < 0.18 and arc < 0.32):
                ok = False
                self.recent_keys = self.anchor_keys.copy()
                self.has_recent = False

        if not ok and self.misses <= 1 and span < 0.78 * max(fw, fh):
            wsp = min(float(max(fw, fh)), 4.0 * sz)
            wcp, wlb, wpp, _, _ = self._search(frame, pcx, pcy, wsp, use_recent=False)
            wrc, wcx, wcy, wbw, wbh = self._decode(
                wcp, wlb, pcx, pcy, wsp, self.w, self.h, win_w=0.10, pen_k=0.12, apply_sb=True
            )
            if (0.55 * wrc + 0.45 * wpp) >= 0.30 and wrc >= 0.23:
                ver = self._verify_anchor(frame, wcx, wcy, wbw, wbh, strict=(self.misses > 0))
                if ver is not None:
                    conf, rc, pp, bcx, bcy, bw, bh = ver
                    ok = True

        if ok:
            bcx, bcy, bw, bh = self._clip_cand(bcx, bcy, bw, bh, fw, fh)
            step_sz = 0.28 * min(1.0, rc / 0.55)
            if self.misses > 0:
                step_sz = max(step_sz, 0.35)
            dw = float(np.clip(math.log(bw / max(4.0, self.w)), -0.36, 0.16))
            dh = float(np.clip(math.log(bh / max(4.0, self.h)), -0.36, 0.16))
            nw = float(
                np.clip(
                    self.w * math.exp(step_sz * dw),
                    max(4.0, self.init_w * 0.20),
                    min(float(fw), self.init_w * 4.5),
                )
            )
            nh = float(
                np.clip(
                    self.h * math.exp(step_sz * dh),
                    max(4.0, self.init_h * 0.20),
                    min(float(fh), self.init_h * 4.5),
                )
            )
            if self.misses == 0:
                self.vx = cred_blend(self.vx, 0.5 * (bcx - self.cx), retain=0.5)
                self.vy = cred_blend(self.vy, 0.5 * (bcy - self.cy), retain=0.5)
            else:
                self.vx = self.vy = 0.0
            self.cx, self.cy, self.w, self.h = bcx, bcy, nw, nh
            self.misses = 0

            area_r = (self.w * self.h) / max(16.0, self.init_w * self.init_h)
            if (
                rc >= 0.56
                and pp >= 0.84
                and (self.frames - self.last_update) >= 10
                and 0.25 <= area_r <= 3.5
            ):
                acp, _, app = self._run_head(feat, mdet, use_recent=False)
                if float(acp.max()) >= 0.40 and app >= 0.52:
                    fresh = self._encode_template(frame, self.cx, self.cy, self.w, self.h)
                    self.recent_keys = _v2_blend_keys(self.recent_keys, fresh)
                    self.has_recent = True
                    self.last_update = self.frames
            return self._emit(fw, fh, conf)

        self.misses += 1
        self.vx = cred_step(self.vx, 0.5)
        self.vy = cred_step(self.vy, 0.5)
        should_global = (
            self.misses == 3
            or (3 < self.misses < 25 and (self.misses - 3) % 6 == 0)
            or (self.misses >= 25 and self.misses % 10 == 0)
        )
        if should_global:
            found = self._global_research(frame)
            if found is not None:
                c2, _, _, x2, y2, w2, h2 = found
                self.cx, self.cy, self.w, self.h = x2, y2, w2, h2
                self.vx = self.vy = 0.0
                self.misses = 0
                self.recent_keys = self.anchor_keys.copy()
                self.has_recent = False
                self.last_update = self.frames
                return self._emit(fw, fh, c2)
        return []
