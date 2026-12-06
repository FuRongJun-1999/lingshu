"""First-frame region tracking with three locally trained hex-lattice observers."""

import base64
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
import threading
from typing import NamedTuple

import numpy as np

from lingshu.nn.hex_cnn import kernel_center_surround
from lingshu.world.time_core import cred_blend, cred_step

from .geometry import (
    MIN_TARGET_SIDE,
    MIN_VERIFIED_TARGET_SIDE,
    center,
    clip_box,
    iou,
)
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
V12_MODEL_VERSION = "hex-region-12-c17d0d94-e4d15ad1-0ce9486e"
V13_MODEL_VERSION = "hex-region-13-c17d0d94-e4d15ad1-0ce9486e"
V14_MODEL_VERSION = "hex-region-14-c17d0d94-e4d15ad1-0ce9486e"
VERIFIED_MODEL_VERSION = "hex-region-15-c17d0d94-e4d15ad1-0ce9486e"
SECONDARY_MODELS = (V14_MODEL_VERSION, VERIFIED_MODEL_VERSION)
FUSED_MODELS = (V13_MODEL_VERSION, *SECONDARY_MODELS)
SMALL_TARGET_MODELS = (V12_MODEL_VERSION, *FUSED_MODELS)
TEXTURE_MODELS = (V11_MODEL_VERSION, *SMALL_TARGET_MODELS)
CONTRAST_MODELS = (V10_MODEL_VERSION, *TEXTURE_MODELS)
FOREGROUND_MODELS = (V9_MODEL_VERSION, *CONTRAST_MODELS)
EDGE_MODELS = (V8_MODEL_VERSION, *FOREGROUND_MODELS)
MEMORY_MODELS = (V6_MODEL_VERSION, V7_MODEL_VERSION, *EDGE_MODELS)
VERIFIED_MODELS = (V5_MODEL_VERSION, *MEMORY_MODELS)
LONGTERM_MODELS = (LONGTERM_MODEL_VERSION, *VERIFIED_MODELS)
APPEARANCE_PERIOD = 4
# These pools start threads on demand and share a bounded budget across sessions.
_WORKERS = ThreadPoolExecutor(max_workers=3, thread_name_prefix="native-observer")
_INFERENCE = ThreadPoolExecutor(max_workers=3, thread_name_prefix="native-inference")
TARGET_PIXELS = 30.24  # Apparent width and height of the nominal training box.
GRID = 32
CONTEXT = 2.8
AXIS = (np.arange(GRID, dtype=np.float32) - 15.5) * 4
POSITION = np.exp(-(AXIS[:, None] ** 2 + AXIS**2) / (2 * 23**2))
WINDOW = np.outer(np.hanning(GRID), np.hanning(GRID)).astype(np.float32)
UNIT_COLOR = np.arange(256, dtype=np.float32) / 255
NORM_COLOR = (np.arange(256, dtype=np.float32) - np.float32(127.5)) * np.float32(1.0 / 127.5)
DIRECTION_BIN = np.arange(256, dtype=np.uint8) % 6
SURROUND_WEIGHT = kernel_center_surround()[1]
FREQUENCY = np.fft.fftfreq(GRID) * GRID
LABEL = np.fft.rfft2(
    np.exp(-(FREQUENCY[:, None] ** 2 + FREQUENCY**2) / (2 * 1.45**2)).astype(np.float32)
)
_ORT_CACHE = {}
_ORT_LOCK = threading.Lock()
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
    weighted = SURROUND_WEIGHT * padded
    result = lattice.copy()
    # Preserve hex_conv's float32 accumulation order, including its odd-row correction.
    for y, x, odd_x in ((1, 0, 0), (1, 2, 2), (0, 0, 1), (0, 1, 2), (2, 0, 1), (2, 1, 2)):
        result += weighted[y : y + h, x : x + w]
        if odd_x != x:
            even = padded[y + 1 : y + h : 2, x : x + w]
            odd = padded[y + 1 : y + h : 2, odd_x : odd_x + w]
            result[1::2] += SURROUND_WEIGHT * (odd - even)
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
    import cv2

    # BGR bins have the same order as (blue * 64 + green * 8 + red).
    hist = cv2.calcHist([pixels], [0, 1, 2], None, [8] * 3, [0, 256] * 3)
    return np.sqrt(hist.ravel() / hist.sum())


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


def scene_features_fast(frame):
    """Downsample large frames once before computing the coarse shot-cut signature."""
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


def _valid_int_box(box):
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(type(v) is int and v >= 0 for v in box)
        and min(box[2:]) >= 1
    )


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


def _minimum_extent(initial_size):
    # The six-pixel floor must not enlarge a smaller first-frame target.
    return np.maximum(np.minimum(6, initial_size), initial_size * 0.25)


def _secondary_peaks(similarity, pixels):
    """Yield at most two spatially distinct alternatives without altering the map."""
    import cv2

    response = similarity.copy()
    dx, dy = np.maximum(1, pixels // 2)
    for index in range(3):
        _, correlation, _, point = cv2.minMaxLoc(response)
        if correlation < 0.45:
            return
        if index:
            yield point, correlation
        x, y = point
        response[max(0, y - dy):y + dy + 1, max(0, x - dx):x + dx + 1] = -1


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


def _load_network(path, backend, *, threads=1):
    if backend == "onnxruntime":
        resolved = Path(path).resolve()
        stat = resolved.stat()
        key = (str(resolved), stat.st_size, stat.st_mtime_ns, threads)
        with _ORT_LOCK:
            cached = _ORT_CACHE.get(key)
        if cached is not None:
            return cached
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = ort.InferenceSession(
            str(resolved), options, providers=["CPUExecutionProvider"]
        )

        def forward(inputs):
            return session.run(None, inputs)[0]

        with _ORT_LOCK:
            _ORT_CACHE[key] = forward
        return forward

    import cv2

    network = cv2.dnn.readNetFromONNX(np.fromfile(path, np.uint8))

    def forward(inputs):
        for name, tensor in inputs.items():
            network.setInput(tensor, name)
        return network.forward()

    return forward


class _Observer:
    def __init__(self, roi, name, state=None, *, pool_votes, backend, search_threads=1):
        self.roi = roi
        self.name = name
        self.pool_votes = pool_votes
        self.xy = None
        self.misses = 0
        self.velocity = np.zeros(2)
        self.previous_signature = None
        self.previous_detail = 0.0
        self.template_net = _load_network(ASSETS / f"{name}-template.onnx", backend, threads=1)
        self.search_net = _load_network(ASSETS / f"{name}-search.onnx", backend, threads=search_threads)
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
        self._set_previous(self.previous_patch)
        self.scene = _restore(state["scene"], "<f4", (512,))
        self._prepare_anchor()
        self._refresh_search()

    def _set_previous(self, patch):
        self.previous_patch = patch
        self.previous_signature = _signature(patch)
        self.previous_detail = _detail(patch)

    def _reanchor(self, frame, xy, size, view, scene, fitted_filter):
        self.xy, self.size = xy.copy(), size.copy()
        self.damp_velocity(1.0)
        self.misses = 0
        self._set_previous(view)
        self.scene = scene
        self.recent = 0.5 * self.first + 0.5 * self._describe(frame)
        self.adaptive = 0.55 * self.fixed + 0.45 * fitted_filter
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
        blob = np.ascontiguousarray(cv2.LUT(pixels, NORM_COLOR).transpose(2, 0, 1))[None]
        return self.template_net({"template": blob}).reshape(1, 16, 32).copy()

    def _response(self, frame, origin, extent, *, anchor=False):
        import cv2

        pixels = _crop(frame, origin, self._units(extent) / TARGET_PIXELS, 128)
        keys = self.anchor_keys if anchor else self.search_keys
        blob = np.ascontiguousarray(cv2.LUT(pixels, NORM_COLOR).transpose(2, 0, 1))[None]
        return self.search_net({"search": blob, "keys": keys})[0]

    def _decode_anchor_scale(self, raw, origin, extent):
        """Decode immutable-anchor scale estimate from raw search output without correlation FFT."""
        units = self._units(extent)
        confidence = 1 / (1 + np.exp(-np.clip(raw[0], -60, 60)))
        gx, gy = AXIS[None, :] + 8 * raw[1], AXIS[:, None] + 8 * raw[2]
        log_size = raw[3:5] - np.log(self.size_bias)[:, None, None]
        log_delta = log_size + np.log(units / extent)[:, None, None]
        penalty = 1.0 / np.exp(0.26 * np.abs(log_delta).sum(0))
        rank = confidence * penalty * (0.72 + 0.28 * POSITION)
        r, c, point, measure = _region_vote(rank, gx, gy, log_size, self.pool_votes)
        offset = (point / TARGET_PIXELS - 0.7 * self.center_bias) * (units / extent)
        return float(confidence[r, c]), origin + offset * extent, units * np.exp(np.clip(measure, -1.8, 1.8))

    def _initialize(self, frame, scene, minimum_side):
        h, w = frame.shape[:2]
        box = clip_box(self.roi, w, h)
        if min(box[2:]) < minimum_side:
            raise ValueError(f"目标框需要位于画面内，宽高至少 {minimum_side} 像素")
        self.xy, self.size = np.array(center(box)), np.array(box[2:], dtype=float)
        self.anchor_crop = _crop(frame, self.xy, self.size * (CONTEXT / 128), 128)
        if self.anchor_crop.std(axis=(0, 1)).max() < 2:
            raise ValueError("请选中有可见纹理或边缘的物体")
        self.first = self._describe(frame)
        self.recent = self.first.copy()
        self._prepare_anchor()
        self.adaptive = self.fixed.copy()
        self._refresh_search()
        self._set_previous(_appearance(self.anchor_crop))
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

        inferred = _INFERENCE.submit(self._response, frame, origin, extent, anchor=anchor)
        try:
            units = self._units(extent)
            patch = _crop(frame, origin, extent * (CONTEXT / 128), 128)
            weights = self.fixed if anchor else self.search_filter
            spectrum = (weights * np.fft.rfft2(_cells(patch))).sum(axis=0)
            response = np.fft.fftshift(
                np.fft.irfft2(spectrum, s=(GRID, GRID), axes=(-2, -1))
            ).astype(np.float32)
        finally:
            # Drain inference even if feature extraction fails before updating state.
            raw = inferred.result()
        confidence = 1 / (1 + np.exp(-np.clip(raw[0], -60, 60)))
        gx, gy = AXIS[None, :] + 8 * raw[1], AXIS[:, None] + 8 * raw[2]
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
            _minimum_extent(original),
            np.minimum((w, h), original * 4),
        )
        crop = _crop(frame, xy, size * (CONTEXT / 128), 128)
        patch = _appearance(crop)
        if score < max(0.31, 0.43 * self.ref_score) and (peak < 0.12 or contrast < 5.5):
            return None
        if self.name == "native-shape":
            color = _signature(patch)
            identity = max(
                color @ self.anchor_signature, color @ self.previous_signature
            )
            texture_floor = min(self.anchor_detail, self.previous_detail)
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
        self._set_previous(candidate.patch)
        self.scene = scene
        self.misses = 0

    def learn(self, frame, crop, legacy):
        self.recent += (0.10 if legacy else 0.22) * (
            self._describe(frame) - self.recent
        )
        self.adaptive += (0.075 if legacy else 0.17) * (
            _fit_filter(crop) - self.adaptive
        )
        self._refresh_search()


class NativeTracker:
    """Follow a single ROI using appearance, video-pair and aspect-preserving observers."""

    def __init__(self, roi, state=None, *, longterm=False, verify_identity=False):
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
        initial_model = LONGTERM_MODEL_VERSION if longterm else MODEL_VERSION
        if verify_identity:
            initial_model = VERIFIED_MODEL_VERSION
        self.model = state["model"] if state is not None else initial_model
        self.legacy = self.model == LEGACY_MODEL_VERSION
        self._v15 = self.model == VERIFIED_MODEL_VERSION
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
        search_threads = 2 if (self._v15 and self.backend == "onnxruntime") else 1
        self.observers = [
            _Observer(
                roi,
                name,
                state["observers"][name] if state else None,
                pool_votes=pool_votes,
                backend=self.backend,
                search_threads=search_threads,
            )
            for name in names
        ]
        self.misses = state["misses"] if state else 0
        self.view = None
        self.view_signature = None
        self.view_detail = 0.0
        if state:
            self._set_view(_restore(state["view"], "u1", (32, 32, 3)))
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
                self.unobserved <= 6 or not _valid_int_box(self.contrast_box)
            ):
                raise ValueError("小目标重搜的候选框无效")
        if self.reentry_box is not None and not _valid_int_box(self.reentry_box):
            raise ValueError("原生跟踪检查点中的出画重搜状态无效")
        self.output_size = None
        self.output_trust = 0.0
        if state is not None and self._v15 and ("output_size" in state or "output_trust" in state):
            out_size = state.get("output_size")
            out_trust = state.get("output_trust")
            if (
                not isinstance(out_size, list)
                or len(out_size) != 2
                or any(type(v) is bool or not isinstance(v, (int, float)) for v in out_size)
            ):
                raise ValueError("原生跟踪检查点中的输出尺度无效")
            self.output_size = np.asarray(out_size, dtype=np.float64)
            if not np.isfinite(self.output_size).all() or np.min(self.output_size) <= 0:
                raise ValueError("原生跟踪检查点中的输出尺度无效")
            if (
                type(out_trust) is bool
                or not isinstance(out_trust, (int, float))
                or not np.isfinite(out_trust)
                or not 0.0 <= out_trust <= 1.0
            ):
                raise ValueError("原生跟踪检查点中的输出尺度置信度无效")
            self.output_trust = float(out_trust)
        if state and self.model in VERIFIED_MODELS:
            self._prepare_identity(state)

    def _set_view(self, view):
        self.view = view
        self.view_signature = _signature(view)
        self.view_detail = _detail(view)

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
        if self.model in FUSED_MODELS:
            box = clip_box(box, *frame.shape[1::-1])
        return [{"label": "target", "box": box, "score": score, "template_id": "T00001"}]

    def state(self):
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
            **({"output_size": self.output_size.tolist(), "output_trust": self.output_trust}
               if self._v15 and self.output_size is not None else {}),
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
        secondary_searches = []
        minimum = _minimum_extent(first_size)
        for view, extent in references:
            if _detail(view) < 1.0:
                continue
            reference_color = _signature(view)
            for zoom in (0.72, 1.0, 1.42, 2.0):
                size = extent * zoom
                if (size < minimum).any() or (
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
                if self.model in SECONDARY_MODELS:
                    secondary_searches.append((similarity, pixels, size, view, reference_color))
                _, correlation, _, point = cv2.minMaxLoc(similarity)
                found = self._template_match(
                    frame, point, correlation, pixels, ratio, size, view, reference_color
                )
                if found is not None and found[-1] > best_score:
                    best_score, best = found[-1], found
        if best is not None or not secondary_searches:
            return best
        # Preserve every successful primary search. Only search distinct lower
        # peaks when all primary matches fail, and corroborate with the fixed anchor.
        for similarity, pixels, size, view, reference_color in secondary_searches:
            for point, correlation in _secondary_peaks(similarity, pixels):
                found = self._template_match(
                    frame, point, correlation, pixels, ratio, size, view, reference_color
                )
                if found is not None and found[-1] > best_score:
                    best_score, best = found[-1], found
        if best is None:
            return None
        xy, size = best[:2]
        conf, pos, _measured, peak, contrast = key._locate(frame, xy, size, anchor=True)
        if (conf < 0.65 or peak <= 0.12 or contrast < 5 or
                np.linalg.norm((pos - xy) / size) > 0.50 or (pos < 0).any() or (pos >= dims).any()):
            return None
        crop = _crop(frame, pos, size * (CONTEXT / 128), 128)
        pattern = cv2.matchTemplate(_appearance(crop), key.anchor_view, cv2.TM_CCOEFF_NORMED).item()
        return best if pattern >= 0.22 else None

    @staticmethod
    def _template_match(frame, point, correlation, pixels, ratio, size, view, reference_color):
        import cv2

        if correlation < 0.45:
            return None
        xy = (np.asarray(point) + pixels / 2) / ratio
        crop = _crop(frame, xy, size * (CONTEXT / 128), 128)
        appearance = _appearance(crop)
        color = float(_signature(appearance) @ reference_color)
        if correlation < 0.60:
            # The outer samples include a sliver of the old background.
            interior = cv2.matchTemplate(
                appearance[2:-2, 2:-2], view[2:-2, 2:-2], cv2.TM_CCOEFF_NORMED
            ).item()
            if interior < 0.80 or color < 0.68 or _detail(view[2:-2, 2:-2]) < 1.0:
                return None
            correlation = interior
        score = 0.65 * correlation + 0.35 * color
        return (xy, size, crop, appearance, score) if color >= 0.59 else None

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
            if self.model in FOREGROUND_MODELS and (
                self.misses >= 2
                or (self._v15 and self.unobserved >= 6)
                or self.reentry_box is not None
            ):
                found = self._foreground_recovery(frame)
        if found is None:
            self.reentry_box = None
            return None
        xy, size = found[:2]
        box = clip_box((*(xy - size / 2), *size), frame.shape[1], frame.shape[0])
        if self._v15 and min(box[2:]) < 1:
            self.reentry_box = None
            return None
        if self.reentry_box is None or iou(self.reentry_box, box) < 0.5:
            self.reentry_box = box
            return None
        self.search_after_exit = False
        self.reentry_box = None
        if not self.misses and (not self._v15 or not self.unobserved):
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
            observer._reanchor(frame, xy, size, view, scene, adaptive)
            observer.velocity.fill(0)
        self.misses = 0
        self.divergence = [0, 0, 0]
        self._set_view(view)
        self.background, self.full_color = background, scene
        if self._v15:
            self.output_size = None
            self.output_trust = 0.0
        if self.model in VERIFIED_MODELS:
            crop = _crop(frame, center(box), np.asarray(box[2:]) * (CONTEXT / 128), 128)
            view = _appearance(crop)
        return self._observation(frame, box, score, crop, view)

    def _commit(self, frame, scene, candidates, box):
        if (
            self._v15
            and all("learn" not in obs.__dict__ and "_describe" not in obs.__dict__ for obs in self.observers)
            and _Observer.learn is _ORIG_LEARN
            and _Observer._describe is _ORIG_DESCRIBE
        ):
            to_learn = []
            for obs, item in zip(self.observers, candidates, strict=True):
                if item is None:
                    obs.miss()
                    continue
                obs.accept(item, scene)
                if item.training_crop is not None and (
                    self.frames % APPEARANCE_PERIOD == 0 and iou(item.box, box) >= 0.35
                ):
                    to_learn.append((obs, item.training_crop))
            if not to_learn:
                return
            described = [_INFERENCE.submit(obs._describe, frame) for obs, _ in to_learn]
            try:
                filters = [_fit_filter(crop) for _, crop in to_learn]
            finally:
                keys = [future.result() for future in described]
            for (obs, _), recent, adaptive in zip(to_learn, keys, filters, strict=True):
                obs.recent += 0.22 * (recent - obs.recent)
                obs.adaptive += 0.17 * (adaptive - obs.adaptive)
                obs._refresh_search()
            return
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

    def _propose_all_v15(self, frame, scene):
        """Overlap GIL-free ONNX searches with sequential correlation features."""
        import cv2

        h, w = frame.shape[:2]
        origins = [np.clip(obs.xy + 0.64 * obs.velocity, (0, 0), (w - 1, h - 1)) for obs in self.observers]
        extents = [obs.size * min(1.55, 1 + 0.06 * obs.misses) for obs in self.observers]
        inferred = [
            _INFERENCE.submit(obs._response, frame, orig, ext, anchor=False)
            for obs, orig, ext in zip(self.observers, origins, extents, strict=True)
        ]
        responses = []
        try:
            for obs, orig, ext in zip(self.observers, origins, extents, strict=True):
                patch = _crop(frame, orig, ext * (CONTEXT / 128), 128)
                spectrum = (obs.search_filter * np.fft.rfft2(_cells(patch))).sum(axis=0)
                resp = np.fft.fftshift(np.fft.irfft2(spectrum, s=(GRID, GRID), axes=(-2, -1))).astype(np.float32)
                responses.append(resp)
        finally:
            raws = [future.result() for future in inferred]

        learn_frame = self.frames % APPEARANCE_PERIOD == 0
        to_grid = GRID / (TARGET_PIXELS * CONTEXT)
        candidates = []
        for obs, orig, ext, response, raw in zip(self.observers, origins, extents, responses, raws, strict=True):
            units = obs._units(ext)
            confidence = 1 / (1 + np.exp(-np.clip(raw[0], -60, 60)))
            gx, gy = AXIS[None, :] + 8 * raw[1], AXIS[:, None] + 8 * raw[2]
            support = cv2.remap(
                response,
                GRID / 2 + gx * np.float32(to_grid * units[0] / ext[0]),
                GRID / 2 + gy * np.float32(to_grid * units[1] / ext[1]),
                cv2.INTER_LINEAR,
            )
            log_size = raw[3:5] - np.log(obs.size_bias)[:, None, None]
            log_size_delta = log_size + np.log(units / obs.size)[:, None, None]
            penalty = 1.0 / np.exp(0.26 * np.abs(log_size_delta).sum(0))
            rank = (confidence + 0.65 * np.clip(support, 0, 0.7)) * penalty * (0.72 + 0.28 * POSITION)
            r, c, point, measure = _region_vote(rank, gx, gy, log_size, obs.pool_votes)
            score = float(confidence[r, c])
            offset = (point / TARGET_PIXELS - 0.7 * obs.center_bias) * (units / ext)
            ir, ic = np.unravel_index(response.argmax(), response.shape)
            peak = float(response[ir, ic])
            contrast = (peak - float(response.mean())) / max(float(response.std()), 1e-6)
            local = (np.array([ic, ir]) - GRID / 2) * (CONTEXT / GRID)
            if np.linalg.norm(local - offset) < 0.44 and contrast > 5:
                amount = min(0.68, 0.15 + 1.7 * peak)
                offset += amount * (local - offset)
            elif score < 0.45 and contrast > 7 and peak > 0.12:
                offset = local
            xy = orig + offset * ext
            size = units * np.exp(np.clip(measure, -1.8, 1.8))
            if obs.name == "native-shape" and obs.misses >= 2 and (obs.misses <= 4 or obs.misses % 6 == 0):
                recovered = obs._recover(frame)
                if recovered is not None:
                    score, xy, size, peak, contrast = recovered
            xy = np.clip(xy, (0, 0), (w - 1, h - 1))
            change = np.log(np.clip(size / obs.size, 0.62, 1.58))
            change = np.sign(change) * np.maximum(0, abs(change) - 0.025)
            original = np.array(clip_box(obs.roi, w, h)[2:])
            adjustment = 0.21 * change + 0.035 * np.log(original / obs.size)
            size = np.clip(
                obs.size * np.exp(adjustment),
                _minimum_extent(original),
                np.minimum((w, h), original * 4),
            )
            if score < max(0.31, 0.43 * obs.ref_score) and (peak < 0.12 or contrast < 5.5):
                candidates.append(None)
                continue
            crop = _crop(frame, xy, size * (CONTEXT / 128), 128)
            patch = _appearance(crop)
            if obs.name == "native-shape":
                color = _signature(patch)
                identity = max(color @ obs.anchor_signature, color @ obs.previous_signature)
                texture_floor = min(obs.anchor_detail, obs.previous_detail)
                changed_scene = scene @ obs.scene < 0.63 and (identity < 0.68 or peak < 0.085)
                if (
                    changed_scene
                    or _detail(patch) < max(0.8, 0.17 * texture_floor)
                    or (identity < 0.34 and peak < 0.14 and score < 0.83)
                ):
                    candidates.append(None)
                    continue
            box = clip_box((*(xy - size / 2), *size), w, h)
            can_learn = learn_frame and score > 0.50 and (peak > 0.07 or score > 0.76)
            candidates.append(_Candidate(box, score, xy, size, patch, crop if can_learn else None))
        return candidates

    def observe(self, frame, *, features=None):
        if features is None:
            scene, background = scene_features_fast(frame) if self._v15 else scene_features(frame)
        else:
            scene, background = features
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
        if measured is None or (self._v15 and min(measured[2:]) < 1):
            return []
        self.contrast_box = measured
        if previous is None or iou(previous, measured) < 0.5:
            return []
        # Retain the next-frame search for weak proposals, and require visible
        # texture before reporting a match based on coarse luminance and color.
        if self.model in TEXTURE_MODELS and _detail(view) < 0.5 * self.observers[0].anchor_detail:
            return []
        return [{"label": "target", "box": measured, "score": score, "template_id": "T00001"}]

    def _observe_local(self, frame, scene, background):
        import cv2

        if self.view is None:
            minimum_side = (
                MIN_VERIFIED_TARGET_SIDE
                if self.model in SMALL_TARGET_MODELS else MIN_TARGET_SIDE
            )
            futures = [
                _WORKERS.submit(obs._initialize, frame, scene, minimum_side) for obs in self.observers
            ]
            initial_boxes = [future.result() for future in futures]
            box = initial_boxes[0]
            if self.model in VERIFIED_MODELS:
                self._prepare_identity()
            self._set_view(_appearance(self.observers[0].anchor_crop))
            self.background, self.full_color = background, scene
            self.frames = 1
            if self._v15:
                self.output_size = None
                self.output_trust = 0.0
            return [
                {"label": "target", "box": box, "score": 1.0, "template_id": "T00001"}
            ]

        self.frames += 1
        if self.model in EDGE_MODELS and not self.search_after_exit:
            if self.misses == 2:
                dims = np.asarray([frame.shape[1], frame.shape[0]])
                # A clipped target can leave a confident local match on nearby scenery.
                edges = [np.r_[o.xy / o.size, (dims - o.xy) / o.size] < 0.25 for o in self.observers]
                self.search_after_exit = bool(np.any(np.sum(edges, axis=0) >= 2))
            if self._v15 and not self.search_after_exit and (
                (self.misses == 0 and self.unobserved >= 6) or self.unobserved >= 12
            ):
                self.search_after_exit = True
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
        if (
            self._v15
            and all(
                "propose" not in obs.__dict__
                and "_locate" not in obs.__dict__
                and "_response" not in obs.__dict__
                for obs in self.observers
            )
            and _Observer.propose is _ORIG_PROPOSE
            and _Observer._locate is _ORIG_LOCATE
            and _Observer._response is _ORIG_RESPONSE
        ):
            candidates = self._propose_all_v15(frame, scene)
        else:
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
            signature @ key.anchor_signature, signature @ self.view_signature
        )
        changed = scene @ self.full_color < 0.66 or (
            brightness_change > 31 and structure < 0.33
        )
        same_view = max(
            cv2.matchTemplate(view, prior, cv2.TM_CCOEFF_NORMED).item()
            for prior in (self.view, key.anchor_view)
        )
        if (
            _detail(view) < max(0.75, 0.18 * min(key.anchor_detail, self.view_detail))
            or (changed and (identity < 0.56 or same_view < 0.30))
            or identity < 0.30
            and same_view < 0.18
        ):
            return self._miss()
        reported_box = box
        if self.model in FUSED_MODELS:
            # Quantize the reported geometry after fusion and foreground refinement.
            # Training, identity crops and search retain the historical integer box.
            continuous = np.asarray([
                [*np.maximum(0, item.xy - item.size / 2),
                 *np.maximum(0, np.minimum(frame.shape[1::-1], item.xy + item.size / 2)
                             - np.maximum(0, item.xy - item.size / 2))]
                for item in results
            ])
            reported_box = np.average(continuous, weights=weights, axis=0)
        anchor_future = None
        probe_xy = probe_size = None
        fused_sz = None
        if self._v15:
            fused_sz = np.maximum(1.0, np.asarray(reported_box[2:], dtype=np.float64))
            if self.frames % APPEARANCE_PERIOD == 0:
                probe_xy = np.asarray(center(reported_box), dtype=np.float64)
                probe_size = (
                    fused_sz.copy()
                    if self.output_size is None or self.unobserved >= 6
                    else self.output_size.copy()
                )
                anchor_future = _INFERENCE.submit(
                    self.observers[2]._response, frame, probe_xy, probe_size, anchor=True
                )
        try:
            if not self.legacy:
                self._commit(frame, scene, candidates, box)
            self.misses = 0
            self.background = background
            self._set_view(view)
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
                            new_xy = 0.65 * mid + 0.35 * position
                            new_size = np.sqrt(
                                extent * np.clip(measured, 0.58 * extent, 1.7 * extent)
                            )
                            observer._reanchor(
                                frame, new_xy, new_size, view.copy(), scene,
                                _fit_filter(_crop(frame, new_xy, new_size * (CONTEXT / 128), 128)),
                            )
                            self.divergence[index] = 0
            else:
                self.divergence = [0, 0, 0]
            observation = self._observation(frame, reported_box, score, crop, view)
        finally:
            anchor_raw = anchor_future.result() if anchor_future is not None else None
        if not observation or not self._v15:
            return observation
        # Update decoupled output-only scale using immutable first-frame keys.
        # Search, learning and identity state remain completely unaffected.
        h, w = frame.shape[:2]
        if self.unobserved >= 6:
            self.output_size = None
            self.output_trust = 0.0
        if anchor_raw is not None:
            orig_sz = np.asarray(clip_box(key.roi, w, h)[2:], dtype=np.float64)
            lo = np.maximum(5.0, orig_sz * 0.18)
            hi = np.minimum(np.array([w, h], dtype=np.float64), orig_sz * 8.0)
            sc2, pos2, measured2 = self.observers[2]._decode_anchor_scale(anchor_raw, probe_xy, probe_size)
            if (
                sc2 >= max(0.58, 0.78 * score)
                and np.linalg.norm((pos2 - probe_xy) / np.maximum(probe_size, 1.0)) < 0.40
            ):
                step = np.clip(np.log(measured2 / probe_size), -0.35, 0.35)
                self.output_size = np.clip(probe_size * np.exp(0.42 * step), lo, hi)
                self.output_trust = min(1.0, max(0.0, (sc2 - 0.54) / 0.16))
            else:
                self.output_size = probe_size * np.exp(0.25 * np.log(fused_sz / probe_size))
                self.output_trust = cred_step(self.output_trust, 0.35)
        if self.output_size is not None and self.output_trust > 0.0:
            d = np.log(self.output_size / fused_sz)
            mag = float(np.max(np.abs(d)))
            gate = min(1.0, max(0.0, (mag - 0.14) / 0.18))
            if gate > 0.0:
                v_box = observation[0]["box"]
                v_sz = np.maximum(1.0, np.asarray(v_box[2:], dtype=np.float64))
                eff = v_sz * np.exp((self.output_trust * gate) * d)
                v_xy = np.asarray(center(v_box), dtype=np.float64)
                final = clip_box((*(v_xy - eff / 2), *eff), w, h)
                if min(final[2:]) >= 1:
                    observation[0]["box"] = final
        return observation


_ORIG_PROPOSE = _Observer.propose
_ORIG_LOCATE = _Observer._locate
_ORIG_RESPONSE = _Observer._response
_ORIG_LEARN = _Observer.learn
_ORIG_DESCRIBE = _Observer._describe
