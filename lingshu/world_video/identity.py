"""First-frame foreground evidence and bounded recent appearances for ROI tracking."""

from typing import NamedTuple

import numpy as np


COLOR_RING = np.ones((40, 40), dtype=bool)
COLOR_RING[11:-11, 11:-11] = False


def color_bins(grid):
    quantized = (grid >> 5).astype(np.int32)
    return quantized[..., 0] * 64 + quantized[..., 1] * 8 + quantized[..., 2]


def _histogram(bins):
    counts = np.bincount(bins.ravel(), minlength=512).astype(np.float32)
    return np.sqrt(counts / bins.size)


def foreground_regions(frame, weights, first_size):
    """Find separated peaks of foreground evidence at three target scales."""
    import cv2
    from .geometry import clip_box

    dims = np.array(frame.shape[1::-1])
    minimum_side = min(6, min(first_size))
    small = np.maximum(1, np.rint(np.minimum(24 / first_size, 400 / dims) * dims)).astype(int)
    ratio = small / dims
    image = cv2.resize(frame, tuple(small), interpolation=cv2.INTER_AREA)
    evidence = weights[color_bins(image)].astype(np.float32)
    for scale in (0.60, 1.0, 1.67):
        extent = first_size * scale
        pixels = np.rint(extent * ratio).astype(int)
        if min(pixels) < 5 or (pixels > small).any():
            continue
        inner = tuple(np.maximum(3, np.rint(0.68 * pixels).astype(int)))
        outer = tuple(np.maximum(5, np.rint(1.70 * pixels).astype(int)))
        response = cv2.boxFilter(evidence, -1, inner) - 0.70 * cv2.boxFilter(evidence, -1, outer)
        dx, dy = np.maximum(1, pixels // 2)
        for _ in range(4):
            _, strength, _, (x, y) = cv2.minMaxLoc(response)
            if strength <= 0:
                break
            response[max(0, y - dy):y + dy + 1, max(0, x - dx):x + dx + 1] = -2
            xy = (np.array([x, y]) + 0.5) / ratio
            box = clip_box((*(xy - extent / 2), *extent), *dims)
            if min(box[2:]) < minimum_side:
                continue
            yield strength, box, xy, extent


def contrast_regions(frame, first_size, polarity):
    """Propose small regions with the first object's luminance polarity against its surroundings."""
    import cv2
    from .geometry import clip_box

    dims = np.asarray(frame.shape[1::-1])
    minimum_side = min(6, min(first_size))
    small = np.maximum(1, np.rint(dims * min(1.0, 640 / max(dims)))).astype(int)
    ratio = small / dims
    image = cv2.resize(frame, tuple(small), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    squared = gray * gray
    for scale in (0.5, 0.8, 1.25):
        extent = first_size * scale
        pixels = np.maximum(3, np.rint(extent * ratio).astype(int))
        inner = tuple(np.maximum(3, np.rint(pixels * 0.62).astype(int)))
        outer = tuple(np.maximum(5, np.rint(pixels * 1.58).astype(int)))
        surround = cv2.boxFilter(gray, -1, outer)
        variance = np.maximum(0, cv2.boxFilter(squared, -1, outer) - surround * surround)
        contrast = polarity * (cv2.boxFilter(gray, -1, inner) - surround) / (8 + np.sqrt(variance))
        dx, dy = np.maximum(1, pixels // 2)
        for _ in range(6):
            _, strength, _, (x, y) = cv2.minMaxLoc(contrast)
            if strength <= 0:
                break
            contrast[max(0, y - dy):y + dy + 1, max(0, x - dx):x + dx + 1] = -2
            xy = (np.asarray([x, y]) + 0.5) / ratio
            box = clip_box((*(xy - extent / 2), *extent), *dims)
            if min(box[2:]) >= minimum_side:
                yield strength, box, xy, extent


class _Appearance(NamedTuple):
    frame: int
    tile: np.ndarray
    foreground: np.ndarray
    pattern: np.ndarray


def _appearance(frame, tile):
    import cv2

    pattern = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pattern -= pattern.mean()
    pattern /= max(1.0, np.linalg.norm(pattern))
    return _Appearance(frame, tile, _histogram(color_bins(tile[2:-2, 2:-2])), pattern)


class AppearanceMemory:
    MAX_SAMPLES = 6
    SAMPLE_INTERVAL = 4

    def __init__(self, anchor, samples=None, *, use_foreground_margin=False):
        self.use_foreground_margin = use_foreground_margin
        self.anchor = _appearance(1, anchor[12:28, 12:28].copy())
        background = _histogram(color_bins(anchor)[COLOR_RING])
        self.axis = self.anchor.foreground - background
        self.separation = 1 - self.anchor.foreground @ background
        self.samples = [self.anchor] if samples is None else [
            _appearance(frame, tile) for frame, tile in samples
        ]

    def accepts(self, grid, bins, frame, verified):
        current = _appearance(frame, grid[12:28, 12:28])
        background = _histogram(bins[COLOR_RING])
        target = current.foreground @ self.axis
        contrast = (target - background @ self.axis) / max(0.1, 2 * self.separation)
        identity = target / max(0.1, self.separation)
        pattern = np.vdot(current.pattern, self.anchor.pattern)
        if verified:
            # Only the independent first-frame verifier may teach future observations.
            if frame - self.samples[-1].frame >= self.SAMPLE_INTERVAL:
                self.samples = (self.samples + [current._replace(tile=current.tile.copy())])[-self.MAX_SAMPLES:]
            if (self.separation <= 0.12 or (contrast >= 0.08 and identity >= -0.10)
                    or (pattern >= 0.15 and contrast >= -0.25)):
                return True
        elif (contrast > 0.27 and identity > 0.12
                and (pattern > 0.12 or current.foreground @ self.anchor.foreground > 0.92)):
            return True
        elif contrast >= 0.10:
            for sample in self.samples:
                if frame - sample.frame <= 48:
                    match = current.foreground @ sample.foreground
                    if (match >= 0.80 and match - background @ sample.foreground >= 0.12
                            and np.vdot(current.pattern, sample.pattern) >= 0.36):
                        return True
        if self.use_foreground_margin:
            # In a different scene the original background can resemble the target.
            # Compare the candidate and its current surroundings to the foreground alone.
            match = current.foreground @ self.anchor.foreground
            return match >= 0.65 and match - background @ self.anchor.foreground >= 0.30
        return False
