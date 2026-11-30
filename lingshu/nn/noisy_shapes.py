"""Matched shape evidence for small, noisy images in the Hex scene vocabulary."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def _filters(height, width, image_size):
    # Linear correlation for valid (unwrapped) windows. Cache only small images.
    radii = sorted(
        set(max(2, round(image_size * f)) for f in (0.055, 0.085, 0.12, 0.16, 0.21))
    )
    filters = []
    for r in radii:
        y, x = np.mgrid[-r : r + 1, -r : r + 1]
        masks = [("circle", x * x + y * y <= r * r)]
        for h in (max(2, r - 1), 2 * r):
            yy, xx = np.mgrid[: h + 1, -r : r + 1]
            masks.append(("triangle", np.abs(xx) <= yy * (0.9 if h < r else r / h)))
        for period in (2, 3, 4):
            masks.append(("stripe", (x[:-1, :-1] + r) % period == 0))
        for name, mask in masks:
            mh, mw = mask.shape
            if mh > height or mw > width:
                continue
            weights = mask.astype(float)
            # A surrounding background ring rejects uniform colour fields.
            weights = np.pad(weights, 2)
            fh, fw = weights.shape
            if fh > height or fw > width:
                continue
            area = weights.sum()
            weights -= weights.mean()
            norm = np.linalg.norm(weights)
            if not norm:
                continue
            fft = np.fft.rfft2(weights / norm, s=(height, width), axes=(0, 1)).conj()
            filters.append((name, fft, fh, fw, float(area)))
    return filters


def estimate_noise(rgb):
    h, w = rgb.shape[:2]
    if min(h, w) < 5:
        return 0.0
    # A diagonal high-pass isolates pixel noise from slowly varying illumination.
    block = rgb[: min(h, 160), : min(w, 160)]
    d = block[:-1, :-1] - block[1:, :-1] - block[:-1, 1:] + block[1:, 1:]
    return float(np.median(np.abs(d)) / 1.349)


def recover_shape(rgb):
    """Return measured shape/colour/bounds or None for weak/ambiguous support."""
    from PIL import Image

    h, w = rgb.shape[:2]
    if min(h, w) < 9:
        return None
    shrink = min(1.0, 80 / max(h, w))
    if shrink < 1:
        dims = (max(1, round(w * shrink)), max(1, round(h * shrink)))
        rgb = np.asarray(
            Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")).resize(
                dims, Image.Resampling.BOX
            ),
            dtype=float,
        )
    hh, ww = rgb.shape[:2]
    chroma = rgb - (rgb.sum(axis=2, keepdims=True) - rgb) / 2
    chroma -= np.median(chroma, axis=(0, 1))
    # Select the colour with the strongest spatially coherent patch, not the brightest pixel.
    k = max(2, min(hh, ww) // 11)
    sums = np.pad(chroma, ((1, 0), (1, 0), (0, 0))).cumsum(0).cumsum(1)
    local = (sums[k:, k:] - sums[:-k, k:] - sums[k:, :-k] + sums[:-k, :-k]) / (k * k)
    peaks = local.max(axis=(0, 1))
    channel = int(np.argmax(peaks))
    plane = chroma[:, :, channel]
    sigma = max(12.0, float(np.median(np.abs(plane - np.median(plane))) / 0.6745))
    pad = max(2, min(hh, ww) // 10)
    padded = np.pad(plane, pad)
    ph, pw = padded.shape
    spectrum = np.fft.rfft2(padded)
    scores = {}
    boxes = {}
    for name, kernel, fh, fw, area in _filters(ph, pw, min(hh, ww)):
        corr = np.fft.irfft2(spectrum * kernel, s=(ph, pw), axes=(0, 1))
        valid = corr[: ph - fh + 1, : pw - fw + 1]
        iy, ix = np.unravel_index(valid.argmax(), valid.shape)
        score = float(valid[iy, ix]) / sigma
        if score > scores.get(name, -1):
            scores[name] = score
            boxes[name] = (
                max(0, ix + 2 - pad),
                max(0, iy + 2 - pad),
                min(ww - 1, ix + fw - 3 - pad),
                min(hh - 1, iy + fh - 3 - pad),
            )
    if len(scores) < 2:
        return None
    best, runner = sorted(scores, key=scores.get, reverse=True)[:2]
    z, gap = scores[best], scores[best] - scores[runner]
    if z < 6.5 or gap < max(0.60, 0.055 * z) or peaks[channel] < 25:
        return None
    box = boxes[best]
    bbox = tuple(
        min(
            (w if i % 2 == 0 else h) - 1,
            int(round(p * (w / ww if i % 2 == 0 else h / hh))),
        )
        for i, p in enumerate(box)
    )
    color = ("red", "green", "blue")[channel]
    cy = min(2, int((bbox[1] + bbox[3] + 1) * 1.5 / h))
    cx = min(2, int((bbox[0] + bbox[2] + 1) * 1.5 / w))
    shape_support = min(0.99, 0.5 + gap / max(z, 1))
    color_support = min(
        0.99,
        max(
            0.0, (peaks[channel] - np.partition(peaks, -2)[-2]) / max(peaks[channel], 1)
        ),
    )
    return dict(
        category=best + "|" + color,
        shape=best,
        color=color,
        bbox=bbox,
        pos="r" + str(3 * cy + cx),
        confidence=round(shape_support * color_support, 4),
        shape_confidence=round(shape_support, 4),
        color_confidence=round(float(color_support), 4),
        shape_scores=scores,
        features={
            "method": "noise_matched_shape",
            "response_snr": z,
            "response_margin": gap,
        },
    )
