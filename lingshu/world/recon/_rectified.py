"""Sparse same-row matching on bounded rectified working images.

The caller validates image dimensions and the disparity bound. All coordinates
here are working pixel centres. No camera model or depth is estimated.
"""
from __future__ import annotations

import numpy as np

from . import features


_RADIUS = 4


def _windows(gray, radius):
    side = 2 * radius + 1
    return np.lib.stride_tricks.sliding_window_view(gray, (side, side))


def _corners(gray):
    # Strong, isolated contours often straddle two depths. Prefer texture on
    # all four sides, while retaining the Harris ordering as a weak prior.
    points = features.detect_corners(gray, max_n=4000, border=9, rel_thresh=1e-5)
    if not len(points):
        return points.astype(np.intp)
    x, y = points.astype(np.intp).T
    patches = _windows(gray, 6)[y - 6, x - 6]
    contrast = np.maximum(3., patches.std(axis=(1, 2)))
    quadrants = np.stack([patches[:, i:i+6, j:j+6] for i in (0, 7) for j in (0, 7)])
    balance = np.minimum(1., 3 * quadrants.std(axis=(2, 3)).min(axis=0) / contrast)
    detail = (np.abs(patches[:, 1:, 1:] - patches[:, :-1, 1:])
              + np.abs(patches[:, 1:, 1:] - patches[:, 1:, :-1]))
    strength = (detail / (detail + 12)).mean(axis=(1, 2))
    scores = balance * strength / (np.arange(len(x)) + 500) ** .3
    # No one repeated texture should consume most of the 500-point budget.
    h, w = gray.shape
    tile = (y * 8 // h) * 12 + x * 12 // w
    counts = np.zeros(96, int)
    keep = []
    for i in np.argsort(-scores, kind="stable"):
        if counts[tile[i]] < 20:
            counts[tile[i]] += 1
            keep.append(i)
            if len(keep) == 500:
                break
    return points[keep].astype(np.intp)


def _batches(count, width):
    # Bound the number of 9x9 windows per gather, even at the widest search.
    # 2048 float32 patches occupy at most 648 KiB before temporary arrays.
    size = max(1, 2048 // width)
    for start in range(0, count, size):
        yield slice(start, start + size)


def _normalize_inplace(patch):
    """Normalize a private advanced-indexing copy, never the sliding view."""
    patch -= patch.mean(axis=-1, keepdims=True)
    std = np.sqrt((patch * patch).mean(axis=-1))
    patch /= np.maximum(std[..., None], 1e-5)
    return std


def _correlate(normalized, candidates):
    std = _normalize_inplace(candidates)
    np.multiply(candidates, normalized, out=candidates)
    return candidates.mean(axis=-1), std


def _census(patch):
    return patch > patch[..., patch.shape[-1] // 2, None]


def _row_check(first, second, points, limit):
    # Probe *before* filtering by same-row match success. Testing only
    # survivors would favour the assumed epipolar line by construction.
    n = min(64, len(points))
    if not n:
        return 0, 0
    x, y = points[np.linspace(0, len(points) - 1, n, dtype=int)].T - _RADIUS
    a = first[y, x].reshape(n, 1, -1)
    sa = _normalize_inplace(a)
    offsets = np.arange(limit + 1)
    scores = np.empty((n, 5), dtype=a.dtype)
    for block in _batches(n, len(offsets)):
        u = x[block, None] - offsets
        cols = np.maximum(0, u)
        for i, offset in enumerate((-2, -1, 0, 1, 2)):
            raw = second[y[block, None] + offset, cols].reshape(len(u), len(offsets), -1)
            corr, sb = _correlate(a[block], raw)
            scores[block, i] = np.max(np.where((u >= 0) & (sb >= 6.), corr, -1.), axis=1)
    rival, best = np.partition(scores, -2, axis=1)[:, -2:].T
    useful = (sa[:, 0] >= 6.) & (best >= .8) & (best - rival > .01)
    center = useful & (scores.argmax(axis=1) == 2)
    return int(useful.sum()), int(center.sum())


def _match(first, second, points, step, limit):
    # Search the opposite sign and zero as explicit competing hypotheses.
    # Do not force swaps or a stationary camera to have positive disparity.
    offsets = np.arange(-limit, limit + 1)
    valid = np.zeros(len(points), bool)
    disparity = np.zeros(len(points), np.intp)
    delta = np.zeros(len(points))
    for block in _batches(len(points), len(offsets)):
        x, y = points[block].T - _RADIUS
        u = x[:, None] + step * offsets
        inside = (u >= 0) & (u < second.shape[1])
        a = first[y, x].reshape(len(x), 1, -1)
        b = second[y[:, None], u.clip(0, second.shape[1] - 1)].reshape(len(x), len(offsets), -1)
        # Compare raw values before either buffer is overwritten. Dividing
        # the exact disagreement count retains the original float64 mean.
        ordinal = np.count_nonzero(_census(a) != _census(b), axis=-1) / a.shape[-1]
        sa = _normalize_inplace(a)
        corr, sb = _correlate(a, b)
        np.clip(corr, -1., 1., out=corr)
        cost = 1. - corr + .6 * ordinal
        cost[~inside] = np.inf
        i = np.arange(len(x))
        k = cost.argmin(axis=1)
        best = cost[i, k]
        rival = np.min(np.where(np.abs(offsets - offsets[k, None]) > 2, cost, np.inf), axis=1)
        # A positive winner must be unique even inside its own basin.
        unique = (np.abs(cost - best[:, None]) < 1e-6).sum(axis=1) == 1
        j = k.clip(1, len(offsets) - 2)
        ok = ((k == j) & (offsets[k] > 0) & inside[i, j - 1] & inside[i, j + 1]
              & unique & np.isfinite(rival) & (best < .8 * rival) & (rival - best > .08)
              & (sa[:, 0] >= 6) & (sb[i, k] >= 6) & (corr[i, k] >= .86))
        # Interpolate only the smooth correlation, not the binary cost.
        before, after = corr[i, j - 1], corr[i, j + 1]
        curvature = 2. * corr[i, j] - before - after
        valid[block] = ok & (curvature > 1e-4)
        disparity[block] = offsets[k]
        delta[block] = np.clip(.5 * (after - before) / np.maximum(curvature, 1e-4), -.5, .5)
    return valid, disparity, delta


def match(left, right, limit):
    points = _corners(left)
    first, second = [_windows(g.astype(np.float32), _RADIUS) for g in (left, right)]
    votes, centered = _row_check(first, second, points, limit)
    metrics = dict(corners=len(points), row_votes=votes, centered=centered)
    if votes < 12 or centered < 8 or centered * 2 <= votes:
        return None, None, metrics
    ok, d, sub = _match(first, second, points, -1, limit)
    metrics["distinctive"] = int(ok.sum())
    source = points[ok]
    paired = source.copy()
    paired[:, 0] -= d[ok]
    reverse, back, correction = _match(second, first, paired, 1, limit)
    offsets = d[ok] + sub[ok]
    consistent = reverse & (np.abs(offsets - (back + correction)) <= 1.)
    metrics["reciprocal"] = int(consistent.sum())
    source = source[consistent]
    offsets = offsets[consistent]
    # Demand two additional nearby matches with similar disparity, without
    # using their offsets to fill gaps or averaging across a depth boundary.
    distance = np.sum((source[:, None] - source[None, :]) ** 2, axis=2)
    near = (distance > 4) & (distance <= 42 ** 2)
    agree = near & (np.abs(offsets[:, None] - offsets[None, :]) < 3.)
    count = agree.sum(axis=1)
    keep = (count >= 2) & (count >= .25 * near.sum(axis=1))
    source = source[keep]
    target = source.astype(float)
    target[:, 0] -= offsets[keep]
    metrics["supported"] = len(source)
    return source, target, metrics


def rank_order(left, right, source, target):
    """Estimate sensitivity to horizontal shift for an existing proposal set."""
    # The matcher admits only interior winners with a complete 9x9
    # footprint one pixel to either side. Interpolate at the returned x.
    x, y = source.astype(np.intp).T
    u = target[:, 0]
    start = u.astype(np.intp)
    alpha = (u - start)[:, None, None]
    dy, dx = np.mgrid[-4:5, -4:5]
    rows = y[:, None, None] + dy
    col = start[:, None, None] + dx
    a = left[rows, x[:, None, None] + dx].astype(np.float64)
    b = (1. - alpha) * right[rows, col] + alpha * right[rows, col + 1]

    # Share one robust contrast ratio across the frame. Only the offset
    # is local, so a weak patch cannot fit its own arbitrary gain.
    def contrast(z):
        return np.maximum(1., z.std(axis=(1, 2)))

    gain = np.clip(np.median(contrast(a) / contrast(b)), .4, 2.5)
    first = a[:, 2:7, 2:7]
    second = gain * b[:, 2:7, 2:7]
    error = first - second
    residual = np.abs(error - error.mean(axis=(1, 2), keepdims=True)).mean(axis=(1, 2))
    derivative = np.diff((first + second) * .5, axis=2)
    strength = np.sqrt(np.mean(derivative ** 2, axis=(1, 2)))
    # A first-order horizontal shift induces a residual proportional to
    # the horizontal derivative. Noise floors are in grayscale units.
    cost = (residual + 1.) / (strength + 3.)
    return np.argsort(cost, kind="stable")
