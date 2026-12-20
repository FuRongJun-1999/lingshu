"""Hexagonal tangent-patch features and a linear head learned from paired views.

The caller supplies angular samples and correspondences. This module consumes
only numeric data and has no dependency on a camera, a pose or a model runtime.
"""
from __future__ import annotations

import numpy as np

from .hex_cnn import hex_conv, kernel_smooth


def _lattice():
    # Even height preserves odd-row parity when stacking independent patches.
    row, col = np.indices((12, 12)) - 6
    q = col - row // 2
    distance = np.maximum.reduce([abs(q), abs(row), abs(q + row)])
    east = col + .5 * (row % 2)
    north = -row * np.sqrt(3.) / 2
    return np.stack([east, north], -1), distance


def offsets(step_deg):
    """Offsets in a tangent plane, in radians, on a 12x12 odd-row lattice."""
    if type(step_deg) not in (float, int) or not 0 < step_deg <= 12:
        raise ValueError("expected a positive angular step up to 12 degrees")
    return _lattice()[0] * np.deg2rad(step_deg)


def pool(patches):
    """Pool four inner rings after applying the native 7-tap hex convolution.

    patches: [N,12,12,3], normalized RGB in [0,1]. No filter footprint used
    for pooling can reach a different patch. Angular magnitudes discard phase.
    """
    if (not isinstance(patches, np.ndarray) or patches.ndim != 4
            or not 1 <= len(patches) <= 512 or patches.shape[1:] != (12, 12, 3)
            or patches.dtype not in (np.float32, np.float64)
            or not np.isfinite(patches).all() or patches.min() < 0 or patches.max() > 1):
        raise ValueError("expected finite normalized 12x12 RGB patches")
    raw = patches.astype(np.float32) - .5
    low = hex_conv(raw.reshape(-1, 12, 3), kernel_smooth()).reshape(raw.shape)
    high = raw - low
    xy, distance = _lattice()
    stats = []
    for radius in (1, 2, 3, 4):
        mask = distance == radius
        ring = low[:, mask]
        edge = high[:, mask]
        stats.extend([ring.mean(axis=1), ring.std(axis=1), np.abs(edge).mean(axis=1)])
        theta = np.arctan2(xy[mask, 1], xy[mask, 0])
        for frequency in (1, 2):
            angle = (frequency * theta)[:, None]
            stats.append(np.hypot((ring * np.cos(angle)).mean(axis=1),
                                  (ring * np.sin(angle)).mean(axis=1)))
    return np.column_stack(stats).astype(np.float32)


def _array(x, limit):
    a = np.asarray(x)
    if (a.dtype.kind not in "iuf" or not a.size or not np.isfinite(a).all()
            or a.min() < -limit or a.max() > limit):
        raise ValueError("expected bounded finite real data")
    return a.astype(np.float64, copy=False)


class Projection:
    """Frozen affine map. Inference needs one view only."""

    def __init__(self, center, matrix):
        center, matrix = _array(center, 16), _array(matrix, 1e8)
        if (center.ndim != 1 or matrix.ndim != 2 or matrix.shape[0] != len(center)
                or not 1 <= matrix.shape[1] <= len(center) <= 256 or not np.any(matrix)):
            raise ValueError("invalid projection dimensions or empty projection")
        self.center = center.copy()
        self.matrix = matrix.copy()
        self.center.flags.writeable = self.matrix.flags.writeable = False

    def __call__(self, features):
        x = _array(features, 16)
        if not x.ndim or x.shape[-1] != len(self.center):
            raise ValueError("incompatible feature width")
        return (x - self.center) @ self.matrix


def fit(pairs, width=32):
    """Learn directions predictable across paired views without class labels.

    Each (x, y, weights) contains equally shaped feature matrices and one
    nonnegative weight per row. Every pair of views has equal total mass.
    Whiten the pooled within-view covariance S, diagonalize the symmetric
    cross-view covariance C in that basis and emphasize predictable modes.
    The regularizer and eigenvalue exponent were chosen on development scenes.
    """
    if type(width) is not int or not 1 <= width <= 256:
        raise ValueError("invalid projection width")
    n = 0
    for a, b, weights in pairs:
        x, y, w = _array(a, 16), _array(b, 16), _array(weights, 1e8)
        if (x.ndim != 2 or x.shape != y.shape or not width <= x.shape[1] <= 256
                or w.shape != (len(x),) or w.min() < 0 or w.sum() <= 0):
            raise ValueError("invalid feature pairs or weights")
        if n == 0:
            dim = x.shape[1]
            center = np.zeros(dim)
            same = np.zeros((dim, dim))
            cross = np.zeros_like(same)
        if x.shape[1] != dim:
            raise ValueError("inconsistent feature width")
        w = w / w.sum()
        center += w @ (x + y) / 2
        same += ((x.T * w) @ x + (y.T * w) @ y) / 2
        cross += ((x.T * w) @ y + (y.T * w) @ x) / 2
        n += 1
    if not n:
        raise ValueError("no training pairs")
    center = center / n
    s = same / n - np.outer(center, center)
    c = cross / n - np.outer(center, center)
    variance, axes = np.linalg.eigh(s)
    if variance[-1] < 1e-10:
        raise ValueError("no feature variation")
    white = axes / np.sqrt(np.maximum(variance, 0.) + 1e-5 * variance[-1])
    strength, modes = np.linalg.eigh(white.T @ c @ white)
    if strength[-1] < 1e-6:
        raise ValueError("no predictable signal")
    scale = np.clip(strength[::-1][:width], 0., 1.) ** 4
    return Projection(center, (white @ modes[:, ::-1][:, :width]) * scale)
