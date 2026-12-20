"""Optional direct refinement of a native, same-center spherical match.

Only the unmasked query background can influence the transform or brightness
transfer. No ground-truth pose, model file or mutable world state enters here.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from lingshu.world.recon import spherical as sp


_LUMA = np.array([.299, .587, .114])


def _outside(rays, geometry, margin):
    if geometry is None:
        return np.ones(rays.shape[:2], bool)
    axis, radius = geometry
    return rays @ axis < np.cos(np.deg2rad(radius) + margin)


def _spread(x, w):
    mean = w @ x
    return mean, np.sqrt(w @ ((x - mean) ** 2))


def normalize(reference, query, grid, geometry):
    """Estimate a coarse brightness change before knowing the rotation.

    Solid-angle weighted moments are invariant to a same-center rotation
    over a complete sphere. Masking, clipping and resampling make this an
    approximation, used only to seed the subsequent geometric checks.
    """
    rays, weights = _grid(256)[:2]
    use = _outside(rays, geometry, 0.)
    ref = (reference @ _LUMA).ravel()
    cur = (query @ _LUMA)[use]
    m, s = _spread(ref, weights.ravel() / weights.sum())
    u, t = _spread(cur, weights[use] / weights[use].sum())
    if min(s, t) < 4. or not .4 <= s / t <= 2.5:
        return grid
    scale = s / t
    shift = (m - u * scale) / 255. + (scale - 1.) * .5
    # Every statistic scales with positive contrast. Only the centered
    # RGB means (4 ring triplets, 2x4 hex triplets) also take the offset.
    result = grid.astype(np.float64) * scale
    result[..., :24].reshape(16, 32, 4, 6)[..., :3] += shift
    result[..., 24:].reshape(16, 32, 8, 15)[..., :3] += shift
    return result


def _spin(v):
    x, y, z = v
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle = np.linalg.norm(v)
    return (np.eye(3) + np.sinc(angle / np.pi) * skew
            + .5 * np.sinc(.5 * angle / np.pi) ** 2 * (skew @ skew))


@lru_cache(maxsize=2)
def _grid(h):
    i, j = np.indices((h, 2 * h))
    rays = sp.directions(h)
    weights = np.hypot(rays[..., 0], rays[..., 1])
    east = np.cross([0., 0., 1.], rays) / weights[..., None]
    north = np.cross(rays, east)
    # The same 8x16 checkerboard at both scales. Derivatives never cross
    # into a held-out tile. Avoid the longitude singularity near the poles.
    side, step = h // 8, h // 64
    interior = (i % side > 0) & (i % side < side - 1) & (j % side > 0) & (j % side < side - 1)
    samples = (i % step == step // 2) & (j % step == step // 2) & (weights > .15)
    train = (i // side + j // side) % 2 == 0
    return rays, weights, east, north, samples & train & interior, samples & ~train


def _samples(gray, geometry, *, check=False):
    h = len(gray)
    rays, area, east, north, train, test = _grid(h)
    # 2 pixels cover a downsampled block's half diagonal plus a neighbour.
    use = (test if check else train) & _outside(rays, geometry, 2 * np.pi / h)
    mass = area[use]
    jac = None
    if not check:
        i, j = np.nonzero(use)
        dx = (gray[i, j + 1] - gray[i, j - 1]) * (.5 * h / np.pi) / mass
        dy = (gray[i - 1, j] - gray[i + 1, j]) * (.5 * h / np.pi)
        # Directional derivative for a right-composed infinitesimal turn.
        jac = north[use] * dx[:, None] - east[use] * dy[:, None]
    return rays[use], gray[use], mass / mass.sum(), jac


def _warp(image, rays, rotation):
    return sp.sample_erp(image[..., None], rays @ rotation.T)[:, 0]


def _level(ref, cur, rotation, geometry):
    rays, y, w, jac = _samples(cur, geometry)
    m, s = _spread(_warp(ref, rays, rotation), w)
    u, t = _spread(y, w)
    if min(s, t) < 4.:
        return None
    gain, bias = t / s, u - m * (t / s)
    for _ in range(6):
        x = _warp(ref, rays, rotation)
        error = gain * x + bias - y
        # Huber iteratively reweighted least squares on three tangent
        # coordinates and a shared affine brightness transfer.
        factor = np.sqrt(w / np.maximum(1., np.abs(error) / 8.))
        a = np.column_stack([jac, x, np.ones_like(x)])
        delta, _, rank, _ = np.linalg.lstsq(a * factor[:, None], -error * factor, rcond=1e-6)
        angle = np.linalg.norm(delta[:3])
        if rank < 5 or not np.isfinite(delta).all() or angle > .06:
            return None
        rotation = rotation @ _spin(delta[:3])
        gain, bias = gain + delta[3], bias + delta[4]
        if angle < 2e-5 and abs(delta[3]) < .001 and abs(delta[4]) < .2:
            break
    return rotation, gain, bias


def refine(reference, query, estimate, geometry):
    """Require a valid feature seed, then verify on separate background tiles."""
    if estimate["rotation"] is None:
        return estimate
    seed = np.asarray(estimate["rotation"])
    ref, cur = reference @ _LUMA, query @ _LUMA
    result = dict(estimate, observed=False, status="deferred", rotation=None)

    def small(image):
        return image.reshape(64, 4, 128, 4).mean(axis=(1, 3))

    coarse = _level(small(ref), small(cur), seed, geometry)
    fitted = _level(ref, cur, coarse[0], geometry) if coarse is not None else None
    if fitted is None:
        return dict(result, reason="ill_conditioned_fit")
    rotation, gain, bias = fitted
    change = np.degrees(np.arccos(np.clip((np.trace(rotation.T @ seed) - 1.) / 2, -1., 1.)))
    if not (.4 <= gain <= 2. and abs(bias) <= 80. and change <= 6.):
        return dict(result, reason="excessive_correction")

    rays, y, w, _ = _samples(cur, geometry, check=True)
    x = _warp(ref, rays, rotation)
    m, s = _spread(x, w)
    u, t = _spread(y, w)
    if min(s, t) < 4.:
        return dict(result, reason="low_validation_texture")
    corr = np.clip(w @ ((x - m) * (y - u)) / (s * t), -1., 1.)

    def loss(values):
        return float(w @ np.abs(np.clip(gain * values + bias, 0., 255.) - y))

    before, after = loss(_warp(ref, rays, seed)), loss(x)
    result["photometric"] = dict(gain=float(gain), bias=float(bias), change_deg=float(change),
                                 check_pixels=len(y), correlation=float(corr),
                                 seed_mae=before, refined_mae=after)
    if not (corr >= .9 and after <= 10. and after <= before + .1):
        return dict(result, reason="photometric_disagreement")
    return dict(result, status="candidate", rotation=rotation.tolist(), reason=None)
