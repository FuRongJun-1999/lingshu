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


def normalize(reference, query, grid, geometry, *, fixed=False):
    """Estimate a coarse brightness change before knowing the rotation.

    Solid-angle weighted moments are invariant to a same-center rotation
    over a complete sphere. Masking, clipping and resampling make this an
    approximation, used only to seed the subsequent geometric checks.
    """
    rays, weights = _grid(256)[:2]
    use = _outside(rays, geometry, 0.)
    ref = (reference @ _LUMA).ravel()
    cur = (query @ _LUMA)[use]
    if fixed:
        m, s = _spread(ref[use.ravel()], weights[use] / weights[use].sum())
    else:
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
    return rays, weights, east, north, samples & train & interior, samples & ~train, interior


def _samples(gray, geometry, *, check=False, anchor=None, flow=False):
    h = len(gray)
    rays, area, east, north, train, test, interior = _grid(h)
    # 2 pixels cover a downsampled block's half diagonal plus a neighbour.
    use = (test if check else train) & _outside(rays, geometry, 2 * np.pi / h)
    if anchor is not None:
        # The fixed mount also occludes the reference. Reserve the entire
        # allowed refinement arc around the seed, including intermediate fits.
        axis, radius = geometry
        projected = (anchor.T @ axis, radius if flow else radius + 6.)
        use &= _outside(rays, projected, 2 * np.pi / h)
    if flow:
        # Keep the finite-difference neighbours within held-out tiles.
        use &= interior
    mass = area[use]
    jac = None
    if not check or flow:
        i, j = np.nonzero(use)
        dx = (gray[i, j + 1] - gray[i, j - 1]) * (.5 * h / np.pi) / mass
        dy = (gray[i - 1, j] - gray[i + 1, j]) * (.5 * h / np.pi)
        # Directional derivative for a right-composed infinitesimal turn.
        jac = north[use] * dx[:, None] - east[use] * dy[:, None]
    return rays[use], gray[use], mass / mass.sum(), jac


def _warp(image, rays, rotation):
    return sp.sample_erp(image[..., None], rays @ rotation.T)[:, 0]


def _level(ref, cur, rotation, geometry, *, anchor=None):
    rays, y, w, jac = _samples(cur, geometry, anchor=anchor)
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
        if anchor is not None and np.trace(rotation.T @ anchor) < 1 + 2 * np.cos(np.deg2rad(6.)):
            return None
        gain, bias = gain + delta[3], bias + delta[4]
        if angle < 2e-5 and abs(delta[3]) < .001 and abs(delta[4]) < .2:
            break
    return rotation, gain, bias


def _residual_flow(ref, cur, geometry, rotation, gain, bias):
    """Check for coherent tangent motion. Never adjust the estimated turn."""
    rays, y, w, jac = _samples(cur, geometry, check=True, anchor=rotation, flow=True)
    x = _warp(ref, rays, rotation)
    error = gain * x + bias - y
    # jac = ray x gradient. At unit inverse depth, projecting a common
    # translation into each tangent plane contributes gradient . translation.
    tangent = np.cross(jac, rays)
    a = np.column_stack([jac, tangent, x, np.ones_like(x)])
    weight = np.sqrt(w / np.maximum(1., np.abs(error) / 8.))
    delta, _, rank, _ = np.linalg.lstsq(a * weight[:, None], error * weight, rcond=1e-6)
    if rank < 8 or not np.isfinite(delta).all():
        return None
    return float(np.degrees(np.linalg.norm(delta[3:6])))


def _check(ref, cur, geometry, seed, rotation, gain, bias, *, fixed=False):
    rays, y, w, _ = _samples(cur, geometry, check=True, anchor=seed if fixed else None)
    x = _warp(ref, rays, rotation)
    m, s = _spread(x, w)
    u, t = _spread(y, w)
    if min(s, t) < 4.:
        return None
    corr = np.clip(w @ ((x - m) * (y - u)) / (s * t), -1., 1.)

    def loss(values):
        return float(w @ np.abs(np.clip(gain * values + bias, 0., 255.) - y))

    return dict(check_pixels=len(y), correlation=float(corr),
                seed_mae=loss(_warp(ref, rays, seed)), refined_mae=loss(x))


def _agrees(check):
    return (check["correlation"] >= .9 and check["refined_mae"] <= 10.
            and check["refined_mae"] <= check["seed_mae"] + .1)


def _highlight_fit(reference, query, geometry, rotation, gain, bias):
    """Try a common RGB response fitted only to usable background channels."""
    rays, area, _, _, train, check, _ = _grid(256)
    bg = _outside(rays, geometry, 2 * np.pi / 256)
    use = train & bg
    w = area[use] / area[use].sum()
    y = query[use].astype(float)
    clipped = float(w @ (y >= 254).mean(axis=1))
    if clipped < .02:
        return None
    x = sp.sample_erp(reference, rays[use] @ rotation.T)
    valid = (x > 2) & (x < 253) & (y > 2) & (y < 253)
    if w @ valid.mean(axis=1) < .15:
        return None
    weights = (w[:, None] * valid)[valid]
    x, y = x[valid], y[valid]
    w = weights / weights.sum()
    if _spread(x, w)[1] < 12.:
        return None
    for _ in range(5):
        m, s = _spread(x, w)
        if s < 8.:
            return None
        u = w @ y
        slope = (w * (x - m)) @ (y - u) / (s * s)
        offset = u - slope * m
        w = weights / np.maximum(1., np.abs(slope * x + offset - y) / 8.)
        w /= w.sum()
    if not (1. < slope <= 2. and abs(offset) <= 80.):
        return None

    # Compare the two frozen responses on separate tiles, including all
    # saturated channels. No target pixel can affect the choice.
    use = check & bg
    w = area[use] / area[use].sum()
    x = sp.sample_erp(reference, rays[use] @ rotation.T)
    y = query[use]

    def error(g, b):
        return float(w @ np.abs(np.clip(g * x + b, 0., 255.) - y).mean(axis=1))

    improvement = error(gain, bias) - error(slope, offset)
    if improvement < .25:
        return None
    return slope, offset, dict(clipped_fraction=clipped, rgb_mae_reduction=improvement)


def refine(reference, query, estimate, geometry, *, fixed=False):
    """Require a valid feature seed, then verify on separate background tiles."""
    if estimate["rotation"] is None:
        return estimate
    seed = np.asarray(estimate["rotation"])
    ref, cur = reference @ _LUMA, query @ _LUMA
    result = dict(estimate, observed=False, status="deferred", rotation=None)

    def small(image):
        return image.reshape(64, 4, 128, 4).mean(axis=(1, 3))

    anchor = seed if fixed else None
    low_ref, low_cur = small(ref), small(cur)
    coarse = _level(low_ref, low_cur, seed, geometry, anchor=anchor)
    fitted = _level(ref, cur, coarse[0], geometry, anchor=anchor) if coarse is not None else None
    if fitted is None:
        return dict(result, reason="ill_conditioned_fit")
    rotation, gain, bias = fitted
    change = np.degrees(np.arccos(np.clip((np.trace(rotation.T @ seed) - 1.) / 2, -1., 1.)))
    if not change <= 6.:
        return dict(result, reason="excessive_correction")

    native = None
    details = {}
    if geometry is not None and not fixed:
        alternative = _highlight_fit(reference, query, geometry, rotation, gain, bias)
        if alternative is not None:
            g, b, info = alternative
            candidate = _check(ref, cur, geometry, seed, rotation, g, b)
            if candidate is not None and _agrees(candidate):
                gain, bias, native, details = g, b, candidate, info
    if not (.4 <= gain <= 2. and abs(bias) <= 80.):
        return dict(result, reason="excessive_correction")
    if native is None:
        native = _check(ref, cur, geometry, seed, rotation, gain, bias, fixed=fixed)
    if native is None:
        return dict(result, reason="low_validation_texture")
    light = dict(gain=float(gain), bias=float(bias), change_deg=float(change), **native, **details)
    result["photometric"] = light
    if fixed:
        # A two-lens rig can have sub-block discrepancies even on a turn.
        # Check 4x4 means both ways. Never independently refit the inverse.
        fwd = _check(low_ref, low_cur, geometry, seed, rotation, gain, bias, fixed=True)
        rev = _check(low_cur, low_ref, geometry, seed.T, rotation.T, 1 / gain, -bias / gain, fixed=True)
        if fwd is None or rev is None:
            return dict(result, reason="low_validation_texture")
        light.update(block_forward=fwd, block_reverse=rev)
        if (native["refined_mae"] > native["seed_mae"] + .1
                or not _agrees(fwd) or not _agrees(rev)):
            return dict(result, reason="photometric_disagreement")
        forward = _residual_flow(low_ref, low_cur, geometry, rotation, gain, bias)
        reverse = _residual_flow(low_cur, low_ref, geometry, rotation.T, 1 / gain, -bias / gain)
        flow = None if forward is None or reverse is None else max(forward, reverse)
        light["residual_flow_deg"] = flow
        if flow is None or flow > .25:
            return dict(result, reason="inconsistent_motion")
    elif not _agrees(native):
        return dict(result, reason="photometric_disagreement")
    return dict(result, status="candidate", rotation=rotation.tolist(), reason=None)
