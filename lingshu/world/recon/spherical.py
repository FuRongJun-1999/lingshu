"""Complete 2:1 equirectangular panoramas, with +X front, +Y east and +Z north.

A rotation maps the NEW view's unit directions into the REFERENCE frame.
Only resampling and evaluation take a known rotation. Matching never sees it.
No depth, translation, identity or independent observation can be inferred.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


def _rotation(value):
    raw = np.asarray(value)
    if raw.shape != (3, 3) or raw.dtype.kind not in "iuf":
        raise ValueError("expected a real 3x3 rotation")
    r = raw.astype(np.float64)
    if (not np.isfinite(r).all() or np.abs(r).max() > 1.00001
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5, rtol=0)
            or np.linalg.det(r) < .99999):
        raise ValueError("expected a proper rotation")
    return r


def directions(height=16):
    """Unit rays through pixel centers. Longitude wraps at the left/right seam."""
    if type(height) is not int or not 2 <= height <= 1024:
        raise ValueError("invalid panorama height")
    latitude = (0.5 - (np.arange(height) + .5) / height)[:, None] * np.pi
    longitude = ((np.arange(2 * height) + .5) / height - 1.) * np.pi
    x = np.cos(latitude) * np.cos(longitude)
    y = np.cos(latitude) * np.sin(longitude)
    return np.stack([x, y, np.broadcast_to(np.sin(latitude), x.shape)], axis=-1)


def area_weights(height=16):
    """Normalized solid angle of every cell, including the polar rows."""
    grid = directions(height)
    weights = np.hypot(grid[..., 0], grid[..., 1])
    return weights / weights.sum()


def sample_erp(source, rays):
    """Bilinear RGB or feature lookup at unit directions. Output is floating point."""
    if (not isinstance(source, np.ndarray) or source.ndim != 3
            or source.shape[1] != 2 * source.shape[0] or not 2 <= len(source) <= 1024
            or not 1 <= source.shape[2] <= 2048 or source.size > 8_388_608
            or source.dtype not in (np.uint8, np.float32, np.float64)
            or not np.isfinite(source).all()):
        raise ValueError("expected finite H x 2H x C ERP data")
    h, w, channels = source.shape
    i, j, a, b = _mapping(h, rays, channels)
    a, b = a[..., None], b[..., None]
    left, right = i % w, (i + 1) % w
    below = np.minimum(j + 1, h - 1)
    top = (1 - a) * source[j, left] + a * source[j, right]
    bottom = (1 - a) * source[below, left] + a * source[below, right]
    return (1 - b) * top + b * bottom


def _mapping(h, rays, channels):
    r = np.asarray(rays)
    if (r.ndim < 1 or r.shape[-1] != 3 or r.dtype.kind not in "fiu"
            or r.size // 3 * channels > 8_388_608):
        raise ValueError("invalid direction array")
    r = r.astype(np.float64, copy=False)
    if (not np.isfinite(r).all() or np.any(np.abs(r) > 1.00001)
            or not np.allclose(np.linalg.norm(r, axis=-1), 1., atol=1e-5, rtol=0)):
        raise ValueError("expected finite unit rays")
    u = (np.arctan2(r[..., 1], r[..., 0]) / np.pi + 1) * h - .5
    v = np.clip(np.arccos(np.clip(r[..., 2], -1, 1)) * h / np.pi - .5, 0, h - 1)
    i, j = np.floor(u).astype(np.intp), v.astype(np.intp)
    return i, j, u - i, v - j


def rgb_sampler(height, rays):
    """Precompute a fixed bilinear lookup for repeated uint8 RGB frames.

    The callable captures only pixel indices and fractions. No caller array,
    frame or sampled value is retained. Interpolation order matches sample_erp.
    """
    if type(height) is not int or not 2 <= height <= 1024:
        raise ValueError("invalid panorama height")
    width = 2 * height
    i, j, a, b = _mapping(height, rays, 3)
    stride = width + 1
    index = j * stride + i % width
    for array in (index, a, b):
        np.asarray(array).flags.writeable = False

    def sample(rgb):
        if (not isinstance(rgb, np.ndarray) or rgb.shape != (height, width, 3)
                or rgb.dtype != np.uint8):
            raise ValueError("expected uint8 RGB panorama of the prepared size")
        # Pad a wrapped column and a clamped row, so one stored index
        # locates all four neighbours, even at the seam and south pole.
        planes = np.empty((3, height + 1, stride), dtype=np.uint8)
        planes[:, :-1, :-1] = rgb.transpose(2, 0, 1)
        planes[:, :-1, -1] = planes[:, :-1, 0]
        planes[:, -1] = planes[:, -2]
        planes = planes.reshape(3, -1)
        top = (1 - a) * planes.take(index, 1) + a * planes.take(index + 1, 1)
        below = index + stride
        bottom = (1 - a) * planes.take(below, 1) + a * planes.take(below + 1, 1)
        return np.ascontiguousarray(np.moveaxis((1 - b) * top + b * bottom, 0, -1))

    return sample


def rotate_erp(source, rotation, *, mask=None):
    """Resample about the same optical center. This is not a new observation.

    With a boolean H x 2H mask, return just the selected output pixels, in
    row-major order, as if indexing the full result with that mask.
    """
    if (not isinstance(source, np.ndarray) or source.ndim != 3
            or source.shape[1] != 2 * len(source)):
        raise ValueError("expected an ERP array")
    r = _rotation(rotation)
    if mask is not None and (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
                             or mask.shape != source.shape[:2]):
        raise ValueError("expected a boolean panorama mask")
    rays = directions(len(source)) @ r.T
    if mask is not None:
        rays = rays[mask]
    result = sample_erp(source, rays)
    if source.dtype == np.uint8:
        result = np.rint(result)
    return result.astype(source.dtype, copy=False)


def nearest_cells(rotation):
    """For supervised alignment only. Map each query ray to a reference cell."""
    rays = directions().reshape(-1, 3)
    return (rays @ _rotation(rotation).T @ rays.T).argmax(axis=1)


def tangent_rays(offsets):
    """Lift tangent-plane east/north offsets in radians onto each unit ray."""
    xy = np.asarray(offsets)
    if (xy.ndim != 3 or xy.shape[2] != 2 or not 1 <= xy.size <= 2048
            or xy.dtype.kind not in "fiu" or not np.isfinite(xy).all()
            or np.max(np.abs(xy.astype(np.float64))) > np.pi):
        raise ValueError("expected finite 2D angular offsets")
    xy = xy.astype(np.float64, copy=False)
    rho = np.linalg.norm(xy, axis=-1, keepdims=True)
    if rho.max() >= np.pi:
        raise ValueError("offset too large")
    rays = directions().reshape(512, 1, 1, 3)
    east = np.cross([0., 0., 1.], rays)
    east /= np.linalg.norm(east, axis=-1, keepdims=True)
    north = np.cross(rays, east)
    tangent = east * xy[..., :1] + north * xy[..., 1:]
    return rays * np.cos(rho) + tangent * np.sinc(rho / np.pi)


def _rings():
    rays = directions()
    east = np.cross([0., 0., 1.], rays)
    east /= np.linalg.norm(east, axis=-1, keepdims=True)
    north = np.cross(rays, east)
    phi = np.arange(24)[:, None] * (2 * np.pi / 24)
    ring = east[..., None, :] * np.cos(phi) + north[..., None, :] * np.sin(phi)
    for angle in np.deg2rad([3., 7., 15., 30.]):
        yield rays[..., None, :] * np.cos(angle) + ring * np.sin(angle)


@lru_cache(maxsize=1)
def _standard_rings():
    return tuple(rgb_sampler(256, rays) for rays in _rings())


def ring_features(rgb):
    """Weight-free baseline. Pool RGB on concentric circles at fixed angular radii."""
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or rgb.shape[1] != 2 * len(rgb) or not 16 <= len(rgb) <= 1024):
        raise ValueError("expected a full uint8 RGB panorama")
    if len(rgb) == 256:
        samples = (lookup(rgb) for lookup in _standard_rings())
    else:
        samples = (sample_erp(rgb, rays) for rays in _rings())
    stats = []
    for sample in samples:
        values = sample / 255.
        stats.extend([values.mean(axis=2) - .5, values.std(axis=2)])
    return np.concatenate(stats, axis=-1).astype(np.float32)


def _features(grid):
    if (not isinstance(grid, np.ndarray) or grid.ndim != 3 or grid.shape[:2] != (16, 32)
            or not 1 <= grid.shape[2] <= 2048 or grid.dtype not in (np.float32, np.float64)
            or not np.isfinite(grid).all()):
        raise ValueError("expected finite floating 16x32xD features")
    flat = grid.reshape(512, -1).astype(np.float64)
    scale = np.max(np.abs(flat), axis=1, keepdims=True)
    flat /= np.where(scale > 0, scale, 1)
    return flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)


def correspondences(reference, query):
    """Return query-to-reference flat cell indices, with -1 for missing/tied rays."""
    ref, cur = _features(reference), _features(query)
    if ref.shape != cur.shape:
        raise ValueError("feature dimensions differ")
    similarity = cur @ ref.T
    similarity[~np.any(cur, axis=1)] = -np.inf
    similarity[:, ~np.any(ref, axis=1)] = -np.inf

    def nearest(scores):
        # The runner-up is the row maximum after masking just one winner.
        # A duplicate winner remains in the row and still invalidates a tie.
        rest = scores.copy()
        first = rest.argmax(axis=1)
        selected = np.arange(len(first)), first
        best = rest[selected]
        rest[selected] = -np.inf
        second = rest.max(axis=1)
        ok = np.isfinite(second) & (best > second + 1e-7)
        return np.where(ok, first, -1)

    forward, reverse = nearest(similarity), nearest(similarity.T)
    mutual = (forward >= 0) & (reverse[forward] == np.arange(512))
    return forward, mutual


def _angles(a, b):
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1)))


def _median(values, weights):
    if not len(values):
        return None
    order = values.argsort()
    mass = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(mass, mass[-1] * .5)]])


def score(reference, query, rotation):
    """Known-pose evaluation only. Count abstentions as misses at 15 degrees."""
    ids, mutual = correspondences(reference, query)
    rays = directions().reshape(-1, 3)
    expected = rays @ _rotation(rotation).T
    error = _angles(expected, rays[ids])
    weights = area_weights().ravel()
    valid = ids >= 0

    def region(mask):
        use = valid & mask
        return dict(coverage=float(weights[use].sum() / weights[mask].sum()),
                    median_deg=_median(error[use], weights[use]),
                    within_15=float(weights[use & (error <= 15)].sum() / weights[mask].sum()))

    return dict(all_rays=region(np.ones(512, bool)), mutual_area=float(weights[mutual].sum()),
                mutual=region(mutual) if mutual.any() else None,
                polar=region(np.abs(rays[:, 2]) >= np.sin(np.pi / 3)),
                seam=region(np.abs(np.arctan2(rays[:, 1], rays[:, 0])) >= 7 * np.pi / 8))


def _fit(source, dest, weights):
    # Weighted orthogonal Procrustes. Forbid reflection, even in a sample.
    u, _, vt = np.linalg.svd((dest * weights[..., None]).swapaxes(-2, -1) @ source)
    correction = np.broadcast_to(np.eye(3), u.shape).copy()
    correction[..., 2, 2] = np.where(np.linalg.det(u @ vt) < 0, -1., 1.)
    return u @ correction @ vt


def estimate_turn(reference, query):
    """Propose a rotation using mutually matched features, with no pose input.

    A good fit is conditional on a static sphere and common optical center.
    This is a diagnostic hypothesis, never evidence of an observed pose.
    """
    ids, mutual = correspondences(reference, query)
    rays = directions().reshape(-1, 3)
    weights = area_weights().ravel()
    dest = rays[ids]
    y, x = np.indices((16, 32)).reshape(2, -1)
    fit = mutual & ((y // 2 + x // 2) % 2 == 0)
    check = mutual & ~fit
    report = dict(status="deferred", observed=False, rotation=None, mutual=int(mutual.sum()),
                  fit=int(fit.sum()), held_out=int(check.sum()))
    if min(fit.sum(), check.sum()) < 8:
        return dict(report, reason="too_few_mutual")
    rng = np.random.default_rng(0)
    choices = np.flatnonzero(fit)
    picks = np.array([rng.choice(choices, 3, replace=False) for _ in range(128)])
    models = _fit(rays[picks], dest[picks], weights[picks])
    similarity = np.einsum("nij,kj,ki->nk", models, rays[fit], dest[fit])
    inliers = similarity >= np.cos(np.deg2rad(12))
    selected = choices[inliers[(inliers @ weights[fit]).argmax()]]
    if len(selected) < 8:
        return dict(report, reason="weak_consensus")
    rot = _fit(rays[selected], dest[selected], weights[selected])
    error = _angles(rays @ rot.T, dest)
    for label, part in [("fit", fit), ("held_out", check)]:
        good = part & (error <= 12.)
        mass = weights[good].sum()
        report[label + "_inliers"] = int(good.sum())
        report[label + "_area"] = float(mass)
        if good.sum() < 8 or mass < .04 or mass < .5 * weights[part].sum():
            return dict(report, reason=label + "_disagreement")
        spread = (rays[good] * weights[good, None]).T @ rays[good] / mass
        if np.linalg.eigvalsh(spread)[0] < .05:
            return dict(report, reason=label + "_coverage")
    return dict(report, status="candidate", rotation=rot.tolist(), reason=None)
