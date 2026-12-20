"""Offline, two-frame correspondence proposals for perspective images.

A homography describes a background, not camera motion or a new observation.
Use the held-out check before resampling. Check each target again locally.
All output pixel coordinates are zero-based indices in the original images.
"""
from __future__ import annotations

import numpy as np

from . import features, two_view


# Distances are measured in the working images, including the HOG footprint.
_MAX_SIDE = 640
_MARGIN = 9  # 16x16 HOG plus gradients
_TOL = 2.0


def _size(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("expected a uint8 image")
    if image.ndim != 2 and not (image.ndim == 3 and image.shape[2] == 3):
        raise ValueError("expected grayscale or RGB")
    h, w = image.shape[:2]
    if min(h, w) < 48 or max(h, w) > 8192 or w * h > 20_000_000:
        raise ValueError("unsupported image size")
    return w, h


def _gray(image, size):
    if image.shape[:2] != size[::-1]:
        from PIL import Image
        image = np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BOX))
    return features.to_gray(image)


def _box(box, size):
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or any(type(v) not in (int, float) for v in box)):
        raise ValueError("each region must be [x, y, width, height]")
    x, y, w, h = box
    if not (0 < w <= size[0] and 0 < h <= size[1]
            and 0 <= x < x + w <= size[0] and 0 <= y < y + h <= size[1]):
        raise ValueError("region must be nonempty and within the reference image")
    return [x, y, w, h]


def _inside(points, bounds, pad=0):
    lo, hi = bounds
    return ((points >= lo - pad) & (points < hi + pad)).all(axis=1)


def _points(gray):
    pts = features.detect_corners(gray, max_n=500, border=_MARGIN)
    return pts, features.describe(gray, pts, kind="hog")


def _pairs(left, right):
    p, a = left
    q, b = right
    if min(len(a), len(b)) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    m = features.match_descriptors(a, b)
    i, j = m["idx1"], m["idx2"]
    # A repeated patch must not pass just because argmin broke a tie.
    sim = a @ b.T
    best = sim[i, j]
    sim[i, j] = -np.inf
    second = np.maximum(sim[i].max(axis=1), sim[:, j].max(axis=0))
    keep = (best > second + 1e-6) & (best > 0)
    return p[i[keep]], q[j[keep]]


def _project(points, matrix):
    return (points @ matrix[:2, :2].T + matrix[:2, 2]) / (
        points @ matrix[2, :2] + matrix[2, 2])[..., None]


def _spans_frame(points, size):
    # Require spread in two dimensions, not just a long line of matches.
    if len(points) < 8:
        return False
    rel = points / size
    eig = np.linalg.eigvalsh(np.cov(rel.T))
    return bool(eig[0] >= 0.008 and np.all(np.ptp(rel, axis=0) >= 0.3))


def _stable(matrix, size):
    if matrix is None or not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-10:
        return False
    m = matrix / matrix[2, 2]
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * (np.array(size) - 1)
    denom = corners @ m[2, :2] + 1
    # Positive, bounded local area scale over the whole frame. In particular
    # no mirror, pole or almost collapsed projection inside the valid domain.
    if denom.min() < 0.05:
        return False
    scale = np.linalg.det(m) / denom**3
    return bool(scale.min() >= 0.05 and scale.max() <= 20)


def _estimate(p, q, size, regions, metrics):
    bg = np.ones(len(p), dtype=bool)
    for bounds in regions:
        bg &= ~_inside(p, bounds, _MARGIN)
    tile = max(size) / 8
    fit = ((np.floor(p / tile).sum(axis=1) % 2) == 0) & bg
    test = bg & ~fit
    metrics.update(fit=int(fit.sum()), held_out=int(test.sum()))
    if min(fit.sum(), test.sum()) < 8:
        return None, "too_few_matches"
    model = two_view._homography_ransac(p[fit], q[fit], threshold_px=_TOL, iters=200)
    h = model["H"]
    if not _stable(h, size):
        return None, "unstable_transform"
    h = h / h[2, 2]
    error = np.linalg.norm(_project(p, h) - q, axis=1)
    for name, subset, fraction in [("fit", fit, .4), ("held_out", test, .5)]:
        good = subset & (error <= _TOL)
        metrics[name + "_inliers"] = int(good.sum())
        metrics[name + "_median_px"] = float(np.median(error[subset]))
        if good.sum() < fraction * subset.sum():
            return None, name + "_disagreement"
        if not (_spans_frame(p[good], size) and _spans_frame(q[good], size)):
            return None, name + "_coverage"
    return h, None


def _resample(current, h):
    """Pull the second frame onto the first. Padding never counts as evidence."""
    height, width = current.shape
    grid = np.indices(current.shape)[::-1].transpose(1, 2, 0)
    xy = _project(grid, h)
    valid = ((xy >= -1e-8) & (xy <= [width - 1 + 1e-8, height - 1 + 1e-8])).all(axis=-1)
    xy = np.clip(xy, 0, [width - 1, height - 1])
    x, y = xy.astype(np.intp).transpose(2, 0, 1)
    a, b = xy[:, :, 0] - x, xy[:, :, 1] - y
    x1, y1 = np.minimum(x + 1, width - 1), np.minimum(y + 1, height - 1)
    top = (1 - a) * current[y, x] + a * current[y, x1]
    bottom = (1 - a) * current[y1, x] + a * current[y1, x1]
    return (1 - b) * top + b * bottom, valid


def _supported(points, valid):
    # All pixels in the gradient footprint must come from the second view.
    x, y = points.astype(np.intp).T
    margin = _MARGIN
    integral = np.pad((~valid).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    left, right = x - margin, x + margin + 1
    top, bottom = y - margin, y + margin + 1
    return (integral[bottom, right] - integral[top, right]
            - integral[bottom, left] + integral[top, left]) == 0


def _check_region(bounds, ref, aligned, valid, p, q, good):
    # Check measured intensities independently of the fit and of match counts.
    lo, hi = bounds
    start, end = np.ceil([lo, hi]).astype(int)
    crop = np.s_[start[1]:end[1], start[0]:end[0]]
    domain = valid[crop]
    coverage = float(domain.mean()) if domain.size else 0.
    result = dict(status="deferred", coverage=coverage, correlation=None)
    if min(domain.shape) < 2 * _MARGIN:
        return dict(result, reason="too_small")
    if coverage < .8:
        return dict(result, reason="out_of_view")
    a, b = ref[crop][domain], aligned[crop][domain]
    if min(a.std(), b.std()) < 4.:
        return dict(result, reason="low_texture")
    corr = float(np.corrcoef(a, b)[0, 1])
    local = _inside(p, bounds, -_MARGIN)
    hits = p[local & good & _inside(q, bounds, -_MARGIN)]
    result.update(correlation=corr, matches=int(local.sum()), inliers=len(hits))
    if corr < .7:
        return dict(result, status="conflict", reason="appearance_disagreement")
    if len(hits) < 3 or len(hits) < .6 * local.sum():
        return dict(result, reason="weak_correspondence")
    if (np.ptp(hits, axis=0) < .2 * (hi - lo)).any():
        return dict(result, reason="local_coverage")
    return dict(result, status="supported", reason=None)


def match_views(reference, current, *, regions=()):
    """Assess two equal-size grayscale or RGB uint8 perspective frames.

    regions contains half-open reference [x, y, width, height] boxes. Exclude
    each from homography fitting and validation, then check it separately.
    A supported region is consistent with the background transform. This
    cannot establish identity, metric depth, or whether the camera rotated.
    No inferred or missing observation may be submitted as a new measurement.
    """
    original = _size(reference)
    if original != _size(current):
        raise ValueError("image sizes differ")
    if not isinstance(regions, (list, tuple)) or len(regions) > 64:
        raise ValueError("expected a sequence of at most 64 regions")
    boxes = [_box(box, original) for box in regions]
    factor = min(1., _MAX_SIDE / max(original))
    size = tuple(round(v * factor) for v in original)
    if min(size) < 48:
        raise ValueError("unsupported aspect ratio")
    scale = np.array(size) / original
    bounds = [(np.array([x, y]) * scale - .5,
               np.array([x + w, y + h]) * scale - .5) for x, y, w, h in boxes]
    ref = _gray(reference, size)
    cur = _gray(current, size)
    left = _points(ref)
    p, q = _pairs(left, _points(cur))
    metrics = dict(initial_matches=len(p))
    report = dict(schema="lingshu.cross-view/1", status="deferred", observed=False,
                  image_size=list(original), working_size=list(size), metrics=metrics,
                  transform=None, pairs=[], regions=[
                      dict(box=box, status="deferred", reason="no_alignment") for box in boxes])
    h, reason = _estimate(p, q, size, bounds, metrics)
    if h is None:
        return dict(report, reason=reason)
    aligned, valid = _resample(cur, h)
    metrics["overlap"] = float(valid.mean())
    if metrics["overlap"] < .35:
        return dict(report, reason="little_overlap")
    p, q = _pairs(left, _points(aligned))
    use = _supported(p, valid) & _supported(q, valid)
    p, q = p[use], q[use]
    good = np.linalg.norm(p - q, axis=1) <= _TOL
    metrics.update(rematched=len(p), consistent=int(good.sum()))
    bg = good.copy()
    for limits in bounds:
        bg &= ~(_inside(p, limits, _MARGIN) | _inside(q, limits, _MARGIN))
    if not _spans_frame(p[bg], size):
        return dict(report, reason="weak_rematch")
    keep = good.copy()
    checks = []
    for box, limits in zip(boxes, bounds):
        check = _check_region(limits, ref, aligned, valid, p, q, good)
        checks.append(dict(check, box=box))
        if check["status"] != "supported":
            keep &= ~(_inside(p, limits, _MARGIN) | _inside(q, limits, _MARGIN))

    # Index zero denotes the first pixel center, *not* the top left corner.
    s = np.diag([*scale, 1.])
    s[:2, 2] = (scale - 1.) / 2
    native = np.linalg.inv(s) @ h @ s
    source = (p[keep] + .5) / scale - .5
    target = (_project(q[keep], h) + .5) / scale - .5
    return dict(report, status="candidate", reason=None, transform=native.tolist(),
                pairs=np.column_stack([source, target]).tolist(), regions=checks)


def match_rectified(left, right, *, max_disparity, ranked=False):
    """Propose sparse points for a known, horizontally rectified stereo rig.

    Specify an upper search limit for x_left - x_right in original pixels.
    This positive-disparity mode has no homography, range or pose output.
    Left/right order, synchronization and calibration are caller prerequisites.
    With ranked=True, prioritize locally stable matches within this pair.
    No subset is guaranteed to have the coverage of the full set.
    """
    from . import _rectified

    if type(ranked) is not bool:
        raise ValueError("ranked must be a boolean")
    original = _size(left)
    if original != _size(right):
        raise ValueError("image sizes differ")
    if type(max_disparity) is not int or not 1 <= max_disparity < original[0]:
        raise ValueError("max_disparity must be a positive integer below the image width")
    size = tuple(round(v * min(1., 1024 / max(original))) for v in original)
    if min(size) < 48:
        raise ValueError("unsupported aspect ratio")
    scale = np.array(size) / original
    limit = max_disparity * size[0] // original[0]
    if not 8 <= limit <= 256:
        raise ValueError("expected 8 to 256 disparity steps at working resolution")
    first, second = _gray(left, size), _gray(right, size)
    p, q, metrics = _rectified.match(first, second, limit)
    report = dict(schema="lingshu.rectified-pairs/1", status="deferred", observed=False,
                  image_size=list(original), working_size=list(size), metrics=metrics,
                  max_disparity=max_disparity, pairs=[])
    if p is None:
        reason = "uncertain_rows" if metrics["row_votes"] < 12 else "row_disagreement"
        return dict(report, reason=reason)
    if len(p) < 12:
        return dict(report, reason="too_few_consistent")
    if not _spans_frame(p, size) or not _spans_frame(q, size):
        return dict(report, reason="limited_coverage")
    if ranked:
        order = _rectified.rank_order(first, second, p, q)
        p, q = p[order], q[order]
    source, target = [(points + .5) / scale - .5 for points in (p, q)]
    return dict(report, status="candidate", reason=None, pairs=np.column_stack([source, target]).tolist())


def main(argv=None):
    """Read two local images; emit one strict JSON document, without side effects."""
    import argparse
    import json
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("current")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--roi", action="append", nargs=4, type=float,
                      metavar=("X", "Y", "W", "H"), default=[])
    mode.add_argument("--rectified", type=int, metavar="MAX_DISPARITY",
                      help="horizontal rectified stereo only, with a positive pixel search bound")
    parser.add_argument("--pairs", action="store_true", help="include native [x1,y1,x2,y2] proposals")
    parser.add_argument("--ranked", action="store_true",
                        help="prioritize locally stable matches with --rectified and --pairs")
    args = parser.parse_args(argv)
    if args.ranked and (args.rectified is None or not args.pairs):
        parser.error("--ranked requires --rectified and --pairs")

    def read(path):
        with Image.open(path) as image:
            if max(image.size) > 8192 or image.width * image.height > 20_000_000:
                raise ValueError("image too large")
            if image.mode not in ("L", "RGB"):
                raise ValueError("expected an L or RGB image")
            return np.array(image)

    try:
        ref, cur = read(args.reference), read(args.current)
        if args.rectified is None:
            result = match_views(ref, cur, regions=args.roi)
        else:
            result = match_rectified(ref, cur, max_disparity=args.rectified, ranked=args.ranked)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        print(json.dumps(dict(status="error", reason=str(exc)), ensure_ascii=False))
        return 2
    result["pair_count"] = len(result["pairs"])
    if not args.pairs:
        del result["pairs"]
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
