"""Pixel evidence for the calibrated marker plane. No simulator or track state."""

import numpy as np

from lingshu.vision.mask_geometry import analyze_binary_components


WIDTH, HEIGHT = 192, 144
COLORS = {"body": (63, 190, 148), "target": (248, 173, 69)}
BODY_SIZE = 4
TARGET_SIZE = 10
RING_WIDTH = 2
BACKGROUND = (28, 38, 45)
RGB_ERROR = 12
CHROMA_RMS_LIMIT = 10
GAIN_RANGE = (0.65, 1.35)
YCC = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])


def _gain_bounds(rgb, background, color):
    """Values of g compatible with clip(background + g * (color - BACKGROUND))."""
    contrast = np.subtract(color, BACKGROUND)
    offset = rgb.astype(np.int16) - background
    lower = (offset - RGB_ERROR) / contrast
    upper = (offset + RGB_ERROR) / contrast
    # Saturation does not bound the underlying intensity on that side.
    upper[rgb >= 255 - RGB_ERROR] = np.inf
    return np.maximum(GAIN_RANGE[0], lower.max(axis=1)), np.minimum(GAIN_RANGE[1], upper.min(axis=1))


def _bright_rings(bright):
    """Find complete square rims, even when the visible body touches the rim."""
    size, width = TARGET_SIZE, RING_WIDTH
    sums = np.pad(bright.astype(np.int32), ((1, 0), (1, 0)))
    sums = sums.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)

    def windows(n):
        return sums[n:, n:] - sums[:-n, n:] - sums[n:, :-n] + sums[:-n, :-n]

    inner = size - 2 * width
    rim = windows(size) - windows(inner)[width:-width, width:-width]
    ys, xs = np.nonzero(rim == size ** 2 - inner ** 2)
    rings = np.zeros_like(bright)
    # Match the connected-component report budget.
    if len(xs) > 128:
        return None
    for y, x in zip(ys, xs):
        patch = rings[y:y + size, x:x + size]
        if patch.any():
            return None
        patch[:] = True
        patch[width:-width, width:-width] = False
    return rings


def _sample_chroma420(expected, ys, xs):
    """2x2 chroma averages followed by centred bilinear upsampling at the observed pixels."""
    low = (expected[::2, ::2] + expected[::2, 1::2] + expected[1::2, ::2] + expected[1::2, 1::2]) / 4
    y, x = ys // 2, xs // 2
    ny = np.clip(y + 2 * (ys % 2) - 1, 0, low.shape[0] - 1)
    nx = np.clip(x + 2 * (xs % 2) - 1, 0, low.shape[1] - 1)
    return (9 * low[y, x] + 3 * low[y, nx] + 3 * low[ny, x] + low[ny, nx]) / 16


def _border_chroma(image, background, bright, field, ys, xs, factor):
    """Check colour spread on neighbouring dark pixels excluded from the fit."""
    y = np.clip((ys[:, None] + [-1, 0, 1, 0]).ravel(), 0, HEIGHT - 1)
    x = np.clip((xs[:, None] + [0, -1, 0, 1]).ravel(), 0, WIDTH - 1)
    valid = ~bright[y, x]
    indices = np.unique(y[valid] * WIDTH + x[valid])
    if len(indices) < 4:
        return None
    y, x = np.divmod(indices, WIDTH)
    other = field.copy()
    other[ys, xs] = 0
    baseline = _sample_chroma420(other, y, x)
    spread = _sample_chroma420(field, y, x) - baseline
    observed = (image[y, x] - background) @ YCC[1:].T - baseline
    error = observed - factor * spread
    energy = float(np.sum(observed ** 2))
    if energy <= 0 or np.mean(error ** 2) > RGB_ERROR ** 2:
        return None
    ratio = float(np.sum(error ** 2) / energy)
    return ratio if ratio < 0.75 else None


def _check_contrast(image, masks, background):
    """Fit a single exposure to the visible pixels. Geometry is fixed before this fit."""
    bright = masks["body"] | masks["target"]
    ys, xs = np.nonzero(bright)
    if not len(xs):
        return {"method": "empty"}
    rgb = image[ys, xs]
    colors = np.where(masks["body"][ys, xs, None], COLORS["body"], COLORS["target"])
    lo, hi = _gain_bounds(rgb, background, colors)
    if lo.max() <= hi.min():
        return {"method": "rgb", "gain_range": [float(lo.max()), float(hi.min())]}

    # JFIF keeps full-resolution luma. Predict the two common chroma
    # sampling patterns from the visible template, without filling any gaps.
    measured = (rgb - background) @ YCC.T
    template = (colors - BACKGROUND) @ YCC.T
    gain = float(np.median(measured[:, 0] / template[:, 0]))
    if not GAIN_RANGE[0] <= gain <= GAIN_RANGE[1]:
        return None
    expected = gain * template
    groups = {name: mask[ys, xs] for name, mask in masks.items() if mask.any()}

    def worst_rms(delta):
        # Target pixels must not dilute a poor fit on the much smaller body.
        return max(float(np.sqrt(np.mean(delta[group] ** 2))) for group in groups.values())

    # A sharp edge can have isolated compression errors. Bound both the
    # peak relative to the foreground contrast and the typical error.
    dy = np.abs(measured[:, 0] - expected[:, 0])
    luma_rms = worst_rms(dy)
    if luma_rms > RGB_ERROR or np.any(dy > np.minimum(3 * RGB_ERROR, expected[:, 0] / 4)):
        return None

    field = np.zeros((HEIGHT, WIDTH, 2))
    field[ys, xs] = expected[:, 1:]
    for method, predicted, limit in (
        ("444", expected[:, 1:], RGB_ERROR),
        ("420", _sample_chroma420(field, ys, xs), 2 * RGB_ERROR),
    ):
        delta = measured[:, 1:] - predicted
        attenuation = {}
        if method == "420":
            for label, group in groups.items():
                if (np.max(np.abs(delta[group])) <= limit
                        and np.mean(delta[group] ** 2) <= CHROMA_RMS_LIMIT ** 2):
                    continue
                # Quantization may attenuate chroma on small markers. Only fit
                # this loss if independent neighbouring pixels also support
                # the predicted chroma spread.
                signal, observed = predicted[group], measured[group, 1:]
                energy = float((signal * signal).sum())
                if energy <= 0:
                    return None
                factor = float(np.clip((signal * observed).sum() / energy, 0.5, 1.0))
                ratio = _border_chroma(image, background, bright, field, ys[group], xs[group], factor)
                if ratio is None:
                    return None
                delta[group] = observed - factor * signal
                attenuation[label] = {"factor": factor, "outside_error_ratio": ratio}
        peak = float(np.max(np.abs(delta)))
        if peak > limit:
            continue
        rms = worst_rms(delta)
        if rms <= CHROMA_RMS_LIMIT:
            return {
                "method": method, "gain": gain, "luma_max": float(dy.max()),
                "luma_rms": luma_rms, "chroma_max": peak, "chroma_rms": rms,
                "attenuation": attenuation,
            }
    return None


def _marker_masks(image, photometry, evidence):
    if photometry == "exact":
        return {
            label: (image[:, :, 0] == r) & (image[:, :, 1] == g) & (image[:, :, 2] == b)
            for label, (r, g, b) in COLORS.items()
        }
    if photometry != "bounded":
        raise ValueError("photometry must be exact or bounded")

    # Calibrated uniform surround. Infer its colour from the current frame alone.
    border = np.concatenate((image[0], image[-1], image[1:-1, 0], image[1:-1, -1]))
    background = np.median(border, axis=0)
    support = float(np.mean(np.all(np.abs(border - background) <= RGB_ERROR, axis=1)))
    evidence.update(background_rgb=background.tolist(), border_support=round(support, 5))
    if support < 0.9 or np.max(np.abs(background - BACKGROUND)) > 32:
        evidence["reason"] = "uncalibrated_border"
        return {}
    # A full-strength body is 111 luma levels above the surround.
    bright = image @ YCC[0] - background @ YCC[0] >= 55
    target = _bright_rings(bright)
    if target is None:
        evidence["reason"] = "ambiguous_rings"
        return {}
    masks = {"body": bright & ~target, "target": target}
    fit = _check_contrast(image, masks, background)
    if fit is None:
        evidence["reason"] = "inconsistent_contrast"
        return {}
    evidence["contrast"] = fit
    return masks


def _body_placements(body, target, detections):
    """Possible locations only. Every missing pixel must lie under a verified ring."""
    ys, xs = np.nonzero(body)
    allowed = body.copy()
    for obj in detections:
        if obj["label"] == "target":
            x, y, w, h = obj["box"]
            allowed[y:y + h, x:x + w] |= target[y:y + h, x:x + w]
    size = BODY_SIZE
    boxes = []
    for y in range(max(1, int(ys.max()) - size + 1), min(HEIGHT - size, int(ys.min()) + 1)):
        for x in range(max(1, int(xs.max()) - size + 1), min(WIDTH - size, int(xs.min()) + 1)):
            if allowed[y:y + size, x:x + size].all():
                boxes.append([x, y, size, size])
    return boxes


def read_markers(image, *, photometry="exact"):
    """Return complete detections and a separate account of partial or rejected evidence."""
    if not isinstance(image, np.ndarray) or image.shape != (HEIGHT, WIDTH, 3) or image.dtype != np.uint8:
        raise ValueError("expected a calibrated 192x144 RGB uint8 frame")
    evidence = {"photometry": photometry, "rejected_shapes": 0}
    masks = _marker_masks(image, photometry, evidence)
    if not masks:
        evidence["body_status"] = "unobserved"
        return [], evidence

    detections = []
    for label, mask in masks.items():
        rows = np.flatnonzero(mask.any(axis=1))
        if not rows.size:
            continue
        cols = np.flatnonzero(mask.any(axis=0))
        left, top = int(cols[0]), int(rows[0])
        crop = mask[top:rows[-1] + 1, left:cols[-1] + 1]
        regions = analyze_binary_components(crop.tolist())["components"]
        size = BODY_SIZE if label == "body" else TARGET_SIZE
        area = size ** 2 if label == "body" else size ** 2 - (size - 2 * RING_WIDTH) ** 2
        for region in regions:
            x, y, right, bottom = region["bbox"]
            if region["area"] != area or right - x != size or bottom - y != size:
                continue
            x, y = x + left, y + top
            if not (0 < x and x + size < WIDTH and 0 < y and y + size < HEIGHT):
                continue
            pixels = mask[y:y + size, x:x + size]
            # Area and extent alone accept a broken ring with pixels moved
            # inside. The body may occupy the hole, but target pixels may not.
            if label == "target" and pixels[RING_WIDTH:-RING_WIDTH, RING_WIDTH:-RING_WIDTH].any():
                evidence["rejected_shapes"] += 1
                continue
            box = [x, y, size, size]
            detections.append({"label": label, "box": box})

    count = int(np.count_nonzero(masks["body"]))
    evidence["body_pixels"] = count
    if not count:
        status = "unobserved"
    elif count > BODY_SIZE ** 2:
        status = "ambiguous"
    elif any(obj["label"] == "body" for obj in detections):
        status = "observed"
    elif count < BODY_SIZE ** 2:
        status = "partial"
        evidence["possible_body_boxes"] = _body_placements(masks["body"], masks["target"], detections)
    else:
        status = "unverified"
    evidence["body_status"] = status
    return detections, evidence
