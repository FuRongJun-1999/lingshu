"""Read separate red, green and blue geometric figures in a bounded BGR image."""

import math
from collections import Counter

import numpy as np

from .geometry import clip_box, iou, sample_axis


def _triangle(x, y, u, v, moments):
    """Whiten a filled triangle, then check the recovered model against its pixels."""
    n = len(x)
    # Cholesky factors of the pixel covariance. In whitened coordinates a
    # uniform triangle is equilateral and its three vertices have radius sqrt(8).
    a = math.sqrt(moments["mu20"] / n)
    b = moments["mu11"] / (n * a)
    c = math.sqrt(max(0.0, moments["mu02"] / n - b * b))
    if min(a, c) < 0.9:
        return None
    px = (x - u) / a
    py = (y - v - b * px) / c
    # A rotation by theta rotates the third complex moment by 3 * theta.
    moment = np.mean((px + 1j * py) ** 3)
    strength = float(abs(moment))
    if not 1.2 <= strength <= 3.0:
        return None
    angle = math.atan2(moment.imag, moment.real) / 3
    directions = [
        (math.cos(t), math.sin(t))
        for t in (angle, angle + math.tau / 3, angle - math.tau / 3)
    ]
    vertices = [
        (u + math.sqrt(8) * a * dx, v + math.sqrt(8) * (b * dx + c * dy))
        for dx, dy in directions
    ]

    # Include predicted areas outside the detection rectangle in the union.
    left = min(0, math.floor(min(p[0] for p in vertices)))
    top = min(0, math.floor(min(p[1] for p in vertices)))
    right = max(int(x.max()), math.ceil(max(p[0] for p in vertices)))
    bottom = max(int(y.max()), math.ceil(max(p[1] for p in vertices)))
    rows, cols = np.ogrid[top : bottom + 1, left : right + 1]
    xx = (cols - u) / a
    yy = (rows - v - b * xx) / c
    model = np.ones(yy.shape, bool)
    for dx, dy in directions:
        model &= xx * dx + yy * dy >= -math.sqrt(2)
    intersection = int(model[y - top, x - left].sum())
    overlap = intersection / (n + int(model.sum()) - intersection)
    if overlap < 0.84:
        return None
    return overlap, {
        "third_moment": round(strength, 5),
        "whitened_angle_rad": round(angle, 5),
        "local_vertices": [
            [round(float(x0), 3), round(float(y0), 3)] for x0, y0 in vertices
        ],
    }


def _solid(mask):
    import cv2

    h, w = mask.shape
    m = cv2.moments(mask, binaryImage=True)
    n = int(m["m00"])
    u, v = m["m10"] / n, m["m01"] / n
    inertia = m["mu20"] + m["mu02"]
    trace = inertia / n**2
    anisotropy = math.hypot(m["mu20"] - m["mu02"], 2 * m["mu11"]) / inertia
    evidence = {
        "pixels": n,
        "moment": round(trace, 5),
        "anisotropy": round(anisotropy, 5),
    }
    if (
        anisotropy <= 0.14
        and trace < 0.167
        and max(h, w) < 1.2 * min(h, w)
        and 0.64 <= n / (w * h) <= 0.87
    ):
        # A disk of equal area must explain the actual region, including holes.
        rows, cols = np.ogrid[-1 : h + 1, -1 : w + 1]
        disk = (cols - u) ** 2 + (rows - v) ** 2 <= n / math.pi
        intersection = int((disk[1:-1, 1:-1] & (mask != 0)).sum())
        overlap = intersection / (n + int(disk.sum()) - intersection)
        if overlap >= 0.91:
            return "circle", overlap, evidence
    if trace > 0.168:
        y, x = np.nonzero(mask)
        result = _triangle(x, y, u, v, m)
        if result is not None:
            overlap, extra = result
            return "triangle", overlap, {**evidence, **extra}
    return None


def _guided_disk(gray, margin, mask, x, y):
    """Check a one-pixel fringe against measured light when color edges are coarse."""
    import cv2

    h, w = mask.shape
    if (
        min(h, w) < 8
        or max(h, w) >= 1.2 * min(h, w)
        or not 0.64 <= np.mean(mask) <= 0.87
    ):
        return None
    if x < 3 or y < 3 or x + w + 3 > gray.shape[1] or y + h + 3 > gray.shape[0]:
        return None
    roi = np.s_[y - 3 : y + h + 3, x - 3 : x + w + 3]
    ink = np.pad(mask, 3)
    kernel = np.ones((3, 3), np.uint8)
    core = cv2.erode(ink, kernel)
    ring = cv2.dilate(ink, kernel)
    if core.sum() < 0.45 * ink.sum():
        return None
    light = gray[roi]
    a = float(np.median(light[core > 0]))
    b = float(np.median(light[ring == 0]))
    if abs(a - b) < 24:
        return None
    strength = (cv2.GaussianBlur(light.astype(np.float32), (3, 3), 0.72) - b) / (a - b)
    refined = core | ((strength > 0.5) & (ring > 0) & (margin[roi] >= 12))
    agreement = float((refined & ink).sum() / (refined | ink).sum())
    if agreement < 0.8:
        return None
    u, v, rw, rh = cv2.boundingRect(refined)
    result = _solid(refined[v : v + rh, u : u + rw])
    if result is None or result[0] != "circle":
        return None
    shape, overlap, evidence = result
    evidence.update(
        color_box=[x, y, w, h],
        color_pixels=int(ink.sum()),
        color_overlap=round(agreement, 4),
        light_contrast=a - b,
    )
    return (x + u - 3, y + v - 3, rw, rh), (shape, overlap, evidence)


_ANGLES = np.arange(64) * (math.tau / 64)
_SAMPLES = np.linspace(0.6, 1.4, 23)[:, None]
_X = np.cos(_ANGLES) * _SAMPLES
_Y = np.sin(_ANGLES) * _SAMPLES


def _roundness(gray, margin, mask, x, y):
    """Measure the amplitude of repeated bumps on the original image, not the fitted disk."""
    import cv2

    m = cv2.moments(mask, binaryImage=True)
    n = m["m00"]
    radius = math.sqrt(n / math.pi)
    u = x + m["m10"] / n
    v = y + m["m01"] / n
    cols = np.float32(u + radius * _X)
    rows = np.float32(v + radius * _Y)

    def sample(image):
        return cv2.remap(
            image, cols, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    ink = sample(margin)
    inner = float(np.median(ink[:4]))
    if inner < 56:
        return None
    cx, cy = round(u), round(v)
    if np.median(margin[cy - 1 : cy + 2, cx - 1 : cx + 2]) < 0.45 * inner:
        return None
    color_coverage = np.clip((ink - 0.2 * inner) / (0.6 * inner), 0, 1)
    light = sample(gray)
    outer = np.median(light[-4:], axis=0)
    base = float(np.median(outer))
    delta = float(np.median(light[:4])) - base
    # Use luminance only against a locally uniform surround. Textured backgrounds
    # introduce apparent corners that do not belong to the foreground.
    use_light = abs(delta) >= 32 and np.percentile(
        np.abs(outer - base), 85
    ) <= 0.12 * abs(delta)
    if use_light:
        occupancy = 0.85 * np.clip((light - base) / delta, 0, 1) + 0.15 * color_coverage
    else:
        occupancy = color_coverage
    # Each ray covers 0.6 to 1.4 equivalent radii. Summed occupancy estimates
    # the edge. An n-fold radial ripple with amplitude a has peak slope n*a.
    radii = 0.6 + (0.8 / 22) * occupancy.sum(axis=0)
    amplitudes = 2 * np.abs(np.fft.rfft(radii)) / len(radii)
    weighted = amplitudes[3:10] * np.arange(3, 10)
    peak = int(weighted.argmax())
    return {
        "oval": round(float(amplitudes[2]), 5),
        "harmonic": peak + 3,
        "variation": round(float(weighted[peak]), 5),
        "profile_uses_light": bool(use_light),
    }


def _profile(signal, chroma, channel):
    """Find a repeated vertical pattern, allowing either luminance polarity."""
    profile = np.median(signal, axis=0)
    low, high = np.percentile(profile, [12, 96])
    if high - low < 19:
        return None
    threshold = (low + high) / 2
    pattern = profile >= threshold
    transitions = np.diff(np.pad(pattern.astype(np.int8), 1))
    starts, ends = np.flatnonzero(transitions > 0), np.flatnonzero(transitions < 0)
    if len(starts) < 3:
        return None
    pitch = np.diff((starts + ends) / 2)
    period = float(pitch.mean())
    if (
        not 2.5 <= period <= len(signal) * 0.65
        or np.abs(pitch - period).max() > max(0.9, 0.18 * period)
        or np.ptp(ends - starts) > max(2, 0.35 * period)
    ):
        return None
    start, end = int(starts[0]), int(ends[-1])
    ink = pattern[start:end]
    if not 0.42 <= (end - start) / len(signal) <= 2.6 or not 0.14 <= ink.mean() <= 0.83:
        return None
    agreement = ((signal[:, start:end] >= threshold) == ink).mean(axis=1)
    if np.percentile(agreement, 20) < 0.84:
        return None
    colors = chroma[:, start:end]
    color = float(np.median(colors[:, ink]))
    if color < 48 or color < np.median(colors[:, ~ink]) - 3:
        return None
    evidence = {
        "bars": len(starts),
        "period": round(period, 4),
        "channel": channel,
        "contrast": round(float(high - low), 4),
        "color_margin": round(color, 3),
    }
    return start, end, float(agreement.mean()), evidence


def _extend_bars(gray, chroma, start, end, period):
    """Verify up to two weak bars at either end, stopping at the first unsupported column."""
    pitch = round(period)
    gap = pitch // 2
    additions = []
    if pitch < 4:
        return start, end, additions

    for side in (-1, 1):
        for _ in range(2):
            x = start - pitch if side < 0 else end - 1 + pitch
            if x < gap or x + gap >= gray.shape[1]:
                break
            # At equal distances either side of a line, a linear brightness
            # ramp cancels out. Require the same polarity across the rows.
            color = chroma[:, x]
            contrast = color - (chroma[:, x - gap] + chroma[:, x + gap]) / 2
            light = gray[:, x] - (gray[:, x - gap] + gray[:, x + gap]) / 2
            active = color >= 32
            support = {
                "chroma": float(np.mean(active & (contrast >= 24))),
                "bright": float(np.mean(active & (light >= 15))),
                "dark": float(np.mean(active & (light <= -15))),
            }
            channel = max(support, key=support.get)
            if support[channel] < 0.8:
                break
            additions.append(
                {"x": x, "channel": channel, "support": round(support[channel], 4)}
            )
            if side < 0:
                start = x
            else:
                end = x + 1
    return start, end, additions


def _stripes(chroma, gray, color_name, audit):
    import cv2

    h, w = chroma.shape
    # Close gaps only for proposals. Score every band on the unclosed image.
    width = min(15, 2 * (max(h, w) // 80) + 3)
    mask = np.uint8(cv2.blur(chroma, (1, 3), borderType=cv2.BORDER_CONSTANT) >= 48)
    pad = width // 2
    padded = cv2.copyMakeBorder(mask, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=0)
    joined = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, np.ones((1, width), np.uint8))[
        :, pad:-pad
    ]
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    candidates = stats[1:][stats[1:, 4] >= 36]
    if len(candidates) > 48:
        audit.setdefault("skipped_stripe_channels", []).append(color_name)
        return
    for row in candidates:
        x, y, bw, bh, area = map(int, row)
        if min(bw, bh) < 6 or area < 0.58 * bw * bh or not 0.37 <= bw / bh <= 2.35:
            continue
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue
        left = max(0, x - 2)
        roi = np.s_[y + 1 : y + bh - 1, left : x + bw + 2]
        color, light = chroma[roi], gray[roi]
        for signal, channel in ((color, "chroma"), (light, "bright"), (-light, "dark")):
            fit = _profile(signal, color, channel)
            if fit is not None:
                start, end, support, evidence = fit
                rows = slice(y + 1, y + bh - 1)
                start, end, extra = _extend_bars(
                    gray[rows],
                    chroma[rows],
                    left + start,
                    left + end,
                    evidence["period"],
                )
                if extra:
                    evidence["extra_bars"] = extra
                    evidence["bars"] += len(extra)
                    support = min(support, min(bar["support"] for bar in extra))
                yield (start, y, end - start, bh), support, evidence
                break


def _contained(inner, outer):
    x, y, w, h = inner
    left, top, width, height = outer
    horizontal = max(0, min(x + w, left + width) - max(x, left))
    vertical = max(0, min(y + h, top + height) - max(y, top))
    return horizontal * vertical >= 0.9 * w * h


def refine_single(bgr, original):
    """A local fit can correct one hex prediction only with color and spatial agreement."""
    regions, audit = detect_shape_regions(bgr)
    if (
        len(regions) != 1
        or audit.get("ambiguous_regions")
        or audit.get("skipped_stripe_channels")
    ):
        return original
    region = regions[0]
    if region["label"].split("|")[1] != original["label"].split("|")[1]:
        return original
    ev = region["shape_evidence"]
    if "bars" in ev:
        strong = ev["color_margin"] >= 70 and region["score"] >= 0.9
    else:
        strong = ev["overlap"] >= 0.9 and ev["stable"] >= 0.8
    if not strong:
        return original
    box = original["box"]
    h, w = bgr.shape[:2]
    if region["label"] != original["label"] and iou(region["box"], box) >= 0.65:
        reason = "shape"
    elif box[2] * box[3] >= 0.5 * w * h and _contained(region["box"], box):
        # A broad brightness gradient can occupy the whole foreground mask.
        reason = "large_mask"
    else:
        return original
    ev.update(
        hex_label=original["label"],
        hex_score=original["score"],
        hex_box=box,
        correction=reason,
        analysis_wh=audit["analysis_wh"],
    )
    return region


def _color_grid(bgr, obj):
    """Preserve measured color support in source pixels, including gaps between bars."""
    x, y, w, h = obj["box"]
    samples = bgr[np.ix_(sample_axis(y, h), sample_axis(x, w))].astype(np.int16)
    k = ("blue", "green", "red").index(obj["label"].split("|")[1])
    margin = samples[:, :, k] - np.maximum(
        samples[:, :, (k + 1) % 3], samples[:, :, (k + 2) % 3]
    )
    keep = margin >= 80
    if "bars" in obj["shape_evidence"]:
        # Color subsampling can blur a whole thin line into its neighbor.
        # Only use columns with clear contrast to the gaps in the same box.
        profile = np.median(margin, axis=0)
        keep &= profile >= max(95, np.percentile(profile, 10) + 48)
    # The least significant bit is the leftmost sample. At most 25 bits per row.
    bits = keep @ (1 << np.arange(margin.shape[1]))
    return {"box": obj["box"][:], "rows": bits.tolist()}


def detect_shape_regions(bgr):
    """Return observations plus a bounded frame audit. Input is an OpenCV BGR byte image."""
    import cv2

    if (
        not isinstance(bgr, np.ndarray)
        or bgr.dtype != np.uint8
        or bgr.ndim != 3
        or bgr.shape[2] != 3
        or not bgr.size
    ):
        raise ValueError("多图形模式需要非空的 uint8 BGR 图像")
    h, w = bgr.shape[:2]
    scale = min(1.0, 384 / max(h, w))
    ih, iw = max(1, round(h * scale)), max(1, round(w * scale))
    frame = (
        cv2.resize(bgr, (iw, ih), interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    )
    planes = frame.astype(np.int16)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.int16)
    observations = []
    rejected = Counter()
    audit = {"analysis_wh": [iw, ih], "solid_rejections": rejected}

    def add(label, box, score, evidence):
        x, y, bw, bh = box
        source = clip_box((x * w / iw, y * h / ih, bw * w / iw, bh * h / ih), w, h)
        observations.append(
            {
                "label": label,
                "box": source,
                "score": round(score, 4),
                "shape_evidence": {**evidence, "analysis_box": list(box)},
            }
        )

    for k, color in enumerate(("blue", "green", "red")):
        margin = planes[:, :, k] - np.maximum(
            planes[:, :, (k + 1) % 3], planes[:, :, (k + 2) % 3]
        )
        if margin.max() < 48:
            continue
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            np.uint8(margin >= 56), connectivity=8
        )
        candidates = np.flatnonzero(stats[1:, 4] >= 6) + 1
        if len(candidates) > 96:
            return [], dict(audit, reason="clutter")
        for index in candidates:
            x, y, bw, bh, area = map(int, stats[index])
            if not x or not y or x + bw >= iw or y + bh >= ih:
                rejected["border"] += 1
                continue
            if min(bw, bh) < 5:
                rejected["small"] += 1
                continue
            roi = np.s_[y : y + bh, x : x + bw]
            mask = np.uint8(labels[roi] == index)
            stable = int(np.count_nonzero((margin[roi] >= 95) & (mask > 0))) / area
            if stable < 0.68:
                rejected["weak_color"] += 1
                continue
            fit = _solid(mask)
            box = (x, y, bw, bh)
            if fit is None:
                guided = _guided_disk(gray, margin, mask, x, y)
                if guided is None:
                    rejected["unexplained_contour"] += 1
                    continue
                box, fit = guided
            shape, overlap, evidence = fit
            if shape == "circle":
                stats_disk = _roundness(gray, margin, mask, x, y)
                if stats_disk is None:
                    rejected["weak_center"] += 1
                    continue
                if stats_disk["oval"] > 0.05 or stats_disk["variation"] > 0.16:
                    rejected["angular_variation"] += 1
                    examples = audit.setdefault("rejected_disks", [])
                    if len(examples) < 4:
                        examples.append(
                            dict(stats_disk, color=color, analysis_box=list(box))
                        )
                    continue
                evidence.update(stats_disk)
            evidence.update(stable=round(stable, 4), overlap=round(overlap, 4))
            add(shape + "|" + color, box, overlap * stable, evidence)
        for box, support, evidence in _stripes(margin, gray, color, audit):
            add("stripe|" + color, box, support, evidence)

    if len(observations) > 12:
        return [], dict(audit, reason="too_many_regions")
    # Interleaved colors or competing interpretations of one patch are ambiguous.
    ambiguous, nested = set(), set()
    for i, obj in enumerate(observations):
        for j in range(i):
            if iou(obj["box"], observations[j]["box"]) >= 0.5:
                ambiguous.update((i, j))
            elif (
                "bars" in obj["shape_evidence"]
                and "bars" in observations[j]["shape_evidence"]
            ):
                # A contrasting background seen through a larger pattern can
                # create a small second set of bars in the gaps.
                if _contained(obj["box"], observations[j]["box"]):
                    nested.add(i)
                elif _contained(observations[j]["box"], obj["box"]):
                    nested.add(j)
    if nested:
        audit["nested_stripes"] = len(nested)
    if ambiguous:
        audit["ambiguous_regions"] = len(ambiguous)
    accepted = [
        obj
        for i, obj in enumerate(observations)
        if i not in ambiguous and i not in nested
    ]
    accepted.sort(key=lambda o: (o["box"][1], o["box"][0], o["label"]))
    for obj in accepted:
        obj["shape_evidence"]["color_grid"] = _color_grid(bgr, obj)
    return accepted, audit
