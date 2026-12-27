"""Optional, read-only measurements on synchronized, registered optical-axis depth.

The caller supplies Z in metres on the RGB pixel grid. Never infer units or
alignment from the values, and never treat a box as an instance mask.
"""

from bisect import bisect_left
from numbers import Integral

import numpy as np

from .geometry import sample_axis

_MAX_BOXES = 128


def _axis(start, length):
    axis = sample_axis(start, length)
    return axis, (2 * (axis - start) + 1) / length - 1


def _measure(depth_m, boxes, i, obj):
    x, y, w, h = boxes[i]
    xs, u = _axis(x, w)
    ys, v = _axis(y, h)
    stats = {"box": [x, y, w, h], "sampled": len(xs) * len(ys)}
    foreground = np.ones((len(ys), len(xs)), dtype=bool)
    evidence = obj.get("shape_evidence", {})
    if not isinstance(evidence, dict) or (
        "color_grid" in evidence and evidence["color_grid"] is None
    ):
        raise ValueError("需要可核对的图形证据")
    grid = evidence.get("color_grid")
    if grid is not None:
        rows = grid.get("rows") if isinstance(grid, dict) else None
        if (
            not isinstance(rows, list)
            or len(rows) != len(ys)
            or grid.get("box") != stats["box"]
            or any(
                type(bits) is not int or not 0 <= bits < 1 << len(xs) for bits in rows
            )
        ):
            raise ValueError("颜色采样与原图目标框不符")
        foreground = (np.asarray(rows)[:, None] & (1 << np.arange(len(xs)))) != 0
        stats["color_samples"] = int(foreground.sum())
        if stats["color_samples"] < max(24, 0.08 * foreground.size):
            return dict(stats, reason="insufficient_color")
    elif "bars" in evidence or str(obj.get("label", "")).startswith("stripe|"):
        # With only pitch and bar count the gaps cannot be reconstructed.
        return dict(stats, reason="missing_color_grid")
    # Samples are sorted on each axis. A half-open rectangle covers exactly
    # one contiguous slice of each, including when it lies between samples.
    free = foreground.copy()
    x_coords, y_coords = xs.tolist(), ys.tolist()
    for j, (left, top, width, height) in enumerate(boxes):
        if (
            i == j
            or left >= x + w
            or top >= y + h
            or left + width <= x
            or top + height <= y
        ):
            continue
        x0, x1 = bisect_left(x_coords, left), bisect_left(x_coords, left + width)
        y0, y1 = bisect_left(y_coords, top), bisect_left(y_coords, top + height)
        free[y0:y1, x0:x1] = False
        # In crowded frames the remaining boxes cannot restore a sample.
        # Check periodically to avoid a full reduction per intersection.
        if (j + 1) % 8 == 0 and not free.any():
            return dict(stats, exclusive=0, valid=0, reason="insufficient_exclusive_pixels")
    pixels = depth_m[ys[:, None], xs].astype(np.float64, copy=False)
    finite_positive = np.isfinite(pixels) & (pixels > 0)
    valid = free & finite_positive
    n, available = int(np.count_nonzero(valid)), int(np.count_nonzero(free))
    stats.update(exclusive=available, valid=n)

    if available < max(24, 0.08 * free.size):
        return dict(stats, reason="insufficient_exclusive_pixels")
    if n < max(24, 0.08 * free.size, 0.4 * available):
        return dict(stats, reason="missing_depth")

    distance_sq = v[:, None] ** 2 + u**2
    weights = (1 - 0.48 * distance_sq[valid]) ** 2
    values = pixels[valid]
    order = values.argsort()
    mass = weights[order].cumsum()
    z = float(values[order[mass.searchsorted(mass[-1] / 2)]])

    # A tight depth layer must explain most of the weighted support, with
    # actual measurements on both image axes and away from the outer rim.
    tolerance = max(0.020, z * 0.04)
    errors = np.abs(values - z)
    close = errors <= tolerance
    share = float(weights[close].sum() / mass[-1])
    stats.update(
        support=int(np.count_nonzero(close)),
        weight_share=round(min(1.0, share), 6),
        tolerance_m=tolerance,
    )
    if stats["support"] < 16 or share < 0.56:
        return dict(stats, reason="mixed_depth")
    rows, cols = np.nonzero(valid)
    x_span = (int(np.ptp(xs[cols[close]])) + 1) / w
    y_span = (int(np.ptp(ys[rows[close]])) + 1) / h
    stats.update(span_xy=[round(x_span, 6), round(y_span, 6)])
    if min(x_span, y_span) < 0.2 or np.min(distance_sq[valid][close]) > 0.64:
        return dict(stats, reason="limited_extent")
    # A loose box can leave only the background in the exclusive part. Use
    # the central 60% of each side (including shared pixels) only as a veto.
    core = (np.abs(v[:, None]) <= 0.6) & (np.abs(u) <= 0.6)
    local = pixels[core & foreground & finite_positive]
    stats["center_valid"] = int(local.size)
    if local.size < 8:
        return dict(stats, reason="missing_center")
    local.sort()
    lo, hi = local[(len(local) - 1) // 2], local[len(local) // 2]
    center = float(lo + (hi - lo) / 2)
    stats.update(center_median_m=center, center_delta_m=abs(center - z))
    if abs(center - z) > tolerance:
        return dict(stats, reason="center_conflict")
    mad = float(np.median(errors[close]))
    # This comparison margin describes local scatter. It is not a confidence interval.
    margin = max(0.010, 0.012 * z, 1.5 * mad)
    return dict(stats, reason="supported", z_m=z, mad_m=mad, margin_m=margin)


def measure_surfaces(depth_m, boxes, width, height):
    """Measure visible surface Z for each in-frame, integer, half-open xywh box."""
    if len(boxes) > _MAX_BOXES:
        raise ValueError(f"深度核对每帧最多支持 {_MAX_BOXES} 个框")
    return measure_observations(depth_m, [{"box": box} for box in boxes], width, height)


def measure_observations(depth_m, objects, width, height):
    """Use foreground samples where an observation supplies a registered color grid."""
    if (
        any(
            isinstance(v, bool) or not isinstance(v, Integral) or v < 1
            for v in (width, height)
        )
        or not isinstance(depth_m, np.ndarray)
        or isinstance(depth_m, np.ma.MaskedArray)
        or depth_m.shape != (height, width)
        or depth_m.dtype.kind != "f"
        or depth_m.dtype.itemsize not in (4, 8)
    ):
        raise ValueError("深度图须为同帧同尺寸的单通道 float32/64 前向深度，单位为米")
    if len(objects) > _MAX_BOXES:
        raise ValueError(f"深度核对每帧最多支持 {_MAX_BOXES} 个框")
    depth_m = np.asarray(depth_m)
    checked = []
    for obj in objects:
        box = obj["box"]
        if (
            not isinstance(box, (list, tuple))
            or len(box) != 4
            or any(isinstance(v, bool) or not isinstance(v, Integral) for v in box)
        ):
            raise ValueError("深度核对需要整数像素框")
        x, y, w, h = map(int, box)
        if min(x, y) < 0 or min(w, h) < 1 or x + w > width or y + h > height:
            raise ValueError("深度核对的目标框必须位于画面内")
        checked.append((x, y, w, h))
    return [_measure(depth_m, checked, i, obj) for i, obj in enumerate(objects)]


def _order(a, b, left, right):
    if "z_m" not in left or "z_m" not in right:
        return {"reason": "unsupported_surface"}
    gap = right["z_m"] - left["z_m"]
    threshold = left["margin_m"] + right["margin_m"]
    details = {"gap_m": abs(gap), "threshold_m": threshold}
    if abs(gap) <= threshold:
        return dict(details, reason="overlapping_margins")
    return dict(details, reason="separated", nearer_id=a if gap > 0 else b)


def depth_report(record, measurements):
    """Keep measured surface order separate from monocular occlusion hypotheses."""
    readings = record["objects"]
    surfaces = {obj["id"]: m for obj, m in zip(readings, measurements, strict=True)}
    if len(surfaces) != len(readings):
        raise ValueError("深度核对遇到重复目标编号")
    pairs = []
    for relation in record.get("interactions", ()):
        if relation["relation"] != "overlapping":
            continue
        a, b = relation["pair"]
        evidence = _order(a, b, surfaces[a], surfaces[b])
        if "nearer_id" in evidence and "front_id" in relation:
            evidence["agrees_with_image"] = (
                evidence["nearer_id"] == relation["front_id"]
            )
        pairs.append(dict(evidence, pair=[a, b]))
    return {"frame": record["n"], "surfaces": surfaces, "pairs": pairs}


def read_depth_png(path, width, height, units_per_meter):
    """Load exactly one grayscale uint16 PNG and fingerprint the bytes that were decoded."""
    import hashlib
    import math
    import sys
    from io import BytesIO
    from pathlib import Path

    from PIL import Image

    if (
        isinstance(units_per_meter, bool)
        or not isinstance(units_per_meter, (int, float))
        or not 0 < units_per_meter <= sys.float_info.max
        or not math.isfinite(65535.0 / units_per_meter)
    ):
        raise ValueError("每米单位数必须是可换算的有限正数")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in (width, height)):
        raise ValueError("深度图尺寸须为正整数")
    width, height = int(width), int(height)
    if width * height > 4096**2:
        raise ValueError("深度 PNG 不能超过 4096² 个像素")
    with Path(path).open("rb") as source:
        # A fixed 64 MiB read request can transiently allocate that much
        # even for a small PNG. Check the opened file, then bound the read.
        size = source.seek(0, 2)
        if size > 64 * 1024 * 1024:
            raise ValueError("深度 PNG 不能超过 64 MiB")
        source.seek(0)
        data = source.read(size + 1)
        if len(data) != size:
            raise ValueError("读取时深度 PNG 长度发生变化")
    # Verify the original channel type before any decoder conversion.
    if data[12:16] != b"IHDR" or data[24:26] != bytes([16, 0]):
        raise ValueError("深度图须为单通道 16 位 PNG")
    # Pillow's PNG verify stops at the IEND header, before its CRC.
    if not data.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"):
        raise ValueError("深度 PNG 结束块缺失或损坏")
    try:
        with BytesIO(data) as stream:
            with Image.open(stream, formats=["PNG"]) as image:
                if image.size != (width, height) or image.n_frames != 1:
                    raise ValueError("深度图须为与视频同尺寸的单帧图像")
                image.verify()
                if stream.tell() < len(data) - 4:
                    raise ValueError("深度 PNG 结束块后存在额外数据")
            stream.seek(0)
            with Image.open(stream, formats=["PNG"]) as image:
                image.load()
                digest = hashlib.sha256(data).hexdigest()
                del data
                stream.close()
                depth = _to_metres(image, units_per_meter)
    except (Image.DecompressionBombError, SyntaxError, OSError) as exc:
        raise ValueError("无法读取深度 PNG") from exc
    return depth, digest


def _to_metres(image, units_per_meter):
    """Export uint16 in bands into the final float64 result."""
    width, height = image.size
    depth = np.empty((height, width), dtype=np.float64)
    rows = max(1, 262_144 // width)
    for y in range(0, height, rows):
        stop = min(y + rows, height)
        band = image if rows >= height else image.crop((0, y, width, stop))
        pixels = np.asarray(band)
        if pixels.dtype != np.uint16 or pixels.ndim != 2:
            raise ValueError("深度图须为单通道 16 位 PNG")
        np.divide(pixels, units_per_meter, out=depth[y:stop], dtype=np.float64)
    return depth
