"""Operations on half-open (x, y, width, height) boxes in source pixels."""

import sys

MIN_TARGET_SIDE = 8
MIN_VERIFIED_TARGET_SIDE = 5


def clip_box(box, width, height):
    x, y, w, h = box
    left, top = max(0, round(x)), max(0, round(y))
    right, bottom = min(width, round(x + w)), min(height, round(y + h))
    return [left, top, max(0, right - left), max(0, bottom - top)]


def sample_axis(start, length):
    """Select distinct source pixels for the 25 by 25 color and depth grid."""
    import numpy as np

    count = min(length, 25)
    # Even a zero-stride view can have a huge logical width. Keep the
    # intermediate product exact so that sampled coordinates stay sorted.
    if length > sys.maxsize // 49:
        return np.array([int(start) + (2 * i + 1) * int(length) // (2 * count)
                         for i in range(count)], dtype=np.intp)
    return start + (2 * np.arange(count, dtype=np.intp) + 1) * length // (2 * count)


def center(box):
    x, y, w, h = box
    return [x + w / 2, y + h / 2]


def iou(a, b):
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    if not width > 0:
        return 0.0
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if not height > 0:
        return 0.0
    area = width * height
    return area / max(1, a[2] * a[3] + b[2] * b[3] - area)
