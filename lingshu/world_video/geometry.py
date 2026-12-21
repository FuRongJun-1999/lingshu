"""Operations on half-open (x, y, width, height) boxes in source pixels."""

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
    return start + (2 * np.arange(count) + 1) * length // (2 * count)


def center(box):
    x, y, w, h = box
    return [x + w / 2, y + h / 2]


def iou(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    area = max(0, min(a[0] + a[2], b[0] + b[2]) - x) * max(
        0, min(a[1] + a[3], b[1] + b[3]) - y
    )
    return area / max(1, a[2] * a[3] + b[2] * b[3] - area)
