"""Geometry of connected regions in a caller-supplied boolean foreground mask."""
from __future__ import annotations

from collections import deque
from heapq import heappush, heapreplace

__all__ = ["analyze_binary_components"]

_MAX_PIXELS = 262_144
_MAX_COMPONENTS = 128


def _mask_dimensions(mask) -> tuple[int, int, int]:
    if not isinstance(mask, (list, tuple)):
        raise TypeError("mask must be a list or tuple of rows")
    height = len(mask)
    if height == 0:
        raise ValueError("mask must have positive height")

    width = None
    for row in mask:
        if not isinstance(row, (list, tuple)):
            raise TypeError("mask rows must be lists or tuples")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError("mask must be rectangular")
    if not width:
        raise ValueError("mask must have positive width")

    pixel_count = height * width
    if pixel_count > _MAX_PIXELS:
        raise ValueError(f"mask exceeds the {_MAX_PIXELS} pixel budget")
    return width, height, pixel_count


def analyze_binary_components(
    mask, *, connectivity=4, min_area=1, max_components=128
) -> dict:
    """Summarize the True regions of a nonempty rectangular bool mask.

    Use 4- or 8-neighbor connectivity without filling holes. Bounding boxes
    are half-open [left, top, right, bottom], centroids use pixel centers, and
    touches_boundary refers to the outermost row or column of the mask.
    Report at most max_components regions with area >= min_area, ordered by
    descending area, then ascending bbox top and left. Filtering and truncation
    do not change the total foreground pixel or unfiltered region counts.

    Raise TypeError for invalid mask containers or cells, and ValueError for
    invalid dimensions, pixel budget, or keyword arguments.
    """
    width, height, pixel_count = _mask_dimensions(mask)
    if type(connectivity) is not int or connectivity not in (4, 8):
        raise ValueError("connectivity must be the integer 4 or 8")
    if type(min_area) is not int or not 1 <= min_area <= _MAX_PIXELS:
        raise ValueError(f"min_area must be an integer in 1..{_MAX_PIXELS}")
    if type(max_components) is not int or not 1 <= max_components <= _MAX_COMPONENTS:
        raise ValueError(f"max_components must be an integer in 1..{_MAX_COMPONENTS}")

    for row in mask:
        for cell in row:
            if type(cell) is not bool:
                raise TypeError("mask cells must be bool")

    # One zero between rows prevents wrapping. Zero rows above and below
    # also keep diagonal neighbors inside the buffer.
    stride = width + 1
    origin = stride + 1
    remaining = bytearray(origin + (height + 1) * stride)
    for y, row in enumerate(mask):
        first = origin + y * stride
        if width == 1:
            remaining[first] = row[0]
        else:
            remaining[first:first + width] = row

    diagonal = int(connectivity == 8)
    offsets = (-stride, stride)
    if diagonal:
        offsets += (-stride - 1, -stride + 1, stride - 1, stride + 1)
    queue = deque()
    foreground_pixels = component_count = filtered_count = 0
    best = []

    seed = origin
    while (seed := remaining.find(1, seed)) >= 0:
        top, left = divmod(seed - origin, stride)
        bottom, right = top, left
        area = sum_x = sum_y = 0
        # Defer scanning each adjacent interval until it leaves the queue.
        # A solid row above a fragmented one still queues just one interval.
        queue.append((seed, seed + 1))
        while queue:
            index, end = queue.popleft()
            if not remaining[index]:
                index = remaining.find(1, index + 1, end)
                if index < 0:
                    continue

            if remaining[index - 1] or remaining[index + 1]:
                start = remaining.rfind(0, 0, index) + 1
                stop = remaining.find(0, index)
                length = stop - start
                remaining[start:stop] = bytearray(length)
                queue.append((start - stride - diagonal, stop - stride + diagonal))
                queue.append((start + stride - diagonal, stop + stride + diagonal))
            else:
                # Isolated along this row. Check the vertical neighbors directly.
                start, stop, length = index, index + 1, 1
                remaining[index] = 0
                for offset in offsets:
                    neighbor = index + offset
                    if remaining[neighbor]:
                        queue.append((neighbor, neighbor + 1))
            if stop + 1 < end:  # Skip the zero at stop, resume after the gap.
                queue.append((stop + 1, end))

            y, x = divmod(start - origin, stride)
            area += length
            sum_x += length * (2 * x + length - 1) // 2
            sum_y += length * y
            if x < left:
                left = x
            if x + length - 1 > right:
                right = x + length - 1
            if y > bottom:
                bottom = y

        foreground_pixels += area
        component_count += 1
        if area < min_area:
            continue
        filtered_count += 1

        # The weakest retained entry is at the root. Discovery order
        # breaks otherwise identical ranks without comparing dicts.
        rank = (area, -top, -left, -component_count)
        if len(best) == max_components and rank <= best[0][0]:
            continue
        component = {
            "area": area,
            "bbox": [left, top, right + 1, bottom + 1],
            "centroid": [
                (2 * sum_x + area) / (2 * area),
                (2 * sum_y + area) / (2 * area),
            ],
            "touches_boundary": (
                left == 0 or top == 0 or right == width - 1 or bottom == height - 1
            ),
        }
        if len(best) < max_components:
            heappush(best, (rank, component))
        else:
            heapreplace(best, (rank, component))

    components = [component for _, component in sorted(best, reverse=True)]
    reported_count = len(components)
    return {
        "width": width,
        "height": height,
        "pixel_count": pixel_count,
        "foreground_pixels": foreground_pixels,
        "connectivity": connectivity,
        "min_area": min_area,
        "component_count": component_count,
        "filtered_component_count": filtered_count,
        "reported_component_count": reported_count,
        "omitted_component_count": filtered_count - reported_count,
        "components": components,
    }
