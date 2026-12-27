"""Pixel and accumulation order must agree with independent per-cell means."""

import numpy as np
import pytest

from lingshu.nn.hex_cnn import image_to_grid


def _reference(image, grid):
    height, width, channels = image.shape
    radius = max(1, int(width / (grid.W + 0.5) * 0.5))
    out = np.zeros((grid.H, grid.W, channels), dtype=np.float32)
    for r in range(grid.H):
        for q in range(grid.W):
            x, y = grid.center_px(q, r)
            patch = image[max(0, int(y - radius)):int(y + radius + 1),
                          max(0, int(x - radius)):int(x + radius + 1)]
            if patch.size:
                out[r, q] = patch.reshape(-1, channels).mean(axis=0)
    return out


@pytest.mark.parametrize("shape,across", [
    ((48, 48, 3), 16), ((64, 64, 3), 8), ((31, 53, 4), 24),
    ((39, 17, 1), 23), ((3, 38, 3), 72), ((84, 180, 3), 5),
    ((328, 200, 3), 48), ((420, 610, 3), 32), ((119, 117, 3), 126),
])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_grid_means_are_bit_exact_even_at_clipped_edges_and_batch_boundaries(shape, across, dtype):
    rng = np.random.default_rng(130)
    if dtype == np.uint8:
        image = rng.integers(0, 256, shape, dtype=dtype)
    else:
        image = rng.standard_normal(shape).astype(dtype)
        image[::3] *= 1e5  # exercise cancellation and roundoff
    image.setflags(write=False)
    actual, grid = image_to_grid(image, across)
    assert actual.dtype == np.float32
    assert actual.tobytes() == _reference(image, grid).tobytes()


def test_grid_sampling_preserves_strided_input_semantics():
    image = np.arange(81 * 64 * 3, dtype=np.float32).reshape(81, 64, 3)[::-1, ::2]
    actual, grid = image_to_grid(image, 16)
    assert actual.tobytes() == _reference(image, grid).tobytes()


def test_narrow_integer_column_count_does_not_overflow_the_number_of_cells():
    image = np.full((60, 48, 3), 101, dtype=np.uint8)
    actual, _ = image_to_grid(image, np.uint8(16))
    assert actual.shape == (23, 16, 3)
    assert np.all(actual == 101)


def test_large_uint8_windows_keep_low_bits_and_exact_edge_counts():
    # The sum in a 273 x 273 window exceeds 2**24. An intermediate float32
    # sum can change the last bit of the final mean, and uint16 would wrap.
    image = np.full((2360, 2320, 1), 255, dtype=np.uint8)
    image[::7, ::11] = 226
    actual, grid = image_to_grid(image, 8)
    assert grid.H * grid.W >= 64
    assert actual.tobytes() == _reference(image, grid).tobytes()
