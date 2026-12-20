"""Regression checks for shared corner detection and edge handling."""
import numpy as np
import pytest

from lingshu.world.recon import features


@pytest.mark.parametrize("radius", [0, 1, 2, 5])
def test_harris_integrals_preserve_float_order_and_read_only_inputs(radius):
    def sums(x):
        padded = np.pad(x, radius, mode="edge")
        ii = np.pad(padded.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
        k = 2 * radius + 1
        return ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]

    img = np.random.default_rng(704).uniform(0, 255, size=(54, 67))[::-2, ::2]
    saved = img.copy()
    img.flags.writeable = False
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) / 2
    gy[1:-1, :] = (img[2:] - img[:-2]) / 2
    xx, yy, xy = sums(gx * gx), sums(gy * gy), sums(gx * gy)
    trace = xx + yy
    expected = xx * yy - xy * xy - .04 * trace * trace
    actual = features.harris_response(img, window_r=radius)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(img, saved)


@pytest.mark.parametrize("radius", [1, 2, 8])
@pytest.mark.parametrize("tie_break", [True, False])
def test_suppression_uses_only_neighbors_and_handles_ties_and_masked_edges(radius, tie_break):
    image = np.array([[5., 5., 2., -np.inf, 5.],
                      [2., 1., 4., -np.inf, 2.],
                      [-np.inf, 4., 9., np.nan, -np.inf],
                      [6., 6., 3., 4., 7.]])
    image.flags.writeable = False
    # Compare all neighbors, including the implicit -inf at a clipped edge.
    expected = np.zeros_like(image, dtype=bool)
    ij = list(np.ndindex(image.shape))
    for i, (y, x) in enumerate(ij):
        value = image[y, x]
        neighbors = [(j, image[v, u]) for j, (v, u) in enumerate(ij)
                     if 0 < max(abs(y - v), abs(x - u)) <= radius]
        expected[y, x] = value > -np.inf and all(
            value > other or (tie_break and value == other and i < j)
            for j, other in neighbors)
    actual = features._nms(image, radius=radius, tie_break=tie_break)
    np.testing.assert_array_equal(actual, expected)
