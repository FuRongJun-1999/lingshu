"""Input alpha defines the observation domain, independently of model confidence."""
import pytest

np = pytest.importorskip("numpy")

from lingshu.world.reconstruct.alignment import confidence_support, estimate_alignment, write_aligned_depths


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
@pytest.mark.parametrize("percentile", [0., 12.37, 25., 50., 75., 100.])
def test_confidence_support_matches_numpy_without_mutating_inputs(dtype, percentile):
    rng = np.random.default_rng(651)
    for count in (1, 2, 3, 4, 5, 77, 8193):
        data = rng.random((count, 4)) * 20
        if dtype != np.int16:
            data[::3, 0] = np.nan
            data[::7, 2] = np.inf
        confidence = data.astype(dtype)[:, ::-1]
        confidence.setflags(write=False)
        mask = rng.random(confidence.shape) > .25
        mask[:, 1] = True
        mask.setflags(write=False)
        for supplied in (mask, None):
            domain = np.isfinite(confidence)
            if supplied is not None:
                domain &= supplied
            expected = float(np.percentile(confidence[domain], percentile))
            valid, cutoff = confidence_support(confidence, supplied, percentile)
            assert cutoff == expected
            np.testing.assert_array_equal(valid, domain & (confidence >= expected))


def test_confidence_support_preserves_empty_and_single_pixel_domains():
    confidence = np.array([[np.nan, .8], [np.inf, .9]], dtype=np.float32)
    mask = np.array([[True, False], [True, False]])
    for percentile in (0., 25.):
        valid, cutoff = confidence_support(confidence, mask, percentile)
        assert not valid.any() and cutoff is None
        valid, cutoff = confidence_support(confidence, mask | [[False, True], [False, False]], percentile)
        assert valid.tolist() == [[False, True], [False, False]]
        assert cutoff == confidence[0, 1]


def test_confidence_selection_spans_empty_blocks_and_a_short_tail():
    from lingshu.world.reconstruct.alignment import _confidence_values

    rng = np.random.default_rng(552)
    values = rng.random((769, 256), dtype=np.float32)
    valid = values > .4
    valid[256:512] = False
    valid[255, -1] = valid[512, 0] = valid[-1, -1] = True
    values.setflags(write=False)
    for array in (values, np.asfortranarray(values)):
        selected = _confidence_values(array, valid, np.count_nonzero(valid))
        np.testing.assert_array_equal(selected, values[valid])
        assert not np.shares_memory(selected, array)
        support, cutoff = confidence_support(array, valid, 25.)
        assert cutoff == float(np.percentile(values[valid], 25.))
        np.testing.assert_array_equal(support, valid & (values >= cutoff))


def test_alignment_uses_only_input_valid_observations(tmp_path):
    depth = np.arange(1, 65, dtype=np.float32).reshape(8, 8)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:, 0] = 1
    np.savez(tmp_path / 'view.npz', depth=depth, confidence=np.ones_like(depth), input_valid_mask=mask)
    observations = [dict(image='view.png', pixel_xy=[x, y],
                         camera_z=(2 * float(depth[y, x]) + 3 if x == 0 else 4 * float(depth[y, x]) + 1000))
                    for y in range(8) for x in range(8)]
    fit = estimate_alignment([dict(observations=observations)], tmp_path,
                             {'view.png': dict(width=8, height=8)}, min_samples=6)
    assert fit['input_observations'] == 8
    assert fit['scale_sfm_units_per_da3_unit'] == pytest.approx(2)
    assert fit['shift_sfm_units'] == pytest.approx(3)


def test_aligned_depth_preserves_mask_and_never_fuses_outside_it(tmp_path):
    raw, output = tmp_path / 'raw', tmp_path / 'aligned'
    raw.mkdir()
    mask = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    np.savez(raw / 'view.npz', depth=np.full((2, 2), 4, dtype=np.float32),
             confidence=np.ones((2, 2), dtype=np.float32), input_valid_mask=mask)
    fit = dict(scale_sfm_units_per_da3_unit=2, shift_sfm_units=1)
    write_aligned_depths(raw, output, {'view.png': {}}, fit, .1)
    with np.load(output / 'view.npz') as record:
        np.testing.assert_array_equal(record['input_valid_mask'], mask)
        np.testing.assert_allclose(record['depth'], [[.9, 0], [0, .9]])


@pytest.mark.parametrize('mask', [np.ones((1, 2), dtype=np.uint8),
                                  np.full((2, 2), 2, dtype=np.uint8),
                                  np.ones((2, 2), dtype=np.float32)])
def test_bad_input_mask_is_rejected_instead_of_becoming_full_support(tmp_path, mask):
    raw = tmp_path / 'raw'
    raw.mkdir()
    np.savez(raw / 'view.npz', depth=np.ones((2, 2)), confidence=np.ones((2, 2)), input_valid_mask=mask)
    with pytest.raises(ValueError, match='input_valid_mask'):
        write_aligned_depths(raw, tmp_path / 'aligned', {'view.png': {}},
                             dict(scale_sfm_units_per_da3_unit=1, shift_sfm_units=0))
