import numpy as np
import torch

from kvzip_corr.buckets import (
    bucket_labels,
    bucketize_numpy,
    bucketize_torch,
    distance_bucket_upper_bounds_for_max_context,
    uniform_distance_bucket_upper_bounds,
)


def test_default_bounds_have_no_guaranteed_empty_tail():
    bounds = distance_bucket_upper_bounds_for_max_context(2000)
    assert bounds[-1] == 1024
    assert bucket_labels(bounds, 2000)[-1] == "[1024,2000)"

    distances = np.arange(2000)
    bins = bucketize_numpy(distances, bounds)
    assert bins.min() == 0
    assert bins.max() == len(bounds)
    assert np.bincount(bins, minlength=len(bounds) + 1)[-1] > 0


def test_numpy_and_torch_bucketization_match_boundaries():
    bounds = (1, 2, 4, 8)
    values = np.asarray([0, 1, 2, 3, 4, 7, 8, 20], dtype=np.int64)
    expected = np.asarray([0, 1, 2, 2, 3, 3, 4, 4])
    np.testing.assert_array_equal(bucketize_numpy(values, bounds), expected)
    np.testing.assert_array_equal(
        bucketize_torch(torch.from_numpy(values), bounds).numpy(), expected
    )


def test_uniform_bounds_cover_equal_width_and_exact_distance_modes():
    bounds = uniform_distance_bucket_upper_bounds(2000, 50)
    assert bounds[:3] == (50, 100, 150)
    assert bounds[-1] == 1950
    assert len(bounds) + 1 == 40
    labels = bucket_labels(bounds, 2000)
    assert labels[0] == "[0,50)"
    assert labels[-1] == "[1950,2000)"

    exact = uniform_distance_bucket_upper_bounds(5, 1)
    assert exact == (1, 2, 3, 4)
    np.testing.assert_array_equal(
        bucketize_numpy(np.arange(5), exact),
        np.arange(5),
    )
