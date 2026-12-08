from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_exact_distance_future_correlation.py"
SPEC = importlib.util.spec_from_file_location("exact_distance_correlation", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_exact_distance_features_maxes_both_directions() -> None:
    attention = torch.tensor(
        [[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]]
    )
    features, valid = MODULE.exact_distance_features(
        attention, torch.tensor([1, 3]), 0, 4
    )
    expected = torch.tensor(
        [[[2.0, 3.0, 4.0, 0.0], [40.0, 30.0, 20.0, 10.0]]]
    )
    expected_valid = torch.tensor(
        [[True, True, True, False], [True, True, True, True]]
    )
    torch.testing.assert_close(features, expected)
    torch.testing.assert_close(valid, expected_valid)


def test_accumulator_excludes_missing_distances_instead_of_zero_fill() -> None:
    accumulator = MODULE.ExactDistanceAccumulator(1, 1, 3, 2)
    attention = torch.tensor(
        [[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]]
    )
    target = torch.tensor([[5.0, 7.0]])
    accumulator.add_layer_chunk(0, attention, target, torch.tensor([1, 3]))

    np.testing.assert_array_equal(accumulator.count, [2, 2, 2, 1])
    np.testing.assert_allclose(accumulator.sum_x[0, 0], [42, 33, 24, 10])
    np.testing.assert_allclose(accumulator.sum_y[0, 0], [12, 12, 12, 7])


def test_pearson_matches_numpy_at_each_exact_distance() -> None:
    accumulator = MODULE.ExactDistanceAccumulator(1, 1, 1, 2)
    attention = torch.tensor(
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]
    )
    target = torch.tensor([[2.0, 1.0, 4.0]])
    accumulator.add_layer_chunk(0, attention, target, torch.tensor([0, 1, 2]))
    result = accumulator.pearson()[0, 0]

    x0 = np.array([1.0, 5.0, 9.0])
    x1 = np.array([4.0, 8.0, 6.0])
    y = np.array([2.0, 1.0, 4.0])
    np.testing.assert_allclose(result[0], np.corrcoef(x0, y)[0, 1])
    np.testing.assert_allclose(result[1], np.corrcoef(x1, y)[0, 1])
