from __future__ import annotations

import torch

from kvzip_corr.collector import _reduce_selected_distance_features
from kvzip_corr.efficiency import kvzip_max_score, weighted_distance_score


def test_kvzip_efficiency_reduction_matches_official_two_axis_max():
    attention = torch.tensor(
        [
            [
                [[0.1, 0.2], [0.7, 0.3]],
                [[0.4, 0.9], [0.2, 0.5]],
            ]
        ],
        dtype=torch.float32,
    )
    expected = attention.amax(dim=1).amax(dim=1).float()
    torch.testing.assert_close(kvzip_max_score(attention), expected)


def test_direct_weighted_distance_score_matches_feature_based_inference():
    torch.manual_seed(7)
    heads, groups, prompt, chunk = 2, 3, 2, 5
    attention = torch.rand(heads, groups, prompt + chunk, chunk)
    coefficients = torch.tensor(
        [[0.5, 1.0, 2.0], [0.2, 0.7, 1.3]], dtype=torch.float32
    )
    bounds = (1, 3)

    direct = weighted_distance_score(
        attention, prompt, bounds, coefficients
    )
    content = attention[:, :, prompt:, :].amax(dim=1)
    positions = torch.arange(chunk)
    features = _reduce_selected_distance_features(
        content, positions, positions, bounds, "max"
    )
    feature_based = (features * coefficients.unsqueeze(1)).amax(dim=-1)
    torch.testing.assert_close(direct, feature_based)


def test_weighted_distance_score_rejects_negative_coefficients():
    attention = torch.rand(1, 1, 2, 2)
    coefficients = torch.tensor([[1.0, -1.0]])
    try:
        weighted_distance_score(attention, 0, (1,), coefficients)
    except ValueError as error:
        assert "non-negative" in str(error)
    else:
        raise AssertionError("negative coefficients must be rejected")
