from __future__ import annotations

import torch

from kvzip_corr.collector import _reduce_selected_distance_features


def _compare_selected_to_dense(feature_reduce: str) -> None:
    generator = torch.Generator().manual_seed(23)
    attention = torch.rand((2, 5, 5), generator=generator)
    positions = torch.arange(10, 15)
    selected = torch.tensor([0, 2, 4])
    bounds = (1, 3)

    dense = _reduce_selected_distance_features(
        attention,
        positions,
        positions,
        bounds,
        feature_reduce,
    )
    streamed = _reduce_selected_distance_features(
        attention.index_select(2, selected),
        positions,
        positions.index_select(0, selected),
        bounds,
        feature_reduce,
    )
    expected = dense.index_select(1, selected)
    torch.testing.assert_close(streamed, expected, rtol=0.0, atol=0.0)

    coefficient = torch.rand((2, len(bounds) + 1), generator=generator)
    dense_scores = expected * coefficient.unsqueeze(1)
    streamed_scores = streamed * coefficient.unsqueeze(1)
    torch.testing.assert_close(
        streamed_scores.amax(dim=-1),
        dense_scores.amax(dim=-1),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        streamed_scores.sum(dim=-1),
        dense_scores.sum(dim=-1),
        rtol=0.0,
        atol=0.0,
    )


def test_selected_max_features_and_predictions_match_dense_exactly():
    _compare_selected_to_dense("max")


def test_selected_sum_features_and_predictions_match_dense_exactly():
    _compare_selected_to_dense("sum")
