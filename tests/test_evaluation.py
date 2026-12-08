import numpy as np
import torch

from kvzip_corr.evaluation import (
    RecallEvaluator,
    equal_count_quantile_bins,
    topk_indices,
)


def test_topk_and_equal_count_bins_are_deterministic():
    values = np.asarray([0.1, 0.7, 0.2, 0.9, 0.3])
    np.testing.assert_array_equal(topk_indices(values, 2), [3, 1])
    bins = equal_count_quantile_bins(values, 5)
    assert sorted(bins.tolist()) == [0, 1, 2, 3, 4]


def test_global_overlap_and_confusion_normalization():
    evaluator = RecallEvaluator(("same", "reverse"), kv_budget=2, quantile_bins=(2, 4))
    oracle = torch.arange(8, dtype=torch.float32).reshape(1, 1, 8)
    evaluator.add(
        17,
        oracle,
        {"same": oracle.clone(), "reverse": -oracle},
    )
    rows = {row["method"]: row for row in evaluator.overlap_summary()}
    assert rows["same"]["global_overlap_micro"] == 1.0
    assert rows["reverse"]["global_overlap_micro"] == 0.0
    for method in ("same", "reverse"):
        matrix = evaluator.normalized_confusion(4, method)
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0)


def test_extreme_overlap_uses_same_size_exact_topk_sets():
    evaluator = RecallEvaluator(
        ("same", "reverse"),
        kv_budget=2,
        quantile_bins=(2, 4),
        extreme_fractions=(0.25, 0.5),
    )
    oracle = torch.arange(8, dtype=torch.float32).reshape(1, 1, 8)
    evaluator.add(
        17,
        oracle,
        {"same": oracle.clone(), "reverse": -oracle},
    )
    rows = {
        (row["method"], row["top_fraction"]): row
        for row in evaluator.extreme_overlap_summary()
    }
    for fraction, selected_pairs in ((0.25, 2), (0.5, 4)):
        assert rows[("same", fraction)]["selected_pairs_total"] == selected_pairs
        assert rows[("same", fraction)]["overlap_micro"] == 1.0
        assert rows[("reverse", fraction)]["overlap_micro"] == 0.0
    assert len(evaluator.sample_extreme_overlaps) == 4


def test_default_extreme_overlap_fractions_round_up():
    evaluator = RecallEvaluator(("same",), kv_budget=1, quantile_bins=(2,))
    oracle = torch.arange(1001, dtype=torch.float32).reshape(1, 1, 1001)
    evaluator.add(3, oracle, {"same": oracle.clone()})
    rows = {
        row.top_fraction: row for row in evaluator.sample_extreme_overlaps
    }
    assert rows[0.001].selected_pairs == 2
    assert rows[0.01].selected_pairs == 11
    assert rows[0.001].overlap == 1.0
    assert rows[0.01].overlap == 1.0
