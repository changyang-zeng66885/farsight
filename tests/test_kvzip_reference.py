from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_exact_distance_future_correlation.py"
SPEC = importlib.util.spec_from_file_location("exact_distance_kvzip_reference", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_kvzip_global_max_accumulator_matches_numpy_pearson() -> None:
    accumulator = MODULE.ExactDistanceAccumulator(1, 1, 2, 2)
    score = torch.tensor([[0.1, 0.4, 0.2, 0.9]], dtype=torch.float32)
    target = torch.tensor([[0.3, 0.8, 0.1, 0.5]], dtype=torch.float32)
    accumulator.add_kvzip_layer_chunk(0, score, target)

    expected = np.corrcoef(score.numpy()[0], target.numpy()[0])[0, 1]
    np.testing.assert_allclose(accumulator.kvzip_pearson()[0, 0], expected)
    assert accumulator.kvzip_count == 4


def test_trend_summary_contains_global_and_group_kvzip_references() -> None:
    pearson = np.linspace(-0.1, 0.3, 36 * 2 * 5).reshape(36, 2, 5)
    kvzip = np.linspace(0.2, 0.5, 36 * 2).reshape(36, 2)
    rows = MODULE.summarize_distances(pearson, np.full(5, 100), 2)
    trend = MODULE.trend_summary(pearson, rows, kvzip)

    reference = trend["kvzip_reference"]
    np.testing.assert_allclose(reference["pearson_mean"], kvzip.mean())
    assert set(reference["layer_groups"]) == {"low", "middle", "high"}
    np.testing.assert_allclose(
        reference["layer_groups"]["high"]["pearson_mean"], kvzip[24:36].mean()
    )
