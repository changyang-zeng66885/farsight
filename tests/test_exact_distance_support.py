from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_exact_distance_future_correlation.py"
SPEC = importlib.util.spec_from_file_location("exact_distance_support", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_default_trend_filter_requires_common_candidate_support() -> None:
    pearson = np.arange(8, dtype=np.float64).reshape(1, 2, 4)
    rows = MODULE.summarize_distances(
        pearson, np.array([100, 100, 99, 10]), min_observations=2
    )
    assert [row["eligible"] for row in rows] == [1, 1, 0, 0]
    assert rows[2]["support_fraction_vs_distance_0"] == 0.99


def test_support_filter_can_be_relaxed_explicitly() -> None:
    pearson = np.arange(8, dtype=np.float64).reshape(1, 2, 4)
    rows = MODULE.summarize_distances(
        pearson,
        np.array([100, 100, 99, 10]),
        min_observations=2,
        min_support_fraction=0.0,
    )
    assert [row["eligible"] for row in rows] == [1, 1, 1, 1]
