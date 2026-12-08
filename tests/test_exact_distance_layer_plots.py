from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_exact_distance_future_correlation.py"
SPEC = importlib.util.spec_from_file_location("exact_distance_layer_plots", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_qwen_layers_are_split_into_contiguous_thirds() -> None:
    assert MODULE.layer_group_definitions(36) == [
        ("Low", 0, 12),
        ("Middle", 12, 24),
        ("High", 24, 36),
    ]


def test_layer_group_summary_reports_each_third() -> None:
    distances = np.arange(5, dtype=np.float64)
    pearson = np.empty((6, 2, 5), dtype=np.float64)
    for layer in range(6):
        pearson[layer] = layer + distances
    groups = MODULE.layer_group_summary(pearson, np.ones(5, dtype=bool))

    assert set(groups) == {"low", "middle", "high"}
    assert groups["low"]["layer_start"] == 0
    assert groups["high"]["layer_end_exclusive"] == 6
    assert groups["middle"]["distance_vs_group_mean_correlation_pearson"] == 1.0


def test_collection_script_has_no_plotting_entry_point() -> None:
    assert not hasattr(MODULE, "write_plots")
