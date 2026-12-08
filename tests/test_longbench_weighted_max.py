from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from kvzip_corr.collector import _reduce_selected_distance_features
from kvzip_corr.max_fitting import (
    MAX_WEIGHTED_ALTERNATING,
    MAX_WEIGHTED_ISOTONIC,
    MAX_WEIGHTED_LOG_MSE,
    MAX_WEIGHTED_MSE,
)


ROOT = Path(__file__).resolve().parents[1]


def _load_evaluator_module():
    path = ROOT / "scripts" / "evaluate_kvzip_longbench.py"
    spec = importlib.util.spec_from_file_location("evaluate_kvzip_longbench", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_longbench_keeps_legacy_defaults_and_accepts_weighted_max_explicitly():
    module = _load_evaluator_module()
    assert tuple(module.METHODS) == (
        "fullcache",
        "kvzip_max",
        "kvzip_total",
        "nnls_distance",
    )
    requested = [
        "fullcache",
        "kvzip_max",
        "nnls_distance",
        MAX_WEIGHTED_MSE,
        MAX_WEIGHTED_ALTERNATING,
        MAX_WEIGHTED_ISOTONIC,
    ]
    assert module._normalize_methods(requested) == requested
    assert MAX_WEIGHTED_LOG_MSE not in module.METHODS


def test_longbench_prediction_uses_method_specific_exact_weighted_hard_max():
    module = _load_evaluator_module()
    collected = SimpleNamespace(
        x=torch.tensor(
            [[[[0.2, 0.8, 0.4], [0.7, 0.1, 0.5]]]], dtype=torch.float32
        ),
        kvzip_max=torch.zeros((1, 1, 2)),
        kvzip_total=torch.zeros((1, 1, 2)),
    )
    coefficients = {
        MAX_WEIGHTED_MSE: np.asarray([[[2.0, 0.5, 3.0]]], dtype=np.float32),
        MAX_WEIGHTED_ALTERNATING: np.asarray(
            [[[0.25, 4.0, 1.0]]], dtype=np.float32
        ),
        MAX_WEIGHTED_ISOTONIC: np.asarray(
            [[[0.25, 1.0, 4.0]]], dtype=np.float32
        ),
    }
    predictions = module._prediction_scores(collected, coefficients)
    torch.testing.assert_close(
        predictions[MAX_WEIGHTED_MSE],
        torch.tensor([[[1.2, 1.5]]], dtype=torch.float32),
    )
    torch.testing.assert_close(
        predictions[MAX_WEIGHTED_ALTERNATING],
        torch.tensor([[[3.2, 0.5]]], dtype=torch.float32),
    )
    torch.testing.assert_close(
        predictions[MAX_WEIGHTED_ISOTONIC],
        torch.tensor([[[1.6, 2.0]]], dtype=torch.float32),
    )


def test_longbench_auto_backend_uses_direct_unless_nnls_is_requested():
    module = _load_evaluator_module()
    assert module._resolve_scoring_backend(
        "auto", ["fullcache", "kvzip_max", MAX_WEIGHTED_ISOTONIC]
    ) == "direct"
    assert module._resolve_scoring_backend(
        "auto", ["fullcache", "nnls_distance"]
    ) == "dense"
    try:
        module._resolve_scoring_backend("direct", ["nnls_distance"])
    except ValueError as error:
        assert "nnls_distance" in str(error)
    else:
        raise AssertionError("direct scoring must reject the NNLS estimator")


def test_longbench_direct_chunk_scores_exactly_match_dense_features():
    module = _load_evaluator_module()
    torch.manual_seed(17)
    heads, groups, prompt, chunk = 2, 3, 4, 11
    attention = torch.rand(
        heads, groups, prompt + chunk, chunk, dtype=torch.float32
    )
    bounds = (1, 3, 6)
    coefficients = {
        MAX_WEIGHTED_ALTERNATING: torch.rand(heads, len(bounds) + 1),
        MAX_WEIGHTED_ISOTONIC: torch.sort(
            torch.rand(heads, len(bounds) + 1), dim=-1
        ).values,
    }
    methods = (
        module.KVZIP_MAX,
        module.KVZIP_TOTAL,
        MAX_WEIGHTED_ALTERNATING,
        MAX_WEIGHTED_ISOTONIC,
    )
    direct = module._direct_chunk_scores(
        attention, prompt, bounds, coefficients, methods
    )

    group_max = attention.amax(dim=1).float()
    torch.testing.assert_close(
        direct[module.KVZIP_MAX], group_max.amax(dim=1), rtol=0, atol=0
    )
    torch.testing.assert_close(
        direct[module.KVZIP_TOTAL], group_max.sum(dim=1), rtol=0, atol=0
    )
    positions = torch.arange(chunk)
    dense_features = _reduce_selected_distance_features(
        group_max[:, prompt:, :],
        positions,
        positions,
        bounds,
        "max",
    )
    for method, coefficient in coefficients.items():
        expected = (dense_features * coefficient.unsqueeze(1)).amax(dim=-1)
        torch.testing.assert_close(
            direct[method], expected, rtol=0, atol=0
        )


def test_longbench_prediction_accepts_precomputed_direct_scores():
    module = _load_evaluator_module()
    expected = torch.rand(2, 3, 5)
    predictions = module._prediction_scores(
        {MAX_WEIGHTED_ISOTONIC: expected}, coefficients={}
    )
    torch.testing.assert_close(
        predictions[MAX_WEIGHTED_ISOTONIC], expected, rtol=0, atol=0
    )
