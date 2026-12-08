from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from kvzip_corr.ppl import (
    DEFAULT_METHODS,
    FULLCACHE,
    MAX_WEIGHTED_ALTERNATING,
    MAX_WEIGHTED_ISOTONIC,
    MAX_WEIGHTED_LOG_MSE,
    MAX_WEIGHTED_METHODS,
    MAX_WEIGHTED_MSE,
    PPL_METHODS,
    METHODS,
)


ROOT = Path(__file__).resolve().parents[1]


def _load_evaluator_module():
    path = ROOT / "scripts" / "evaluate_kvzip_ppl.py"
    spec = importlib.util.spec_from_file_location("evaluate_kvzip_ppl", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ppl_method_registry_is_backward_compatible_and_accepts_weighted_max():
    module = _load_evaluator_module()
    assert set(MAX_WEIGHTED_METHODS).isdisjoint(DEFAULT_METHODS)
    assert METHODS == DEFAULT_METHODS
    assert set(MAX_WEIGHTED_METHODS).issubset(PPL_METHODS)
    for method in MAX_WEIGHTED_METHODS:
        assert module._normalize_methods(
            [FULLCACHE, method]
        ) == [FULLCACHE, method]


def test_ppl_prediction_uses_exact_weighted_hard_max():
    module = _load_evaluator_module()
    x = torch.tensor(
        [[[[0.2, 0.8, 0.4], [0.7, 0.1, 0.5]]]], dtype=torch.float32
    )
    collected = SimpleNamespace(
        x=x,
        kvzip_max=torch.zeros((1, 1, 2)),
        kvzip_total=torch.zeros((1, 1, 2)),
    )
    coefficient = np.asarray([[[2.0, 0.5, 3.0]]], dtype=np.float32)
    coefficients = {
        MAX_WEIGHTED_MSE: coefficient,
        MAX_WEIGHTED_LOG_MSE: coefficient,
        MAX_WEIGHTED_ALTERNATING: coefficient,
        MAX_WEIGHTED_ISOTONIC: coefficient,
    }
    predictions = module._prediction_scores(collected, coefficients)
    expected = torch.tensor([[[1.2, 1.5]]], dtype=torch.float32)
    for method in MAX_WEIGHTED_METHODS:
        torch.testing.assert_close(predictions[method], expected)
