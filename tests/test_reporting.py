import tempfile
from pathlib import Path

import numpy as np
import torch

from kvzip_corr.evaluation import RecallEvaluator
from kvzip_corr.fitting import (
    FittedNNLS,
    METHOD_NAMES,
    NNLS_DISTANCE,
    NNLS_PLUS_KVZIP_MAX,
    NNLS_PLUS_KVZIP_TOTAL,
)
from kvzip_corr.reporting import write_nnls_visualizations


def test_visualization_pipeline_writes_annotated_heatmaps():
    coefficients = {
        NNLS_DISTANCE: np.ones((2, 1, 3)),
        NNLS_PLUS_KVZIP_MAX: np.full((2, 1, 3), 0.5),
        NNLS_PLUS_KVZIP_TOTAL: np.zeros((2, 1, 3)),
    }
    fitted = FittedNNLS(
        coefficients=coefficients,
        feature_norms=np.ones((2, 1, 3)),
        train_rows=4,
        ridge=0.0,
        max_kkt_violation={name: 0.0 for name in coefficients},
    )
    evaluator = RecallEvaluator(METHOD_NAMES, kv_budget=1, quantile_bins=(2,))
    oracle = torch.arange(8, dtype=torch.float32).reshape(2, 1, 4)
    predictions = {
        name: oracle + index * 0.01 for index, name in enumerate(METHOD_NAMES)
    }
    evaluator.add(0, oracle, predictions)

    with tempfile.TemporaryDirectory() as directory:
        paths = write_nnls_visualizations(
            directory, ["[0,1)", "[1,2)", "[2,4)"], fitted, evaluator
        )
        assert paths
        assert all(Path(path).is_file() and Path(path).stat().st_size > 0 for path in paths)
