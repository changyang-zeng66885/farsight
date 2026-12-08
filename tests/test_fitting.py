import numpy as np
import torch
from scipy.optimize import nnls

from kvzip_corr.fitting import (
    NNLSSufficientStats,
    NNLS_DISTANCE,
    NNLS_PLUS_KVZIP_MAX,
    predict_methods,
    solve_nnls_from_normal_equations,
)


def test_normal_equation_nnls_matches_raw_nnls():
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 2.0, size=(300, 7))
    target = x @ np.asarray([0.0, 1.2, 0.3, 0.0, 2.1, 0.0, 0.7])
    target += rng.normal(0.0, 0.02, size=target.shape)

    expected, _ = nnls(x, target)
    actual = solve_nnls_from_normal_equations(x.T @ x, x.T @ target)
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)


def test_online_fit_and_prediction_include_fixed_baseline():
    x = torch.tensor(
        [[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]]]
    )
    kvzip_max = torch.full((1, 1, 4), 0.25)
    kvzip_total = torch.full((1, 1, 4), 0.5)
    y = 2.0 * x[..., 0] + 3.0 * x[..., 1] + kvzip_max

    stats = NNLSSufficientStats(1, 1, 2)
    assert stats.add(x, y, kvzip_max, kvzip_total) == 4
    fitted = stats.fit()
    np.testing.assert_allclose(
        fitted.coefficients[NNLS_PLUS_KVZIP_MAX][0, 0], [2.0, 3.0], atol=1e-6
    )

    predictions = predict_methods(x, kvzip_max, kvzip_total, fitted)
    torch.testing.assert_close(predictions[NNLS_PLUS_KVZIP_MAX], y)
    assert torch.all(predictions[NNLS_DISTANCE] >= 0)

def test_normalized_ridge_matches_augmented_nnls():
    rng = np.random.default_rng(11)
    x = rng.uniform(0.0, 1.0, size=(80, 4))
    target = rng.uniform(0.0, 1.0, size=80)
    ridge = 0.2
    scale = np.linalg.norm(x, axis=0)
    normalized = x / scale
    augmented_x = np.vstack([normalized, np.sqrt(ridge) * np.eye(4)])
    augmented_y = np.concatenate([target, np.zeros(4)])
    beta, _ = nnls(augmented_x, augmented_y)
    expected = beta / scale
    actual = solve_nnls_from_normal_equations(
        x.T @ x, x.T @ target, ridge=ridge
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)
