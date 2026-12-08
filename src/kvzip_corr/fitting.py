from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch
from scipy.optimize import nnls


BASELINE_KVZIP_MAX = "kvzip_max"
BASELINE_KVZIP_TOTAL = "kvzip_total"
NNLS_DISTANCE = "nnls_distance"
NNLS_PLUS_KVZIP_MAX = "nnls_distance_plus_kvzip_max"
NNLS_PLUS_KVZIP_TOTAL = "nnls_distance_plus_kvzip_total"

METHOD_NAMES = (
    BASELINE_KVZIP_MAX,
    BASELINE_KVZIP_TOTAL,
    NNLS_DISTANCE,
    NNLS_PLUS_KVZIP_MAX,
    NNLS_PLUS_KVZIP_TOTAL,
)


@dataclass(frozen=True)
class FittedNNLS:
    coefficients: dict[str, np.ndarray]
    feature_norms: np.ndarray
    train_rows: int
    ridge: float
    max_kkt_violation: dict[str, float]


class NNLSSufficientStats:
    """Online normal-equation statistics for per-layer/head NNLS.

    Keeping ``X.T @ X`` and ``X.T @ target`` avoids retaining every training
    token.  The three NNLS variants share the same distance-feature Gram matrix:
    distance-only uses target ``y``; the two additive variants fit the residual
    after a fixed coefficient-one KVzip baseline.
    """

    _OFFSETS = {
        NNLS_DISTANCE: None,
        NNLS_PLUS_KVZIP_MAX: BASELINE_KVZIP_MAX,
        NNLS_PLUS_KVZIP_TOTAL: BASELINE_KVZIP_TOTAL,
    }

    def __init__(self, num_layers: int, num_kv_heads: int, num_features: int) -> None:
        if min(num_layers, num_kv_heads, num_features) <= 0:
            raise ValueError("NNLS dimensions must be positive")
        self.gram = np.zeros(
            (num_layers, num_kv_heads, num_features, num_features),
            dtype=np.float64,
        )
        self.rhs = {
            name: np.zeros((num_layers, num_kv_heads, num_features), dtype=np.float64)
            for name in self._OFFSETS
        }
        self.rows = 0

    @torch.no_grad()
    def add(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        kvzip_max: torch.Tensor,
        kvzip_total: torch.Tensor,
    ) -> int:
        _validate_training_shapes(x, y, kvzip_max, kvzip_total)
        rows = int(x.shape[2])
        if rows == 0:
            return 0

        features = x.double()
        self.gram += torch.einsum(
            "lhtf,lhtg->lhfg", features, features
        ).cpu().numpy()
        baselines = {
            BASELINE_KVZIP_MAX: kvzip_max.double(),
            BASELINE_KVZIP_TOTAL: kvzip_total.double(),
        }
        target = y.double()
        for method, offset_name in self._OFFSETS.items():
            residual = target if offset_name is None else target - baselines[offset_name]
            self.rhs[method] += torch.einsum(
                "lhtf,lht->lhf", features, residual
            ).cpu().numpy()
        self.rows += rows
        return rows

    def fit(self, ridge: float = 0.0, maxiter: int | None = None) -> FittedNNLS:
        if self.rows <= 0:
            raise ValueError("cannot fit NNLS without training rows")
        if ridge < 0:
            raise ValueError("ridge must be non-negative")

        feature_norms = np.sqrt(
            np.maximum(np.diagonal(self.gram, axis1=-2, axis2=-1), 0.0)
        )
        coefficients: dict[str, np.ndarray] = {}
        violations: dict[str, float] = {}
        for method, rhs in self.rhs.items():
            fitted = np.zeros_like(rhs)
            max_violation = 0.0
            for layer in range(self.gram.shape[0]):
                for head in range(self.gram.shape[1]):
                    coef = solve_nnls_from_normal_equations(
                        self.gram[layer, head],
                        rhs[layer, head],
                        ridge=ridge,
                        maxiter=maxiter,
                    )
                    fitted[layer, head] = coef
                    gradient = self.gram[layer, head] @ coef - rhs[layer, head]
                    if ridge:
                        gradient = gradient + ridge * (
                            np.square(feature_norms[layer, head]) * coef
                        )
                    # KKT: positive coefficients need grad=0; zero coefficients
                    # need grad>=0. Report the largest absolute violation.
                    positive = coef > 1e-10
                    violation = 0.0
                    if positive.any():
                        violation = max(violation, float(np.abs(gradient[positive]).max()))
                    if (~positive).any():
                        violation = max(
                            violation,
                            float(np.maximum(-gradient[~positive], 0.0).max()),
                        )
                    max_violation = max(max_violation, violation)
            coefficients[method] = fitted
            violations[method] = max_violation

        return FittedNNLS(
            coefficients=coefficients,
            feature_norms=feature_norms,
            train_rows=self.rows,
            ridge=float(ridge),
            max_kkt_violation=violations,
        )


def solve_nnls_from_normal_equations(
    gram: np.ndarray,
    rhs: np.ndarray,
    *,
    ridge: float = 0.0,
    maxiter: int | None = None,
) -> np.ndarray:
    """Solve ``min_{c>=0} ||Xc-r||²`` from ``X.T X`` and ``X.T r``.

    Columns are normalized before an eigendecomposition turns the sufficient
    statistics into a small synthetic least-squares system.  This is equivalent
    to raw-data NNLS up to floating-point precision and is much smaller than
    storing all token rows.
    """
    gram = np.asarray(gram, dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64)
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError("gram must be a square matrix")
    if rhs.shape != (gram.shape[0],):
        raise ValueError("rhs shape does not match gram")
    if ridge < 0:
        raise ValueError("ridge must be non-negative")

    diagonal = np.maximum(np.diag(gram), 0.0)
    if not np.isfinite(gram).all() or not np.isfinite(rhs).all():
        raise ValueError("NNLS statistics contain non-finite values")
    scale = np.sqrt(diagonal)
    active = scale > np.finfo(np.float64).eps
    output = np.zeros_like(rhs)
    if not active.any():
        return output

    active_scale = scale[active]
    normalized_gram = gram[np.ix_(active, active)] / (
        active_scale[:, None] * active_scale[None, :]
    )
    normalized_gram = 0.5 * (normalized_gram + normalized_gram.T)
    if ridge:
        normalized_gram = normalized_gram + ridge * np.eye(active.sum())
    normalized_rhs = rhs[active] / active_scale

    eigenvalues, eigenvectors = np.linalg.eigh(normalized_gram)
    max_eigenvalue = max(float(np.max(eigenvalues)), 0.0)
    tolerance = np.finfo(np.float64).eps * max(active.sum(), 1) * max(max_eigenvalue, 1.0)
    positive = eigenvalues > tolerance
    clipped = np.where(positive, eigenvalues, 0.0)
    synthetic_x = np.sqrt(clipped)[:, None] * eigenvectors.T
    rotated_rhs = eigenvectors.T @ normalized_rhs
    synthetic_y = np.zeros_like(rotated_rhs)
    synthetic_y[positive] = rotated_rhs[positive] / np.sqrt(clipped[positive])

    beta, _ = nnls(synthetic_x, synthetic_y, maxiter=maxiter)
    output[active] = beta / active_scale
    return output


@torch.no_grad()
def predict_methods(
    x: torch.Tensor,
    kvzip_max: torch.Tensor,
    kvzip_total: torch.Tensor,
    fitted: FittedNNLS,
) -> dict[str, torch.Tensor]:
    if x.ndim != 4:
        raise ValueError("x must have shape [layers, heads, tokens, features]")
    predictions: dict[str, torch.Tensor] = {
        BASELINE_KVZIP_MAX: kvzip_max.float(),
        BASELINE_KVZIP_TOTAL: kvzip_total.float(),
    }
    for method, coefficient in fitted.coefficients.items():
        coef = torch.as_tensor(coefficient, dtype=torch.float32, device=x.device)
        score = torch.einsum("lhtf,lhf->lht", x.float(), coef)
        if method == NNLS_PLUS_KVZIP_MAX:
            score = score + kvzip_max.float()
        elif method == NNLS_PLUS_KVZIP_TOTAL:
            score = score + kvzip_total.float()
        predictions[method] = score
    return {name: predictions[name] for name in METHOD_NAMES}


def _validate_training_shapes(
    x: torch.Tensor,
    y: torch.Tensor,
    kvzip_max: torch.Tensor,
    kvzip_total: torch.Tensor,
) -> None:
    if x.ndim != 4 or y.ndim != 3:
        raise ValueError("expected x=[L,H,T,F] and y=[L,H,T]")
    if x.shape[:3] != y.shape:
        raise ValueError(f"x/y shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}")
    if kvzip_max.shape != y.shape or kvzip_total.shape != y.shape:
        raise ValueError("KVzip baseline shapes must match y")
