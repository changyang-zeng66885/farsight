"""Loading and validation for frozen distance coefficient bundles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


FEATURE_REDUCTIONS = frozenset({"sum", "max"})
COEFFICIENT_ARCHIVE_KEYS = {
    "nnls_distance": "coef_nnls_distance",
    "max_weighted_mse": "coef_max_weighted_mse",
    "max_weighted_log_mse": "coef_max_weighted_log_mse",
    "max_weighted_alternating": "coef_max_weighted_alternating",
    "max_weighted_isotonic": "coef_max_weighted_isotonic",
}
WEIGHTED_MAX_METHODS = frozenset(
    {
        "max_weighted_mse",
        "max_weighted_log_mse",
        "max_weighted_alternating",
        "max_weighted_isotonic",
    }
)


def load_distance_coefficient_bundle(
    path: str | Path,
    *,
    methods: Iterable[str],
    consumer: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any], str]:
    """Load requested estimators and their shared distance-feature metadata."""

    requested = tuple(dict.fromkeys(str(method) for method in methods))
    unknown = sorted(set(requested) - set(COEFFICIENT_ARCHIVE_KEYS))
    if unknown:
        raise ValueError(f"unknown distance coefficient methods: {unknown}")

    coefficient_path = Path(path)
    metadata_path = coefficient_path.parent / "metadata.json"
    if not coefficient_path.is_file():
        raise FileNotFoundError(f"coefficient file not found: {coefficient_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"coefficient metadata not found: {metadata_path}")

    coefficients: dict[str, np.ndarray] = {}
    with np.load(coefficient_path, allow_pickle=False) as archive:
        for method in requested:
            key = COEFFICIENT_ARCHIVE_KEYS[method]
            if key not in archive.files:
                raise ValueError(
                    f"coefficient archive does not contain {key} required by {method}"
                )
            coefficients[method] = np.asarray(archive[key], dtype=np.float32)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    arguments = metadata.get("arguments", {})
    if not isinstance(arguments, dict):
        raise ValueError("coefficient metadata arguments must be an object")
    if arguments.get("gqa_reduce", "max") != "max":
        raise ValueError(f"{consumer} requires coefficients fitted with gqa_reduce=max")

    feature_reduce = arguments.get("feature_reduce", "sum")
    if feature_reduce not in FEATURE_REDUCTIONS:
        choices = ", ".join(sorted(FEATURE_REDUCTIONS))
        raise ValueError(
            "coefficient metadata has unsupported feature_reduce="
            f"{feature_reduce!r}; expected one of: {choices}"
        )
    if set(requested).intersection(WEIGHTED_MAX_METHODS) and feature_reduce != "max":
        raise ValueError(
            f"{consumer} requires weighted-max coefficients fitted with "
            "feature_reduce=max"
        )

    bounds = metadata.get("bucket_upper_bounds")
    if not isinstance(bounds, list) or not bounds:
        raise ValueError("coefficient metadata must contain distance bucket bounds")
    expected_features = len(bounds) + 1
    reference_shape: tuple[int, ...] | None = None
    for method, coefficient in coefficients.items():
        if coefficient.ndim != 3:
            raise ValueError(
                f"{method} coefficients must have shape [layers, heads, features]"
            )
        if coefficient.shape[-1] != expected_features:
            raise ValueError(
                f"{method} coefficients are incompatible with distance buckets"
            )
        if reference_shape is not None and coefficient.shape != reference_shape:
            raise ValueError("requested coefficient tensors have inconsistent shapes")
        if not np.isfinite(coefficient).all() or (coefficient < 0).any():
            raise ValueError(f"{method} coefficients must be finite and nonnegative")
        if method == "max_weighted_isotonic" and (
            np.diff(coefficient, axis=-1) < -1e-7
        ).any():
            raise ValueError(
                "max_weighted_isotonic coefficients must be nondecreasing "
                "with distance"
            )
        reference_shape = coefficient.shape
    return coefficients, metadata, feature_reduce


def load_nnls_coefficient_bundle(
    path: str | Path,
    *,
    consumer: str,
) -> tuple[np.ndarray, dict[str, Any], str]:
    """Backward-compatible loader for the distance-only NNLS estimator."""

    coefficients, metadata, feature_reduce = load_distance_coefficient_bundle(
        path,
        methods=("nnls_distance",),
        consumer=consumer,
    )
    return coefficients["nnls_distance"], metadata, feature_reduce


def load_weighted_max_coefficient_bundle(
    path: str | Path,
    *,
    consumer: str,
) -> tuple[np.ndarray, dict[str, Any], str]:
    """Load the exact-hard-max coefficients fitted with the log-MSE objective."""

    coefficients, metadata, feature_reduce = load_distance_coefficient_bundle(
        path,
        methods=("max_weighted_log_mse",),
        consumer=consumer,
    )
    return coefficients["max_weighted_log_mse"], metadata, feature_reduce
