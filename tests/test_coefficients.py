from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from kvzip_corr.coefficients import (
    load_distance_coefficient_bundle,
    load_nnls_coefficient_bundle,
    load_weighted_max_coefficient_bundle,
)


def _write_bundle(directory: Path, feature_reduce: str | None) -> Path:
    coefficient_path = directory / "nnls_coefficients.npz"
    np.savez_compressed(
        coefficient_path,
        coef_nnls_distance=np.ones((2, 3, 4), dtype=np.float32),
    )
    arguments = {"gqa_reduce": "max"}
    if feature_reduce is not None:
        arguments["feature_reduce"] = feature_reduce
    (directory / "metadata.json").write_text(
        json.dumps(
            {
                "arguments": arguments,
                "bucket_upper_bounds": [1, 2, 4],
            }
        ),
        encoding="utf-8",
    )
    return coefficient_path


def test_coefficient_bundle_supports_sum_and_max_feature_reduce():
    for expected in ("sum", "max"):
        with tempfile.TemporaryDirectory() as directory:
            path = _write_bundle(Path(directory), expected)
            coefficient, metadata, actual = load_nnls_coefficient_bundle(
                path,
                consumer="test",
            )
            assert coefficient.shape == (2, 3, 4)
            assert metadata["arguments"]["feature_reduce"] == expected
            assert actual == expected


def test_legacy_coefficient_bundle_defaults_to_sum():
    with tempfile.TemporaryDirectory() as directory:
        path = _write_bundle(Path(directory), None)
        _, _, actual = load_nnls_coefficient_bundle(path, consumer="test")
        assert actual == "sum"


def test_coefficient_bundle_rejects_unknown_feature_reduce():
    with tempfile.TemporaryDirectory() as directory:
        path = _write_bundle(Path(directory), "mean")
        try:
            load_nnls_coefficient_bundle(path, consumer="test")
        except ValueError as exception:
            assert "unsupported feature_reduce" in str(exception)
        else:
            raise AssertionError("unknown feature reduction must be rejected")


def _write_weighted_max_bundle(
    directory: Path,
    feature_reduce: str = "max",
    coefficient: np.ndarray | None = None,
) -> Path:
    coefficient_path = directory / "max_weighted_coefficients.npz"
    if coefficient is None:
        coefficient = np.ones((2, 3, 4), dtype=np.float32)
    np.savez_compressed(
        coefficient_path,
        coef_max_weighted_mse=coefficient,
        coef_max_weighted_log_mse=coefficient,
        coef_max_weighted_alternating=3.0 * coefficient,
        coef_max_weighted_isotonic=4.0 * coefficient,
    )
    (directory / "metadata.json").write_text(
        json.dumps(
            {
                "arguments": {
                    "gqa_reduce": "max",
                    "feature_reduce": feature_reduce,
                },
                "bucket_upper_bounds": [1, 2, 4],
                "weighted_max": {
                    "inference_reduce": "exact_hard_max",
                    "fit_methods": [
                        "max_weighted_mse",
                        "max_weighted_log_mse",
                        "max_weighted_alternating",
                        "max_weighted_isotonic",
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    return coefficient_path


def test_weighted_max_bundle_loads_exact_log_mse_coefficients():
    with tempfile.TemporaryDirectory() as directory:
        path = _write_weighted_max_bundle(Path(directory))
        coefficient, metadata, actual = load_weighted_max_coefficient_bundle(
            path,
            consumer="test",
        )
        assert coefficient.shape == (2, 3, 4)
        assert actual == "max"
        assert metadata["weighted_max"]["inference_reduce"] == "exact_hard_max"


def test_distance_bundle_loads_all_weighted_max_objectives():
    methods = (
        "max_weighted_mse",
        "max_weighted_log_mse",
        "max_weighted_alternating",
        "max_weighted_isotonic",
    )
    with tempfile.TemporaryDirectory() as directory:
        path = _write_weighted_max_bundle(Path(directory))
        coefficients, _, actual = load_distance_coefficient_bundle(
            path,
            methods=methods,
            consumer="test",
        )
        assert tuple(coefficients) == methods
        assert actual == "max"
        for method in methods:
            assert coefficients[method].shape == (2, 3, 4)
        np.testing.assert_allclose(coefficients["max_weighted_alternating"], 3.0)
        np.testing.assert_allclose(coefficients["max_weighted_isotonic"], 4.0)


def test_weighted_max_bundle_requires_max_reduced_features():
    with tempfile.TemporaryDirectory() as directory:
        path = _write_weighted_max_bundle(Path(directory), feature_reduce="sum")
        try:
            load_weighted_max_coefficient_bundle(path, consumer="test")
        except ValueError as exception:
            assert "feature_reduce=max" in str(exception)
        else:
            raise AssertionError("weighted max must reject sum-reduced features")


def test_weighted_max_bundle_rejects_negative_coefficients():
    coefficient = np.ones((2, 3, 4), dtype=np.float32)
    coefficient[0, 0, 0] = -1.0
    with tempfile.TemporaryDirectory() as directory:
        path = _write_weighted_max_bundle(
            Path(directory), coefficient=coefficient
        )
        try:
            load_weighted_max_coefficient_bundle(path, consumer="test")
        except ValueError as exception:
            assert "finite and nonnegative" in str(exception)
        else:
            raise AssertionError("weighted max must reject negative coefficients")


def test_isotonic_bundle_rejects_nonmonotone_coefficients():
    coefficient = np.ones((2, 3, 4), dtype=np.float32)
    coefficient[..., 1] = 2.0
    coefficient[..., 2] = 1.0
    with tempfile.TemporaryDirectory() as directory:
        path = _write_weighted_max_bundle(
            Path(directory), coefficient=coefficient
        )
        try:
            load_distance_coefficient_bundle(
                path,
                methods=("max_weighted_isotonic",),
                consumer="test",
            )
        except ValueError as exception:
            assert "nondecreasing" in str(exception)
        else:
            raise AssertionError("isotonic coefficients must reject decreases")
