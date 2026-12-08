from __future__ import annotations

from pathlib import Path

from .evaluation import RecallEvaluator
from .fitting import BASELINE_KVZIP_MAX
from .max_fitting import FittedWeightedMax
from .reporting import (
    _save_heatmap,
    importance_quantile_labels,
    write_dict_rows,
)


def write_weighted_max_coefficients(
    output_dir: str | Path,
    fitted: FittedWeightedMax,
    feature_labels: list[str],
) -> tuple[str, str]:
    """Write coefficients and winning-bucket frequencies as tidy CSV files."""

    coefficient_rows = []
    winning_rows = []
    first_coefficients = next(iter(fitted.coefficients.values()))
    baseline_winning = fitted.kvzip_max_winning_fraction
    if baseline_winning.shape != first_coefficients.shape:
        raise ValueError("KVzip winning-fraction shape does not match coefficients")
    layers, heads, features = baseline_winning.shape
    if features != len(feature_labels):
        raise ValueError("KVzip winning-fraction feature count does not match labels")
    for layer in range(layers):
        for head in range(heads):
            for feature, label in enumerate(feature_labels):
                winning_rows.append(
                    {
                        "method": BASELINE_KVZIP_MAX,
                        "layer": layer,
                        "kv_head": head,
                        "feature_index": feature,
                        "feature_label": label,
                        "winning_fraction": float(
                            baseline_winning[layer, head, feature]
                        ),
                    }
                )
    for method, coefficients in fitted.coefficients.items():
        layers, heads, features = coefficients.shape
        if features != len(feature_labels):
            raise ValueError("coefficient feature count does not match labels")
        winning = fitted.winning_fraction[method]
        if winning.shape != coefficients.shape:
            raise ValueError("winning-fraction shape does not match coefficients")
        for layer in range(layers):
            for head in range(heads):
                for feature, label in enumerate(feature_labels):
                    common = {
                        "method": method,
                        "layer": layer,
                        "kv_head": head,
                        "feature_index": feature,
                        "feature_label": label,
                    }
                    coefficient_rows.append(
                        {
                            **common,
                            "coefficient": float(coefficients[layer, head, feature]),
                        }
                    )
                    winning_rows.append(
                        {
                            **common,
                            "winning_fraction": float(winning[layer, head, feature]),
                        }
                    )

    output = Path(output_dir)
    coefficient_path = output / "max_weighted_coefficients.csv"
    winning_path = output / "max_weighted_winning_fraction.csv"
    write_dict_rows(coefficient_path, coefficient_rows)
    write_dict_rows(winning_path, winning_rows)
    return str(coefficient_path), str(winning_path)


def write_weighted_max_visualizations(
    output_dir: str | Path,
    feature_labels: list[str],
    fitted: FittedWeightedMax,
    evaluator: RecallEvaluator,
    *,
    baseline: str,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    written: list[str] = []
    first = next(iter(fitted.coefficients.values()))
    layer_labels = [f"L{index}" for index in range(first.shape[0])]

    for method, coefficients in fitted.coefficients.items():
        coefficient_path = output / f"coefficients_mean_head_{method}.png"
        _save_heatmap(
            plt,
            coefficients.mean(axis=1),
            feature_labels,
            layer_labels,
            f"{method}: coefficients (mean over KV heads)",
            coefficient_path,
            cmap="viridis",
            center_zero=False,
            x_axis_label="Distance bucket",
            y_axis_label="Layer",
            colorbar_label="Mean nonnegative coefficient",
        )
        written.append(str(coefficient_path))

        winning_path = output / f"winning_fraction_mean_head_{method}.png"
        _save_heatmap(
            plt,
            fitted.winning_fraction[method].mean(axis=1),
            feature_labels,
            layer_labels,
            f"{method}: winning bucket fraction (mean over KV heads)",
            winning_path,
            cmap="magma",
            center_zero=False,
            x_axis_label="Distance bucket",
            y_axis_label="Layer",
            colorbar_label="Fraction selected by hard max",
        )
        written.append(str(winning_path))

    for bin_count in evaluator.quantile_bins:
        labels = importance_quantile_labels(bin_count)
        width = f"{100 / bin_count:g}pct"
        for method in evaluator.method_names:
            path = output / f"confusion_{width}_{method}.png"
            _save_heatmap(
                plt,
                evaluator.normalized_confusion(bin_count, method),
                labels,
                labels,
                f"{method}: true (rows) vs predicted (columns), {width} bins",
                path,
                cmap="Blues",
                center_zero=False,
                x_axis_label="Predicted importance quantile (least → most important)",
                y_axis_label="True importance quantile (least → most important)",
                colorbar_label="Row-normalized fraction",
            )
            written.append(str(path))

        for method in fitted.coefficients:
            delta = evaluator.normalized_confusion(
                bin_count, method
            ) - evaluator.normalized_confusion(bin_count, baseline)
            path = output / f"confusion_delta_{width}_{method}_minus_{baseline}.png"
            _save_heatmap(
                plt,
                delta,
                labels,
                labels,
                f"Confusion delta: {method} minus {baseline} ({width} bins)",
                path,
                cmap="coolwarm",
                center_zero=True,
                x_axis_label="Predicted importance quantile (least → most important)",
                y_axis_label="True importance quantile (least → most important)",
                colorbar_label="Difference in row-normalized fraction",
            )
            written.append(str(path))
    return written
