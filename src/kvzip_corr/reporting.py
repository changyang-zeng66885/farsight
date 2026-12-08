from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .evaluation import RecallEvaluator, quantile_labels
from .fitting import (
    BASELINE_KVZIP_MAX,
    BASELINE_KVZIP_TOTAL,
    FittedNNLS,
    NNLS_DISTANCE,
    NNLS_PLUS_KVZIP_MAX,
    NNLS_PLUS_KVZIP_TOTAL,
)


def importance_quantile_labels(bin_count: int) -> list[str]:
    labels = quantile_labels(bin_count)
    labels[0] += "\n(least important)"
    labels[-1] += "\n(most important)"
    return labels


def write_dict_rows(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_coefficients_csv(
    path: str | Path,
    fitted: FittedNNLS,
    feature_labels: list[str],
) -> None:
    rows: list[dict[str, Any]] = []
    for method, coefficients in fitted.coefficients.items():
        layers, heads, features = coefficients.shape
        if features != len(feature_labels):
            raise ValueError("coefficient feature count does not match labels")
        for layer in range(layers):
            for head in range(heads):
                for feature, label in enumerate(feature_labels):
                    rows.append(
                        {
                            "method": method,
                            "layer": layer,
                            "kv_head": head,
                            "feature_index": feature,
                            "feature_label": label,
                            "coefficient": float(coefficients[layer, head, feature]),
                            "training_feature_l2_norm": float(
                                fitted.feature_norms[layer, head, feature]
                            ),
                        }
                    )
    write_dict_rows(path, rows)


def write_confusion_csvs(output_dir: str | Path, evaluator: RecallEvaluator) -> list[str]:
    output = Path(output_dir)
    paths: list[str] = []
    for bin_count in evaluator.quantile_bins:
        labels = quantile_labels(bin_count)
        width = f"{100 / bin_count:g}pct"
        for method in evaluator.method_names:
            matrix = evaluator.normalized_confusion(bin_count, method)
            path = output / f"confusion_{width}_{method}.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["TRUE importance quantile (rows) \\ PREDICTED importance quantile (columns)", *labels, "SUM"])
                for label, row in zip(labels, matrix):
                    writer.writerow([label, *[float(value) for value in row], float(row.sum())])
                writer.writerow(
                    ["SUM", *[float(value) for value in matrix.sum(axis=0)], ""]
                )
            paths.append(str(path))
    return paths


def write_nnls_visualizations(
    output_dir: str | Path,
    feature_labels: list[str],
    fitted: FittedNNLS,
    evaluator: RecallEvaluator,
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    written: list[str] = []
    layer_labels = [
        f"L{index}" for index in range(next(iter(fitted.coefficients.values())).shape[0])
    ]

    for method, coefficients in fitted.coefficients.items():
        matrix = coefficients.mean(axis=1)
        path = output / f"coefficients_mean_head_{method}.png"
        _save_heatmap(
            plt,
            matrix,
            feature_labels,
            layer_labels,
            f"{method}: NNLS coefficients (mean over KV heads)",
            path,
            cmap="viridis",
            center_zero=False,
            x_axis_label="Distance bucket",
            y_axis_label="Layer",
            colorbar_label="Mean NNLS coefficient",
        )
        written.append(str(path))

    # Confusion heatmaps for both the requested 20%-wide and 5%-wide analyses.
    for bin_count in evaluator.quantile_bins:
        labels = importance_quantile_labels(bin_count)
        width = f"{100 / bin_count:g}pct"
        for method in evaluator.method_names:
            matrix = evaluator.normalized_confusion(bin_count, method)
            path = output / f"confusion_{width}_{method}.png"
            _save_heatmap(
                plt,
                matrix,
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

    comparisons = (
        (NNLS_DISTANCE, BASELINE_KVZIP_MAX),
        (NNLS_PLUS_KVZIP_MAX, BASELINE_KVZIP_MAX),
        (NNLS_PLUS_KVZIP_TOTAL, BASELINE_KVZIP_TOTAL),
    )
    for bin_count in evaluator.quantile_bins:
        labels = importance_quantile_labels(bin_count)
        width = f"{100 / bin_count:g}pct"
        for method, baseline in comparisons:
            delta = (
                evaluator.normalized_confusion(bin_count, method)
                - evaluator.normalized_confusion(bin_count, baseline)
            )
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


def _save_heatmap(
    plt,
    matrix: np.ndarray,
    x_labels: list[str],
    y_labels: list[str],
    title: str,
    path: Path,
    *,
    cmap: str,
    center_zero: bool,
    x_axis_label: str = "",
    y_axis_label: str = "",
    colorbar_label: str = "",
) -> None:
    matrix = np.asarray(matrix, dtype=np.float64)
    finite = matrix[np.isfinite(matrix)]
    if center_zero:
        limit = max(float(np.abs(finite).max()) if finite.size else 0.0, 1e-12)
        vmin, vmax = -limit, limit
    else:
        vmin = 0.0
        vmax = max(float(finite.max()) if finite.size else 0.0, 1e-12)

    rows, columns = matrix.shape
    fig_width = max(8.0, min(24.0, 0.6 * columns + 3.5))
    fig_height = max(6.0, min(22.0, 0.42 * rows + 3.0))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    image = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title)
    ax.set_xlabel(x_axis_label)
    ax.set_ylabel(y_axis_label)
    ax.set_xticks(np.arange(columns))
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(np.arange(rows))
    ax.set_yticklabels(y_labels, fontsize=7)
    font_size = max(3.5, min(7.0, 100.0 / max(rows, columns)))
    threshold = 0.55 * max(abs(vmin), abs(vmax))
    for row in range(rows):
        for column in range(columns):
            value = matrix[row, column]
            if np.isfinite(value):
                color = "white" if abs(value) >= threshold else "black"
                ax.text(
                    column,
                    row,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    fontsize=font_size,
                    color=color,
                )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    if colorbar_label:
        colorbar.set_label(colorbar_label)
    fig.savefig(path, dpi=200)
    plt.close(fig)
