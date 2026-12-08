from __future__ import annotations

from pathlib import Path

import numpy as np


def write_visualizations(
    output_dir: str | Path,
    feature_labels: list[str],
    pearson: np.ndarray,
    spearman: np.ndarray | None,
    x_mean: np.ndarray,
) -> list[str]:
    """Create compact summary figures and return written paths.

    Generates:
    - pearson_by_layer_feature.png: layer × feature Pearson heatmap
    - spearman_by_layer_feature.png: layer × feature Spearman heatmap
    - mean_correlation_by_feature.png: feature-level bar chart
    - best_distance_bucket_minus_kvzip_max.png: best individual bucket minus kvzip_max delta
    - mean_repeat_attention_mass_by_bucket.png: feature mass by distance bucket
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    layer_labels = [f"L{idx}" for idx in range(pearson.shape[0])]
    head_labels = [f"H{idx}" for idx in range(pearson.shape[1])]

    # --- Pearson heatmap: layer × feature ---
    pearson_layer = _nanmean_axis(pearson, axis=1)
    path = output / "pearson_by_layer_feature.png"
    _save_heatmap(
        plt, pearson_layer, feature_labels, layer_labels,
        "Pearson (mean over KV heads): distance-bucket repeat attn vs answer attn",
        path, vmin=-1.0, vmax=1.0, cmap="coolwarm",
    )
    written.append(str(path))

    # --- Spearman heatmap: layer × feature ---
    if spearman is not None and spearman.size > 0:
        spearman_layer = _nanmean_axis(spearman, axis=1)
        path = output / "spearman_by_layer_feature.png"
        _save_heatmap(
            plt, spearman_layer, feature_labels, layer_labels,
            "Spearman (mean over KV heads): distance-bucket repeat attn vs answer attn",
            path, vmin=-1.0, vmax=1.0, cmap="coolwarm",
        )
        written.append(str(path))

    # --- Feature-level bar chart ---
    path = output / "mean_correlation_by_feature.png"
    _save_feature_bar_chart(plt, path, feature_labels, pearson, spearman)
    written.append(str(path))

    # --- KVzip comparison: best distance bucket vs official kvzip_max ---
    n_features = pearson.shape[-1]
    kvzip_max_idx = _find_feature_index(feature_labels, "kvzip_max")
    if kvzip_max_idx >= 0 and n_features >= 2:
        kvzip_max = pearson[..., kvzip_max_idx]
        # Distance buckets precede the two global features.
        bucket_indices = list(range(_find_feature_index(feature_labels, "kvzip_total")))
        if bucket_indices:
            best_bucket = _nanmax_axis(pearson[..., bucket_indices], axis=-1)
            delta = best_bucket - kvzip_max
            path = output / "best_distance_bucket_minus_kvzip_max.png"
            _save_heatmap(
                plt, delta, head_labels, layer_labels,
                "Best distance bucket Pearson minus kvzip_max Pearson",
                path, vmin=-0.5, vmax=0.5, cmap="coolwarm",
            )
            written.append(str(path))

    # --- Feature mass by distance bucket ---
    bucket_labels_only = [lbl for lbl in feature_labels
                          if lbl not in ("kvzip_total", "kvzip_max")]
    if bucket_labels_only and x_mean.shape[-1] >= len(bucket_labels_only):
        bucket_means = _nanmean_axis(
            x_mean[..., :len(bucket_labels_only)], axis=(0, 1)
        )
        path = output / "mean_repeat_attention_mass_by_bucket.png"
        _save_mass_bar_chart(plt, path, bucket_labels_only, bucket_means)
        written.append(str(path))

    return written


def _find_feature_index(feature_labels: list[str], target: str) -> int:
    """Return a feature index, or -1 when the requested feature is absent."""
    for index, label in enumerate(feature_labels):
        if label == target:
            return index
    return -1


# ── Plotting helpers ────────────────────────────────────────────────────────


def _save_heatmap(
    plt, matrix: np.ndarray, x_labels: list[str], y_labels: list[str],
    title: str, path: Path, vmin: float, vmax: float, cmap: str,
) -> None:
    n_rows, n_cols = matrix.shape

    # Scale figure size to keep cell text readable
    width = max(10.0, min(24.0, 0.65 * n_cols + 3.0))
    height = max(6.0, min(22.0, 0.38 * n_rows + 2.8))
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    im = ax.imshow(
        matrix, aspect="auto", interpolation="nearest",
        cmap=cmap, vmin=vmin, vmax=vmax,
    )
    ax.set_title(title)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Layer")
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(y_labels, fontsize=8)

    # Annotate each cell with its value
    font_size = max(4.5, min(7.5, 120.0 / max(n_rows, n_cols)))
    for row in range(n_rows):
        for col in range(n_cols):
            val = matrix[row, col]
            if np.isfinite(val):
                text = f"{val:.2f}"
                # Choose white or black text for contrast against background
                color = "white" if abs(val) > 0.5 * max(abs(vmin), abs(vmax)) else "black"
                ax.text(col, row, text, ha="center", va="center",
                        fontsize=font_size, color=color,
                        bbox=dict(boxstyle="square,pad=0", fc="none", ec="none"))

    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _save_feature_bar_chart(
    plt, path: Path, feature_labels: list[str],
    pearson: np.ndarray, spearman: np.ndarray | None,
) -> None:
    x = np.arange(len(feature_labels))
    pearson_mean = _nanmean_axis(pearson, axis=(0, 1))
    width = max(9.0, 0.55 * len(feature_labels) + 3.0)
    fig, ax = plt.subplots(figsize=(width, 6.0), constrained_layout=True)
    if spearman is None or spearman.size == 0:
        bars = ax.bar(x, pearson_mean, width=0.72, label="Pearson")
        for bar, val in zip(bars, pearson_mean):
            if np.isfinite(val):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    else:
        spearman_mean = _nanmean_axis(spearman, axis=(0, 1))
        bars1 = ax.bar(x - 0.18, pearson_mean, width=0.36, label="Pearson")
        bars2 = ax.bar(x + 0.18, spearman_mean, width=0.36, label="Spearman sampled")
        for bar, val in zip(bars1, pearson_mean):
            if np.isfinite(val):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=6, rotation=90)
        for bar, val in zip(bars2, spearman_mean):
            if np.isfinite(val):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=6, rotation=90)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title("Mean correlation by feature (all layers/heads)")
    ax.set_ylabel("Correlation")
    ax.set_xticks(x)
    ax.set_xticklabels(feature_labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(-1.0, 1.15)
    ax.legend()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _save_mass_bar_chart(
    plt, path: Path, bucket_labels: list[str], bucket_means: np.ndarray,
) -> None:
    x = np.arange(len(bucket_labels))
    width = max(9.0, 0.55 * len(bucket_labels) + 3.0)
    fig, ax = plt.subplots(figsize=(width, 6.0), constrained_layout=True)
    bars = ax.bar(x, bucket_means)
    for bar, val in zip(bars, bucket_means):
        if np.isfinite(val) and val > 0:
            # Use scientific notation for very small values
            if val < 0.001:
                label = f"{val:.1e}"
            else:
                label = f"{val:.4f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.05,
                    label, ha="center", va="bottom", fontsize=7, rotation=90)
    if np.all(bucket_means > 0):
        ax.set_yscale("log")
    ax.set_title("Mean repeat attention feature mass by distance bucket")
    ax.set_ylabel("Mean feature value per candidate token")
    ax.set_xticks(x)
    ax.set_xticklabels(bucket_labels, rotation=45, ha="right", fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ── Numeric helpers ─────────────────────────────────────────────────────────


def _nanmean_axis(values: np.ndarray, axis: int | tuple[int, ...]) -> np.ndarray:
    finite = np.isfinite(values)
    summed = np.where(finite, values, 0.0).sum(axis=axis)
    counts = finite.sum(axis=axis)
    out = np.full_like(summed, np.nan, dtype=np.float64)
    np.divide(summed, counts, out=out, where=counts > 0)
    return out


def _nanmax_axis(values: np.ndarray, axis: int | tuple[int, ...]) -> np.ndarray:
    finite = np.isfinite(values)
    replaced = np.where(finite, values, -np.inf)
    maxed = replaced.max(axis=axis)
    counts = finite.sum(axis=axis)
    return np.where(counts > 0, maxed, np.nan)
