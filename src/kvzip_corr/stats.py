from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


def build_features(
    x: torch.Tensor,
    kvzip_total: torch.Tensor | None = None,
    kvzip_max: torch.Tensor | None = None,
) -> torch.Tensor:
    """Append distance features' total, official-attention total, and KVzip max.

    ``kvzip_total`` is collected independently because it includes repeat-prompt
    queries, which intentionally do not appear in distance buckets.  The fallback
    keeps this helper usable with legacy tensors, but new collection calls must
    provide the explicit value.
    """
    total = x.sum(dim=-1) if kvzip_total is None else kvzip_total
    features = [x, total.unsqueeze(-1)]
    if kvzip_max is not None:
        features.append(kvzip_max.unsqueeze(-1))
    return torch.cat(features, dim=-1)

@dataclass
class PearsonResult:
    pearson: np.ndarray
    count: int | np.ndarray
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray


class CorrelationAccumulator:
    """Exact Pearson sufficient statistics for (layer, kv_head, feature) correlations."""

    def __init__(self, num_layers: int, num_kv_heads: int, num_features: int) -> None:
        shape = (num_layers, num_kv_heads, num_features)
        head_shape = (num_layers, num_kv_heads)
        self.sum_x = np.zeros(shape, dtype=np.float64)
        self.sum_x2 = np.zeros(shape, dtype=np.float64)
        self.sum_xy = np.zeros(shape, dtype=np.float64)
        self.sum_y = np.zeros(head_shape, dtype=np.float64)
        self.sum_y2 = np.zeros(head_shape, dtype=np.float64)
        self.count = 0

    @torch.no_grad()
    def add(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        kvzip_total: torch.Tensor | None = None,
        kvzip_max: torch.Tensor | None = None,
    ) -> int:
        if x.ndim != 4 or y.ndim != 3:
            raise ValueError(
                f"expected x=[layers, heads, tokens, features], y=[layers, heads, tokens]"
            )
        if x.shape[:3] != y.shape:
            raise ValueError(f"x/y shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}")
        features = build_features(x, kvzip_total, kvzip_max).double()
        target = y.double()
        rows = int(target.shape[-1])
        if rows <= 0:
            return 0

        self.sum_x += features.sum(dim=2).cpu().numpy()
        self.sum_x2 += features.square().sum(dim=2).cpu().numpy()
        self.sum_xy += (features * target.unsqueeze(-1)).sum(dim=2).cpu().numpy()
        self.sum_y += target.sum(dim=2).cpu().numpy()
        self.sum_y2 += target.square().sum(dim=2).cpu().numpy()
        self.count += rows
        return rows

    def pearson(self) -> PearsonResult:
        if self.count <= 1:
            raise ValueError("at least two rows are required for correlation")
        count = float(self.count)
        y_sum = self.sum_y[..., None]
        y2_sum = self.sum_y2[..., None]
        cov = self.sum_xy - self.sum_x * y_sum / count
        var_x = self.sum_x2 - self.sum_x * self.sum_x / count
        var_y = y2_sum - y_sum * y_sum / count
        denom = np.sqrt(np.maximum(var_x, 0.0) * np.maximum(var_y, 0.0))
        pearson = np.full_like(cov, np.nan, dtype=np.float64)
        np.divide(cov, denom, out=pearson, where=denom > 0)
        x_mean = self.sum_x / count
        y_mean = self.sum_y / count
        x_std = np.sqrt(np.maximum(var_x / max(self.count - 1, 1), 0.0))
        y_std = np.sqrt(
            np.maximum(self.sum_y2 - self.sum_y * self.sum_y / count, 0.0)
            / max(self.count - 1, 1)
        )
        return PearsonResult(
            pearson=pearson,
            count=self.count,
            x_mean=x_mean,
            x_std=x_std,
            y_mean=y_mean,
            y_std=y_std,
        )


class SpearmanReservoir:
    """Uniform token-row reservoir for approximate Spearman correlation."""

    def __init__(
        self,
        capacity: int,
        num_layers: int,
        num_kv_heads: int,
        num_features: int,
        seed: int = 42,
    ) -> None:
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity = int(capacity)
        self.x = np.empty(
            (capacity, num_layers, num_kv_heads, num_features), dtype=np.float32
        )
        self.y = np.empty((capacity, num_layers, num_kv_heads), dtype=np.float32)
        self.filled = 0
        self.total_rows = 0
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def add(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        kvzip_total: torch.Tensor | None = None,
        kvzip_max: torch.Tensor | None = None,
    ) -> None:
        if self.capacity == 0:
            self.total_rows += int(y.shape[-1])
            return
        features = (
            build_features(x, kvzip_total, kvzip_max)
            .permute(2, 0, 1, 3).contiguous().float().cpu().numpy()
        )
        target = y.permute(2, 0, 1).contiguous().float().cpu().numpy()
        for row in range(features.shape[0]):
            row_index = self.total_rows
            self.total_rows += 1
            if self.filled < self.capacity:
                slot = self.filled
                self.filled += 1
            else:
                slot = int(self.rng.integers(0, row_index + 1))
                if slot >= self.capacity:
                    continue
            self.x[slot] = features[row]
            self.y[slot] = target[row]

    def spearman(self) -> np.ndarray:
        if self.filled <= 2:
            return np.full(self.x.shape[1:], np.nan, dtype=np.float64)
        x = self.x[: self.filled]
        y = self.y[: self.filled]
        layers, heads, features = x.shape[1], x.shape[2], x.shape[3]
        output = np.full((layers, heads, features), np.nan, dtype=np.float64)
        for layer in range(layers):
            for head in range(heads):
                y_rank = rankdata_average(y[:, layer, head].astype(np.float64))
                for feature in range(features):
                    x_rank = rankdata_average(x[:, layer, head, feature].astype(np.float64))
                    output[layer, head, feature] = pearson_1d(x_rank, y_rank)
        return output


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """Average-rank equivalent of scipy.stats.rankdata(method='average')."""
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        average_rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = average_rank
        start = end
    return ranks


def pearson_1d(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.size <= 1:
        return float("nan")
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = np.sqrt(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered))
    if denom <= 0:
        return float("nan")
    return float(np.dot(x_centered, y_centered) / denom)


def summarize_by_feature(
    feature_labels: list[str],
    pearson: np.ndarray,
    spearman: np.ndarray | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for feature_index, label in enumerate(feature_labels):
        p_values = pearson[..., feature_index]
        row: dict[str, Any] = {
            "feature_index": feature_index,
            "feature_label": label,
            "pearson_mean": _nanmean(p_values),
            "pearson_median": _nanmedian(p_values),
            "pearson_positive_fraction": _positive_fraction(p_values),
        }
        if spearman is not None and spearman.size > 0:
            s_values = spearman[..., feature_index]
            row.update(
                {
                    "spearman_sampled_mean": _nanmean(s_values),
                    "spearman_sampled_median": _nanmedian(s_values),
                    "spearman_sampled_positive_fraction": _positive_fraction(s_values),
                }
            )
        rows.append(row)
    return rows


def _nanmean(values: np.ndarray) -> float:
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def _nanmedian(values: np.ndarray) -> float:
    return float(np.nanmedian(values)) if np.isfinite(values).any() else float("nan")


def _positive_fraction(values: np.ndarray) -> float:
    finite = np.isfinite(values)
    if not finite.any():
        return float("nan")
    return float((values[finite] > 0).mean())
