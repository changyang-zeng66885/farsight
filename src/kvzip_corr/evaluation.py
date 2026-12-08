from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class SampleOverlap:
    source_index: int
    method: str
    selected_pairs: int
    overlap_pairs: int
    overlap: float


@dataclass(frozen=True)
class SampleExtremeOverlap:
    source_index: int
    method: str
    top_fraction: float
    selected_pairs: int
    overlap_pairs: int
    overlap: float


def resolve_kv_budgets(
    total_budget: int,
    sink_size: int,
    recent_size: int,
    candidate_budget: int | None = None,
) -> tuple[int, int]:
    """Return ``(candidate_budget, total_budget)`` per layer/KV head.

    ``total_budget`` includes the unconditional sink and recent regions. The
    optional candidate value preserves reproducibility for historical runs that
    specified an evictable-only budget.
    """
    if sink_size < 0 or recent_size < 0:
        raise ValueError("sink_size and recent_size must be non-negative")
    unconditional = sink_size + recent_size
    if candidate_budget is not None:
        if candidate_budget <= 0:
            raise ValueError("candidate_budget must be positive")
        return int(candidate_budget), int(candidate_budget + unconditional)
    if total_budget <= unconditional:
        raise ValueError("total_budget must exceed sink_size + recent_size")
    return int(total_budget - unconditional), int(total_budget)


class RecallEvaluator:
    """Accumulate held-out global overlap and rank-quantile confusion tables."""

    def __init__(
        self,
        method_names: Sequence[str],
        kv_budget: int,
        quantile_bins: Sequence[int] = (5, 20),
        extreme_fractions: Sequence[float] = (0.001, 0.01),
    ) -> None:
        if not method_names:
            raise ValueError("at least one method is required")
        if kv_budget <= 0:
            raise ValueError("kv_budget must be positive")
        bins = tuple(int(value) for value in quantile_bins)
        if not bins or any(value <= 1 for value in bins):
            raise ValueError("quantile bin counts must be greater than one")
        fractions = tuple(dict.fromkeys(float(value) for value in extreme_fractions))
        if not fractions or any(not 0.0 < value < 1.0 for value in fractions):
            raise ValueError(
                "extreme overlap fractions must lie strictly between 0 and 1"
            )
        self.method_names = tuple(method_names)
        self.kv_budget = int(kv_budget)
        self.quantile_bins = bins
        self.extreme_fractions = fractions
        self.intersections = {name: 0 for name in self.method_names}
        self.oracle_sizes = {name: 0 for name in self.method_names}
        self.sample_overlaps: list[SampleOverlap] = []
        self.extreme_intersections = {
            fraction: {name: 0 for name in self.method_names}
            for fraction in fractions
        }
        self.extreme_oracle_sizes = {
            fraction: {name: 0 for name in self.method_names}
            for fraction in fractions
        }
        self.sample_extreme_overlaps: list[SampleExtremeOverlap] = []
        self.confusion_counts = {
            bin_count: {
                name: np.zeros((bin_count, bin_count), dtype=np.int64)
                for name in self.method_names
            }
            for bin_count in bins
        }
        self.samples = 0
        self.total_pairs = 0

    @torch.no_grad()
    def add(
        self,
        source_index: int,
        oracle: torch.Tensor,
        predictions: Mapping[str, torch.Tensor],
    ) -> None:
        missing = [name for name in self.method_names if name not in predictions]
        if missing:
            raise ValueError(f"missing predictions for methods: {missing}")
        if oracle.ndim != 3:
            raise ValueError("oracle must have shape [layers, heads, tokens]")
        layers, heads, tokens = oracle.shape
        if tokens <= 0:
            raise ValueError("oracle has no candidate tokens")

        oracle_flat = _as_finite_flat_numpy(oracle, "oracle")
        pair_budget = min(self.kv_budget, tokens) * layers * heads
        oracle_top = topk_indices(oracle_flat, pair_budget)
        oracle_mask = np.zeros(oracle_flat.size, dtype=np.bool_)
        oracle_mask[oracle_top] = True
        true_bins = {
            bin_count: equal_count_quantile_bins(oracle_flat, bin_count)
            for bin_count in self.quantile_bins
        }
        extreme_oracle_masks: dict[float, np.ndarray] = {}
        extreme_pair_counts: dict[float, int] = {}
        for fraction in self.extreme_fractions:
            count = min(
                oracle_flat.size,
                max(1, int(np.ceil(oracle_flat.size * fraction))),
            )
            mask = np.zeros(oracle_flat.size, dtype=np.bool_)
            mask[topk_indices(oracle_flat, count)] = True
            extreme_oracle_masks[fraction] = mask
            extreme_pair_counts[fraction] = count

        for name in self.method_names:
            prediction = predictions[name]
            if prediction.shape != oracle.shape:
                raise ValueError(
                    f"prediction {name} shape {tuple(prediction.shape)} "
                    f"does not match oracle {tuple(oracle.shape)}"
                )
            predicted_flat = _as_finite_flat_numpy(prediction, name)
            selected = topk_indices(predicted_flat, pair_budget)
            overlap_pairs = int(oracle_mask[selected].sum())
            overlap = overlap_pairs / pair_budget
            self.intersections[name] += overlap_pairs
            self.oracle_sizes[name] += pair_budget
            self.sample_overlaps.append(
                SampleOverlap(
                    source_index=int(source_index),
                    method=name,
                    selected_pairs=pair_budget,
                    overlap_pairs=overlap_pairs,
                    overlap=float(overlap),
                )
            )

            for fraction in self.extreme_fractions:
                count = extreme_pair_counts[fraction]
                extreme_selected = topk_indices(predicted_flat, count)
                extreme_overlap_pairs = int(
                    extreme_oracle_masks[fraction][extreme_selected].sum()
                )
                self.extreme_intersections[fraction][name] += extreme_overlap_pairs
                self.extreme_oracle_sizes[fraction][name] += count
                self.sample_extreme_overlaps.append(
                    SampleExtremeOverlap(
                        source_index=int(source_index),
                        method=name,
                        top_fraction=float(fraction),
                        selected_pairs=count,
                        overlap_pairs=extreme_overlap_pairs,
                        overlap=float(extreme_overlap_pairs / count),
                    )
                )

            for bin_count in self.quantile_bins:
                predicted_bins = equal_count_quantile_bins(predicted_flat, bin_count)
                np.add.at(
                    self.confusion_counts[bin_count][name],
                    (true_bins[bin_count], predicted_bins),
                    1,
                )

        self.samples += 1
        self.total_pairs += int(oracle_flat.size)

    def overlap_summary(self) -> list[dict[str, float | int | str]]:
        rows: list[dict[str, float | int | str]] = []
        for name in self.method_names:
            values = np.asarray(
                [row.overlap for row in self.sample_overlaps if row.method == name],
                dtype=np.float64,
            )
            denominator = self.oracle_sizes[name]
            rows.append(
                {
                    "method": name,
                    "eval_samples": int(values.size),
                    "selected_pairs_total": int(denominator),
                    "overlap_pairs_total": int(self.intersections[name]),
                    "global_overlap_micro": (
                        float(self.intersections[name] / denominator)
                        if denominator else float("nan")
                    ),
                    "global_overlap_mean": (
                        float(values.mean()) if values.size else float("nan")
                    ),
                    "global_overlap_std": (
                        float(values.std(ddof=1)) if values.size > 1 else 0.0
                    ),
                }
            )
        return rows

    def extreme_overlap_summary(self) -> list[dict[str, float | int | str]]:
        rows: list[dict[str, float | int | str]] = []
        for fraction in self.extreme_fractions:
            for name in self.method_names:
                sample_rows = [
                    row
                    for row in self.sample_extreme_overlaps
                    if row.method == name and row.top_fraction == fraction
                ]
                values = np.asarray(
                    [row.overlap for row in sample_rows], dtype=np.float64
                )
                denominator = self.extreme_oracle_sizes[fraction][name]
                intersection = self.extreme_intersections[fraction][name]
                rows.append(
                    {
                        "method": name,
                        "top_fraction": float(fraction),
                        "top_percent": float(100.0 * fraction),
                        "eval_samples": int(values.size),
                        "selected_pairs_total": int(denominator),
                        "overlap_pairs_total": int(intersection),
                        "overlap_micro": (
                            float(intersection / denominator)
                            if denominator
                            else float("nan")
                        ),
                        "overlap_mean": (
                            float(values.mean()) if values.size else float("nan")
                        ),
                        "overlap_std": (
                            float(values.std(ddof=1)) if values.size > 1 else 0.0
                        ),
                    }
                )
        return rows

    def normalized_confusion(self, bin_count: int, method: str) -> np.ndarray:
        counts = self.confusion_counts[bin_count][method]
        row_sums = counts.sum(axis=1, keepdims=True)
        output = np.zeros_like(counts, dtype=np.float64)
        np.divide(counts, row_sums, out=output, where=row_sums > 0)
        return output


def topk_indices(values: np.ndarray, k: int) -> np.ndarray:
    """Return deterministic top-k indices without a full sort."""
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError("topk_indices expects one-dimensional values")
    if not 0 < k <= values.size:
        raise ValueError(f"k must be in [1, {values.size}], got {k}")
    if k == values.size:
        return np.arange(values.size, dtype=np.int64)
    # argpartition is deterministic for a fixed NumPy build. Sort the selected
    # subset by score then index so output files are stable even when scores tie.
    selected = np.argpartition(values, values.size - k)[-k:]
    order = np.lexsort((selected, -values[selected]))
    return selected[order]


def equal_count_quantile_bins(values: np.ndarray, bin_count: int) -> np.ndarray:
    """Assign equally sized rank bins, from least to most important.

    Stable sorting makes ties deterministic.  Every item is assigned exactly
    once and bin sizes differ by at most one, avoiding ambiguous percentile
    boundaries when attention scores contain many ties or zeros.
    """
    values = np.asarray(values)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("quantile binning expects a non-empty vector")
    if bin_count <= 1:
        raise ValueError("bin_count must be greater than one")
    order = np.argsort(values, kind="stable")
    rank_bins = np.minimum(
        np.arange(values.size, dtype=np.int64) * bin_count // values.size,
        bin_count - 1,
    )
    output = np.empty(values.size, dtype=np.int64)
    output[order] = rank_bins
    return output


def quantile_labels(bin_count: int) -> list[str]:
    width = 100.0 / bin_count
    labels: list[str] = []
    for index in range(bin_count):
        lower = index * width
        upper = (index + 1) * width
        labels.append(f"{lower:g}-{upper:g}%")
    return labels


def _as_finite_flat_numpy(tensor: torch.Tensor, name: str) -> np.ndarray:
    values = tensor.detach().float().cpu().numpy().reshape(-1)
    if not np.isfinite(values).all():
        bad = int((~np.isfinite(values)).sum())
        raise ValueError(f"{name} contains {bad} non-finite scores")
    return values
