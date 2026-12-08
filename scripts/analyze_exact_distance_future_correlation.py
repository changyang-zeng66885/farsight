#!/usr/bin/env python3
"""Pearson correlation of exact-distance reconstruction and future attention.

For each integer distance d (there are no distance buckets), measure

  corr_j(max_{i: |i-j|=d} A_reconstruction[i,j],
         max_{q in answer} A_answer[q,j]).

Reconstruction uses official KVzip's chunk-local normalized attention. Missing
distances at chunk boundaries are excluded, not represented by zero. To avoid
materializing [layers, heads, tokens, distances], answer labels are collected
first, the cache is cropped back to context, and float64 Pearson sufficient
statistics are accumulated while reconstruction chunks are scored.

Visualization is intentionally kept separate in
notebook/visualize_corr_0723.ipynb.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvzip_corr.collector import (  # noqa: E402
    KvzipDistanceCollector,
    _crop_cache,
    _official_qwen3_repeat_input,
    _supports_forward_arg,
    ensure_output_dir,
    load_qwen3,
    model_signature,
    scoring_chunk_ranges,
)
from kvzip_corr.data import encode_query_agnostic_sample, iter_longalign  # noqa: E402


MODEL_PATH = "/root/data-public/huggingface-models/Qwen/Qwen3-4B"
LONGALIGN_PATH = "/root/data-public/huggingface-datasets/THUDM/LongAlign-10k/long.jsonl"
DEFAULT_OUTPUT = str(ROOT / "artifacts/kvzip_exact_distance_correlation")
VISUALIZATION_NOTEBOOK = ROOT / "notebook/visualize_corr_0723.ipynb"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exact-distance KVzip/future-attention Pearson analysis"
    )
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--data", default=LONGALIGN_PATH)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    parser.add_argument("--max-answer-tokens", type=int, default=256)
    parser.add_argument("--query-chunk-size", type=int, default=128)
    parser.add_argument("--kvzip-chunk-size", type=int, default=2000)
    parser.add_argument("--sink-size", type=int, default=32)
    parser.add_argument("--recent-size", type=int, default=512)
    parser.add_argument(
        "--max-distance", type=int, default=None,
        help="Largest exact distance; default: kvzip-chunk-size - 1",
    )
    parser.add_argument(
        "--distance-block-size", type=int, default=128,
        help="Exact distances processed together in a layer hook",
    )
    parser.add_argument(
        "--min-observations-per-distance", type=int, default=256,
        help="Minimum count before an exact distance can enter trend summaries",
    )
    parser.add_argument(
        "--min-distance-support-fraction", type=float, default=1.0,
        help=("Minimum valid-key count relative to d=0; default 1.0 compares "
              "the same candidate population at every summarized distance"),
    )
    parser.add_argument("--gqa-reduce", choices=("max", "mean"), default="max")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    positive = (
        "num_samples", "max_context_tokens", "max_answer_tokens",
        "query_chunk_size", "kvzip_chunk_size", "distance_block_size",
        "min_observations_per_distance",
    )
    for name in positive:
        if int(getattr(args, name)) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if min(args.start_index, args.sink_size, args.recent_size) < 0:
        parser.error("start/sink/recent sizes must be non-negative")
    if args.max_distance is not None and args.max_distance < 0:
        parser.error("--max-distance must be non-negative")
    if not 0.0 <= args.min_distance_support_fraction <= 1.0:
        parser.error("--min-distance-support-fraction must lie in [0, 1]")
    return args


def candidate_indices(context_len: int, sink_size: int, recent_size: int) -> torch.Tensor:
    start = min(sink_size, context_len)
    end = max(start, context_len - recent_size)
    return torch.arange(start, end, dtype=torch.long)


def exact_distance_features(
    selected_attention: torch.Tensor,
    local_key_positions: torch.Tensor,
    distance_start: int,
    distance_end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute max over the at-most-two queries at each exact distance.

    Input attention is [heads, chunk_queries, selected_keys]. Returns features
    [heads, selected_keys, distances] and validity [selected_keys, distances].
    """
    if selected_attention.ndim != 3:
        raise ValueError("selected_attention must be [heads, queries, keys]")
    heads, queries, keys = selected_attention.shape
    if local_key_positions.shape != (keys,):
        raise ValueError("local_key_positions does not match selected keys")
    if not 0 <= distance_start < distance_end:
        raise ValueError("distance interval must be non-empty and non-negative")
    width = distance_end - distance_start
    if keys == 0:
        return (
            selected_attention.new_zeros((heads, 0, width)),
            torch.zeros((0, width), dtype=torch.bool, device=selected_attention.device),
        )

    key_pos = local_key_positions.to(selected_attention.device).reshape(-1, 1)
    distances = torch.arange(
        distance_start, distance_end, device=selected_attention.device
    ).reshape(1, -1)
    query_plus = key_pos + distances
    query_minus = key_pos - distances
    plus_valid = query_plus < queries
    minus_valid = query_minus >= 0
    by_key = selected_attention.permute(0, 2, 1)
    shape = (heads, keys, width)
    plus = torch.gather(
        by_key, 2, query_plus.clamp(0, queries - 1).unsqueeze(0).expand(shape)
    ).masked_fill(~plus_valid.unsqueeze(0), 0.0)
    minus = torch.gather(
        by_key, 2, query_minus.clamp(0, queries - 1).unsqueeze(0).expand(shape)
    ).masked_fill(~minus_valid.unsqueeze(0), 0.0)
    return torch.maximum(plus, minus), plus_valid | minus_valid


class ExactDistanceAccumulator:
    """Float64 sufficient statistics indexed by layer/head/exact distance."""

    NAMES = ("sum_x", "sum_x2", "sum_xy", "sum_y", "sum_y2")
    KVZIP_NAMES = (
        "kvzip_sum_x", "kvzip_sum_x2", "kvzip_sum_xy",
        "kvzip_sum_y", "kvzip_sum_y2",
    )

    def __init__(self, layers: int, heads: int, max_distance: int, block_size: int):
        self.layers = int(layers)
        self.heads = int(heads)
        self.max_distance = int(max_distance)
        self.num_distances = self.max_distance + 1
        self.block_size = int(block_size)
        shape = (self.layers, self.heads, self.num_distances)
        for name in self.NAMES:
            setattr(self, name, np.zeros(shape, dtype=np.float64))
        self.count = np.zeros(self.num_distances, dtype=np.int64)
        baseline_shape = (self.layers, self.heads)
        for name in self.KVZIP_NAMES:
            setattr(self, name, np.zeros(baseline_shape, dtype=np.float64))
        self.kvzip_count = 0

    @torch.no_grad()
    def add_layer_chunk(
        self, layer: int, attention: torch.Tensor, target: torch.Tensor,
        local_key_positions: torch.Tensor,
    ) -> None:
        if attention.ndim != 3 or attention.shape[0] != self.heads:
            raise ValueError("attention shape does not match accumulator")
        if target.shape != (self.heads, attention.shape[-1]):
            raise ValueError("target shape does not match attention")
        device = attention.device
        target64 = target.to(device=device, dtype=torch.float64)
        local = torch.zeros(
            (len(self.NAMES), self.heads, self.num_distances),
            dtype=torch.float64, device=device,
        )
        local_count = (
            torch.zeros(self.num_distances, dtype=torch.int64, device=device)
            if layer == 0 else None
        )
        for start in range(0, self.num_distances, self.block_size):
            end = min(start + self.block_size, self.num_distances)
            features, valid = exact_distance_features(
                attention, local_key_positions, start, end
            )
            x = features.to(torch.float64)
            valid64 = valid.to(torch.float64)
            y = target64.unsqueeze(-1) * valid64.unsqueeze(0)
            local[0, :, start:end] = x.sum(dim=1)
            local[1, :, start:end] = x.square().sum(dim=1)
            local[2, :, start:end] = (x * target64.unsqueeze(-1)).sum(dim=1)
            local[3, :, start:end] = y.sum(dim=1)
            local[4, :, start:end] = y.square().sum(dim=1)
            if local_count is not None:
                local_count[start:end] = valid.sum(dim=0)
        values = local.cpu().numpy()
        for index, name in enumerate(self.NAMES):
            getattr(self, name)[layer] += values[index]
        if local_count is not None:
            self.count += local_count.cpu().numpy()

    @torch.no_grad()
    def add_kvzip_layer_chunk(
        self, layer: int, score: torch.Tensor, target: torch.Tensor,
    ) -> None:
        """Accumulate official KVzip global-max score/target statistics."""
        if score.shape != target.shape or score.shape[0] != self.heads:
            raise ValueError("KVzip score/target shapes do not match")
        score64 = score.to(dtype=torch.float64)
        target64 = target.to(device=score.device, dtype=torch.float64)
        values = torch.stack((
            score64.sum(dim=1),
            score64.square().sum(dim=1),
            (score64 * target64).sum(dim=1),
            target64.sum(dim=1),
            target64.square().sum(dim=1),
        )).cpu().numpy()
        for index, name in enumerate(self.KVZIP_NAMES):
            getattr(self, name)[layer] += values[index]
        if layer == 0:
            self.kvzip_count += int(score.shape[1])

    def kvzip_pearson(self) -> np.ndarray:
        n = float(self.kvzip_count)
        if n <= 1:
            return np.full((self.layers, self.heads), np.nan, dtype=np.float64)
        cov = self.kvzip_sum_xy - self.kvzip_sum_x * self.kvzip_sum_y / n
        var_x = self.kvzip_sum_x2 - np.square(self.kvzip_sum_x) / n
        var_y = self.kvzip_sum_y2 - np.square(self.kvzip_sum_y) / n
        denom = np.sqrt(np.maximum(var_x, 0.0) * np.maximum(var_y, 0.0))
        result = np.full_like(cov, np.nan)
        np.divide(cov, denom, out=result, where=denom > 0)
        return result

    def pearson(self) -> np.ndarray:
        n = self.count.astype(np.float64)[None, None, :]
        safe_n = np.maximum(n, 1.0)
        cov = self.sum_xy - self.sum_x * self.sum_y / safe_n
        var_x = self.sum_x2 - np.square(self.sum_x) / safe_n
        var_y = self.sum_y2 - np.square(self.sum_y) / safe_n
        denom = np.sqrt(np.maximum(var_x, 0.0) * np.maximum(var_y, 0.0))
        result = np.full_like(cov, np.nan)
        np.divide(cov, denom, out=result, where=(denom > 0) & (n > 1))
        return result


class ExactDistanceCollector(KvzipDistanceCollector):
    """Reuse the stable KVzip recomputation hooks without bucket features."""

    def __init__(self, model, accumulator: ExactDistanceAccumulator, gqa_reduce: str):
        # The base class requires bounds; its bucket path is never installed.
        super().__init__(model, (1,), gqa_reduce, "max", "max")
        self.accumulator = accumulator

    def reset_exact(self, context_len: int, indices: torch.Tensor) -> None:
        self._x = self._kvzip_total = self._kvzip_max = self._y_answer = None
        self._clear_streaming_state()
        self._streaming = True
        self._stream_token_indices = indices.cpu().contiguous()
        self._stream_token_indices_device = indices.to(self.device)
        shape = (self.num_layers, self.num_kv_heads, int(indices.numel()))
        self._stream_y = torch.zeros(shape, dtype=torch.float32)
        self._context_len = int(context_len)
        self._scoring_sink_size = 0
        self._answer_query_count = 0
        self._phase = None

    def checkpoint(self) -> tuple[Any, ...]:
        """Snapshot stats so a partially failed sample can be rolled back."""
        return (
            [getattr(self.accumulator, name).copy() for name in self.accumulator.NAMES],
            self.accumulator.count.copy(),
            [getattr(self.accumulator, name).copy() for name in self.accumulator.KVZIP_NAMES],
            int(self.accumulator.kvzip_count),
        )

    def rollback(self, checkpoint: tuple[Any, ...]) -> None:
        values, count, kvzip_values, kvzip_count = checkpoint
        for name, value in zip(self.accumulator.NAMES, values):
            getattr(self.accumulator, name)[...] = value
        self.accumulator.count[...] = count
        for name, value in zip(self.accumulator.KVZIP_NAMES, kvzip_values):
            getattr(self.accumulator, name)[...] = value
        self.accumulator.kvzip_count = kvzip_count

    def _make_exact_repeat_hook(self, layer: int):
        @torch.no_grad()
        def hook(module, args, kwargs, output):
            if self._phase != "repeat":
                return
            if self._stream_y is None or self._stream_token_indices is None:
                raise RuntimeError("exact-distance sample is not initialized")
            attention = self._recompute_kvzip_chunk_attention(module, args, kwargs)
            start, end = self._score_start, self._score_end
            left = int(torch.searchsorted(self._stream_token_indices, start))
            right = int(torch.searchsorted(self._stream_token_indices, end))
            if right <= left:
                return
            local_cpu = self._stream_token_indices[left:right] - start
            local = local_cpu.to(attention.device)
            target = self._stream_y[layer, :, left:right]

            # Official KVzip: max over every GQA query head and every scoring
            # input query, including repeat-prompt queries.
            official_score = attention.amax(dim=1).amax(dim=1).float()
            self.accumulator.add_kvzip_layer_chunk(
                layer, official_score.index_select(1, local), target
            )

            # Exact-distance features exclude prompt queries because those do
            # not have a unique source-context position.
            content = attention[:, :, self._repeat_content_start:, :]
            content = (
                content.amax(dim=1) if self.gqa_reduce == "max"
                else content.mean(dim=1)
            )
            self.accumulator.add_layer_chunk(
                layer, content.index_select(2, local), target, local_cpu
            )
        return hook


@torch.no_grad()
def collect_sample(
    model, tokenizer, collector: ExactDistanceCollector,
    context_ids: list[int], question_ids: list[int], answer_ids: list[int],
    indices: torch.Tensor, prefill_chunk_size: int, kvzip_chunk_size: int,
) -> int:
    """Collect answer labels, restore KVc, then accumulate distance stats."""
    if not context_ids or not question_ids or not answer_ids:
        raise ValueError("context, question prompt, and answer must be non-empty")
    ctx_len = len(context_ids)
    collector.reset_exact(ctx_len, indices)
    supports_pid = _supports_forward_arg(model, "position_ids")
    supports_ltk = _supports_forward_arg(model, "logits_to_keep")
    base_model = model.model
    cache = None

    def forward(ids: list[int], position_start: int, past_cache):
        kwargs: dict[str, Any] = {
            "input_ids": torch.tensor([ids], dtype=torch.long, device=collector.device),
            "past_key_values": past_cache,
            "use_cache": True,
        }
        if supports_pid:
            kwargs["position_ids"] = torch.arange(
                position_start, position_start + len(ids), device=collector.device
            ).unsqueeze(0)
        if supports_ltk:
            kwargs["logits_to_keep"] = 1
        return base_model(**kwargs).past_key_values

    try:
        for start in range(0, ctx_len, prefill_chunk_size):
            cache = forward(context_ids[start:start + prefill_chunk_size], start, cache)

        collector._install_hooks(collector._make_skip_hook)
        try:
            for offset in range(0, len(question_ids), prefill_chunk_size):
                chunk = question_ids[offset:offset + prefill_chunk_size]
                q_start = ctx_len + offset
                collector.prepare_chunk("skip", q_start, len(chunk), q_start + len(chunk))
                cache = forward(chunk, q_start, cache)
        finally:
            collector._remove_hooks()

        answer_start = ctx_len + len(question_ids)
        collector._install_hooks(collector._make_answer_hook)
        try:
            for offset in range(0, len(answer_ids), prefill_chunk_size):
                chunk = answer_ids[offset:offset + prefill_chunk_size]
                q_start = answer_start + offset
                collector.prepare_chunk("answer", q_start, len(chunk), q_start + len(chunk))
                cache = forward(chunk, q_start, cache)
        finally:
            collector._remove_hooks()

        # Reconstruction depends only on KVc; question/answer remain label-only.
        _crop_cache(cache, ctx_len)
        collector._install_hooks(collector._make_exact_repeat_hook)
        try:
            previous_chunk: list[int] | None = None
            for start, end in scoring_chunk_ranges(0, ctx_len, kvzip_chunk_size):
                current_chunk = context_ids[start:end]
                scoring_ids, content_start = _official_qwen3_repeat_input(
                    tokenizer, current_chunk, previous_chunk
                )
                collector.prepare_chunk(
                    "repeat", ctx_len, len(scoring_ids), ctx_len + len(scoring_ids),
                    score_start=start, score_end=end,
                    repeat_content_start=content_start,
                )
                try:
                    cache = forward(scoring_ids, ctx_len, cache)
                finally:
                    if cache is not None:
                        _crop_cache(cache, ctx_len)
                previous_chunk = current_chunk
        finally:
            collector._remove_hooks()
        return collector._answer_query_count
    finally:
        collector._remove_hooks()
        del cache
        collector._clear_streaming_state()
        if collector.device.type == "cuda":
            torch.cuda.empty_cache()


def finite_summary(values: np.ndarray) -> tuple[float, float, float, float, int]:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return math.nan, math.nan, math.nan, math.nan, 0
    return (
        float(finite.mean()), float(np.median(finite)), float(finite.std()),
        float((finite > 0).mean()), int(finite.size),
    )


def summarize_distances(
    pearson: np.ndarray, count: np.ndarray, min_observations: int,
    min_support_fraction: float = 1.0,
) -> list[dict[str, Any]]:
    rows = []
    reference_count = int(count[0]) if count.size else 0
    for distance in range(pearson.shape[-1]):
        mean, median, std, positive, valid = finite_summary(pearson[..., distance])
        support_fraction = (
            float(count[distance] / reference_count) if reference_count > 0 else 0.0
        )
        rows.append({
            "distance": distance,
            "observations": int(count[distance]),
            "support_fraction_vs_distance_0": support_fraction,
            "valid_layer_heads": valid,
            "eligible": int(
                count[distance] >= min_observations
                and support_fraction >= min_support_fraction
                and valid > 0
            ),
            "pearson_mean": mean,
            "pearson_median": median,
            "pearson_std": std,
            "pearson_positive_fraction": positive,
        })
    return rows


def pearson_1d(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() <= 1:
        return math.nan
    x_centered = x[valid] - x[valid].mean()
    y_centered = y[valid] - y[valid].mean()
    denom = math.sqrt(float(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered)))
    return float(np.dot(x_centered, y_centered) / denom) if denom > 0 else math.nan


def kvzip_reference_summary(kvzip_pearson: np.ndarray) -> dict[str, Any]:
    finite = kvzip_pearson[np.isfinite(kvzip_pearson)]
    groups = {}
    for name, start, end in layer_group_definitions(kvzip_pearson.shape[0]):
        values = kvzip_pearson[start:end]
        values = values[np.isfinite(values)]
        groups[name.lower()] = {
            "layer_start": start,
            "layer_end_exclusive": end,
            "pearson_mean": float(values.mean()) if values.size else math.nan,
        }
    return {
        "definition": "official_global_max_over_gqa_heads_and_all_scoring_queries",
        "pearson_mean": float(finite.mean()) if finite.size else math.nan,
        "layer_groups": groups,
    }



def trend_summary(
    pearson: np.ndarray, rows: list[dict[str, Any]],
    kvzip_pearson: np.ndarray | None = None,
) -> dict[str, Any]:
    eligible = np.asarray([bool(row["eligible"]) for row in rows])
    distances = np.arange(len(rows), dtype=np.float64)
    curve = np.asarray([row["pearson_mean"] for row in rows])
    mask = eligible & np.isfinite(curve)
    if mask.sum() > 1:
        slope, intercept = np.polyfit(distances[mask], curve[mask], 1)
        curve_r = pearson_1d(distances[mask], curve[mask])
    else:
        slope = intercept = curve_r = math.nan
    lh_r = np.full(pearson.shape[:2], np.nan)
    lh_slope = np.full(pearson.shape[:2], np.nan)
    for layer in range(pearson.shape[0]):
        for head in range(pearson.shape[1]):
            values = pearson[layer, head]
            local = mask & np.isfinite(values)
            if local.sum() > 1:
                lh_r[layer, head] = pearson_1d(distances[local], values[local])
                lh_slope[layer, head] = np.polyfit(distances[local], values[local], 1)[0]
    r_mean, r_median, _, r_positive, r_count = finite_summary(lh_r)
    s_mean, s_median, _, s_positive, s_count = finite_summary(lh_slope)
    result = {
        "eligible_exact_distances": int(mask.sum()),
        "distance_vs_macro_mean_correlation_pearson": curve_r,
        "macro_mean_linear_slope_per_token": float(slope),
        "macro_mean_linear_intercept": float(intercept),
        "layer_head_distance_pearson_mean": r_mean,
        "layer_head_distance_pearson_median": r_median,
        "layer_head_distance_pearson_positive_fraction": r_positive,
        "layer_heads_with_valid_distance_pearson": r_count,
        "layer_head_linear_slope_mean_per_token": s_mean,
        "layer_head_linear_slope_median_per_token": s_median,
        "layer_head_positive_slope_fraction": s_positive,
        "layer_heads_with_valid_slope": s_count,
        "layer_groups": layer_group_summary(pearson, mask),
    }
    if kvzip_pearson is not None:
        result["kvzip_reference"] = kvzip_reference_summary(kvzip_pearson)
    return result


def layer_group_definitions(num_layers: int) -> list[tuple[str, int, int]]:
    """Split layers into contiguous low/middle/high thirds."""
    names = ("Low", "Middle", "High")
    groups = []
    for name, indices in zip(names, np.array_split(np.arange(num_layers), 3)):
        if indices.size:
            groups.append((name, int(indices[0]), int(indices[-1]) + 1))
    return groups


def finite_mean(values: np.ndarray, axis) -> np.ndarray:
    """NaN-aware mean without warnings for all-NaN distance slices."""
    count = np.isfinite(values).sum(axis=axis)
    result = np.full(np.asarray(count).shape, np.nan, dtype=np.float64)
    np.divide(np.nansum(values, axis=axis), count, out=result, where=count > 0)
    return result


def layer_group_summary(
    pearson: np.ndarray, eligible: np.ndarray,
) -> dict[str, dict[str, Any]]:
    distances = np.arange(pearson.shape[-1], dtype=np.float64)
    output: dict[str, dict[str, Any]] = {}
    for name, start, end in layer_group_definitions(pearson.shape[0]):
        curve = finite_mean(pearson[start:end], axis=(0, 1))
        mask = eligible & np.isfinite(curve)
        if mask.sum() > 1:
            slope, intercept = np.polyfit(distances[mask], curve[mask], 1)
            distance_r = pearson_1d(distances[mask], curve[mask])
        else:
            slope = intercept = distance_r = math.nan
        output[name.lower()] = {
            "layer_start": start,
            "layer_end_exclusive": end,
            "eligible_exact_distances": int(mask.sum()),
            "mean_exact_distance_pearson": (
                float(curve[mask].mean()) if mask.any() else math.nan
            ),
            "distance_vs_group_mean_correlation_pearson": distance_r,
            "linear_slope_per_token": float(slope),
            "linear_intercept": float(intercept),
        }
    return output


def main() -> None:
    args = parse_args()
    max_distance = min(
        args.kvzip_chunk_size - 1,
        args.kvzip_chunk_size - 1 if args.max_distance is None else args.max_distance,
    )
    output_dir = ensure_output_dir(args.output_dir)
    print("Statistic: Pearson by exact integer distance (no distance buckets)")
    print(f"Exact distances: 0..{max_distance}")
    print(f"Output directory: {output_dir}")
    print(f"Loading model: {args.model}")
    model, tokenizer = load_qwen3(args.model, args.device, args.dtype)
    accumulator = ExactDistanceAccumulator(
        int(model.config.num_hidden_layers), int(model.config.num_key_value_heads),
        max_distance, args.distance_block_size,
    )
    collector = ExactDistanceCollector(model, accumulator, args.gqa_reduce)
    processed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    with collector:
        samples = iter_longalign(args.data, args.start_index, args.num_samples)
        for sample in tqdm(samples, total=args.num_samples, desc="LongAlign"):
            context_len_for_error = None
            checkpoint = collector.checkpoint()
            try:
                encoded = encode_query_agnostic_sample(
                    tokenizer, sample, args.max_context_tokens, args.max_answer_tokens
                )
                context_len_for_error = len(encoded.context_ids)
                indices = candidate_indices(
                    context_len_for_error, args.sink_size, args.recent_size
                )
                if not indices.numel():
                    raise ValueError(
                        f"no candidates: context={context_len_for_error}, "
                        f"sink={args.sink_size}, recent={args.recent_size}"
                    )
                answer_queries = collect_sample(
                    model, tokenizer, collector, encoded.context_ids,
                    encoded.question_prompt_ids, encoded.answer_ids, indices,
                    args.query_chunk_size, args.kvzip_chunk_size,
                )
                row = dict(encoded.metadata)
                row.update({
                    "candidate_start": int(indices[0]),
                    "candidate_end": int(indices[-1]) + 1,
                    "candidate_tokens": int(indices.numel()),
                    "answer_query_count": answer_queries,
                })
                processed.append(row)
            except Exception as exc:
                # Never retain a prefix of a sample after a mid-forward error.
                collector.rollback(checkpoint)
                error = f"{type(exc).__name__}: {exc}"
                skipped.append({**sample.identity(), "error": error})
                print(
                    f"ERROR: sample={sample.source_index}, "
                    f"context_tokens={context_len_for_error}, {error}", flush=True,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if args.strict:
                    raise

    if not processed:
        raise RuntimeError("No samples were processed successfully")
    pearson = accumulator.pearson()
    kvzip_pearson = accumulator.kvzip_pearson()
    rows = summarize_distances(
        pearson, accumulator.count, args.min_observations_per_distance,
        args.min_distance_support_fraction,
    )
    trend = trend_summary(pearson, rows, kvzip_pearson)

    stats_path = output_dir / "exact_distance_correlation_stats.npz"
    np.savez_compressed(
        stats_path, pearson=pearson, count=accumulator.count,
        sum_x=accumulator.sum_x, sum_x2=accumulator.sum_x2,
        sum_xy=accumulator.sum_xy, sum_y=accumulator.sum_y,
        sum_y2=accumulator.sum_y2,
        kvzip_pearson=kvzip_pearson,
        kvzip_count=np.asarray(accumulator.kvzip_count, dtype=np.int64),
        kvzip_sum_x=accumulator.kvzip_sum_x,
        kvzip_sum_x2=accumulator.kvzip_sum_x2,
        kvzip_sum_xy=accumulator.kvzip_sum_xy,
        kvzip_sum_y=accumulator.kvzip_sum_y,
        kvzip_sum_y2=accumulator.kvzip_sum_y2,
        distances=np.arange(accumulator.num_distances, dtype=np.int64),
    )
    summary_path = output_dir / "summary_by_exact_distance.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    trend_path = output_dir / "trend_summary.json"
    trend_path.write_text(json.dumps(trend, indent=2), encoding="utf-8")

    metadata = {
        "schema_version": 1,
        "task": "kvzip_exact_distance_future_attention_pearson",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(Path(args.model).resolve()),
        "model": model_signature(model),
        "data_path": str(Path(args.data).resolve()),
        "split": {"start_index": args.start_index, "num_samples": args.num_samples},
        "processed_samples": len(processed),
        "skipped_samples": skipped,
        "samples": processed,
        "definition": {
            "distance": "exact_integer_abs_query_minus_key; no_distance_buckets",
            "feature": "max_attention_over_queries_at_exact_distance",
            "target": "max_answer_attention_over_answer_queries",
            "missing_distance_handling": "excluded_not_zero_filled",
            "attention": "official_kvzip_chunk_local_softmax",
            "kvzip_reference": (
                "max_over_gqa_heads_and_all_scoring_input_queries_including_prompt"
            ),
            "repeat_prompt_queries_in_distance_feature": False,
            "question_used_in_eviction_feature": False,
            "answer_used_in_eviction_feature": False,
            "execution_reordering": (
                "answer labels first; cache cropped to context before independent "
                "query-agnostic reconstruction scoring"
            ),
        },
        "parameters": {**vars(args), "effective_max_distance": max_distance},
        "trend": trend,
        "outputs": {
            "stats_npz": str(stats_path), "summary_csv": str(summary_path),
            "trend_json": str(trend_path),
        },
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    for path in (stats_path, summary_path, trend_path, metadata_path):
        print(f"Saved {path}")
    print("Trend summary:")
    print(json.dumps(trend, indent=2))
    print(f"Visualization notebook: {VISUALIZATION_NOTEBOOK}")


if __name__ == "__main__":
    main()
