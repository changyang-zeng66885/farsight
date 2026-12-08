#!/usr/bin/env python3
"""KVzip Distance-Bucket Repeat Attention Correlation Analysis.

Explores whether distance-bucketed repeat attention (KVzip-style) can predict
future answer attention. For each distance bucket d, computes Pearson/Spearman
correlation between:

  Feature  x_{j,d} = SUM/MAX_{i: |i-j| in bucket_d} A_repeat(i, j)
  Label    y_j      = MAX/SUM_{q in answer} A_answer(q, j)

and compares against the official KVzip baseline (kvzip_max = max over
GQA query heads and all queries in each reconstruction input).

Usage:
  conda activate farsight_env
  python scripts/analyze_kvzip_distance_correlation.py \
    --num-samples 10 --max-context-tokens 4096 --device cuda:0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvzip_corr.buckets import (
    bucket_labels,
    distance_bucket_upper_bounds_for_max_context,
    parse_upper_bounds,
)
from kvzip_corr.collector import (
    KvzipDistanceCollector,
    collect_kvzip_attention,
    load_qwen3,
    model_signature,
    release_collected,
    ensure_output_dir,
)
from kvzip_corr.data import encode_query_agnostic_sample, iter_longalign
from kvzip_corr.stats import (
    CorrelationAccumulator,
    SpearmanReservoir,
    summarize_by_feature,
)
from kvzip_corr.visualization import write_visualizations


# ── Defaults ────────────────────────────────────────────────────────────────

MODEL_PATH = "/root/data-public/huggingface-models/Qwen/Qwen3-4B"
LONGALIGN_PATH = "/root/data-public/huggingface-datasets/THUDM/LongAlign-10k/long.jsonl"
DEFAULT_OUTPUT = str(ROOT / "artifacts/kvzip_distance_correlation")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KVzip distance-bucket repeat attention correlation analysis"
    )
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--data", default=LONGALIGN_PATH)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--max-context-tokens", type=int, default=2000,
                        help="Max context tokens (official KVzip default=2000)")
    parser.add_argument("--max-answer-tokens", type=int, default=256)
    parser.add_argument("--query-chunk-size", type=int, default=128,
                        help="Chunk size for prefill forward passes")
    parser.add_argument("--kvzip-chunk-size", type=int, default=2000,
                        help="Context chunk size for official KVzip reconstruction scoring")
    parser.add_argument("--sink-size", type=int, default=32,
                        help="Sink tokens to exclude from correlation")
    parser.add_argument("--recent-size", type=int, default=512,
                        help="Recent tokens to exclude from correlation")
    parser.add_argument("--gqa-reduce", choices=("max", "mean"), default="max")
    parser.add_argument("--feature-reduce", choices=("sum", "max"), default="sum",
                        help="How to aggregate repeat attention into distance buckets")
    parser.add_argument("--target-reduce", choices=("sum", "mean", "max"), default="max",
                        help="How to aggregate answer attention into labels")
    parser.add_argument("--spearman-reservoir-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"),
                        default="bfloat16")
    parser.add_argument("--bucket-upper-bounds", default=None,
                        help="Comma-separated upper bounds; defaults to powers of two")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--strict", action="store_true",
                        help="Fail on errors instead of skipping bad samples")
    return parser.parse_args()


def candidate_span(
    context_len: int, sink_size: int, recent_size: int,
) -> tuple[int, int]:
    start = min(max(sink_size, 0), context_len)
    end = context_len - max(recent_size, 0)
    end = max(start, end)
    return start, end


def build_feature_labels(bounds: tuple[int, ...], include_kvzip_max: bool) -> list[str]:
    labels = bucket_labels(bounds) + ["kvzip_total"]
    if include_kvzip_max:
        labels.append("kvzip_max")
    return labels


def write_correlations_csv(
    path: Path, feature_labels: list[str],
    pearson_result, spearman: np.ndarray | None,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "layer", "kv_head", "feature_index", "feature_label",
            "pearson", "spearman_sampled",
            "count", "x_mean", "x_std", "y_mean", "y_std",
        ])
        layers, heads, features = pearson_result.pearson.shape
        for layer in range(layers):
            for head in range(heads):
                for feature in range(features):
                    writer.writerow([
                        layer, head, feature, feature_labels[feature],
                        float(pearson_result.pearson[layer, head, feature]),
                        "" if spearman is None or spearman.size == 0
                        else float(spearman[layer, head, feature]),
                        pearson_result.count,
                        float(pearson_result.x_mean[layer, head, feature]),
                        float(pearson_result.x_std[layer, head, feature]),
                        float(pearson_result.y_mean[layer, head]),
                        float(pearson_result.y_std[layer, head]),
                    ])


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    preferred = [
        "feature_index", "feature_label",
        "pearson_mean", "pearson_median", "pearson_positive_fraction",
        "spearman_sampled_mean", "spearman_sampled_median",
        "spearman_sampled_positive_fraction",
    ]
    fieldnames = [n for n in preferred if n in fieldnames] + [
        n for n in fieldnames if n not in preferred
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()

    bounds = (
        parse_upper_bounds(args.bucket_upper_bounds)
        if args.bucket_upper_bounds
        else distance_bucket_upper_bounds_for_max_context(args.max_context_tokens)
    )
    include_kvzip_max = True  # Always track for comparison
    feature_labels = build_feature_labels(bounds, include_kvzip_max)

    print(f"Distance buckets: {bounds}")
    print(f"Features ({len(feature_labels)}): {feature_labels}")

    output_dir = ensure_output_dir(args.output_dir)
    print(f"Output directory: {output_dir}")

    # ── Load model ──────────────────────────────────────────────────────
    print(f"\nLoading model: {args.model}")
    model, tokenizer = load_qwen3(args.model, args.device, args.dtype)
    num_layers = int(model.config.num_hidden_layers)
    num_kv_heads = int(model.config.num_key_value_heads)
    print(f"  Layers: {num_layers}, KV heads: {num_kv_heads}")

    # ── Initialize collector, accumulators ──────────────────────────────
    collector = KvzipDistanceCollector(
        model, bounds,
        gqa_reduce=args.gqa_reduce,
        feature_reduce=args.feature_reduce,
        target_reduce=args.target_reduce,
    )

    num_features = len(feature_labels)
    accumulator = CorrelationAccumulator(num_layers, num_kv_heads, num_features)
    reservoir = SpearmanReservoir(
        args.spearman_reservoir_size, num_layers, num_kv_heads, num_features,
        seed=args.seed,
    )

    # ── Process samples ─────────────────────────────────────────────────
    sample_metadata: list[dict[str, Any]] = []
    skipped_samples: list[dict[str, Any]] = []

    with collector:
        samples = iter_longalign(args.data, args.start_index, args.num_samples)
        for sample in tqdm(samples, total=args.num_samples, desc="LongAlign"):
            collected = None
            try:
                encoded = encode_query_agnostic_sample(
                    tokenizer, sample,
                    args.max_context_tokens, args.max_answer_tokens,
                )
                ctx_len = len(encoded.context_ids)
                start, end = candidate_span(ctx_len, args.sink_size, args.recent_size)
                if end <= start:
                    raise ValueError(
                        f"no candidate tokens: context={ctx_len}, "
                        f"sink={args.sink_size}, recent={args.recent_size}"
                    )

                collected = collect_kvzip_attention(
                    model, tokenizer, collector,
                    encoded.context_ids,
                    encoded.question_prompt_ids,
                    encoded.answer_ids,
                    args.query_chunk_size,
                    args.kvzip_chunk_size,
                )

                # Filter candidate tokens
                x_cand = collected.x[:, :, start:end, :]
                kvzip_total_cand = collected.kvzip_total[:, :, start:end]
                kvzip_max_cand = collected.kvzip_max[:, :, start:end]
                y_cand = collected.y_answer[:, :, start:end]

                candidate_rows = accumulator.add(
                    x_cand, y_cand, kvzip_total_cand, kvzip_max_cand,
                )
                reservoir.add(x_cand, y_cand, kvzip_total_cand, kvzip_max_cand)

                metadata = dict(encoded.metadata)
                metadata.update({
                    "candidate_start": start,
                    "candidate_end": end,
                    "candidate_tokens": candidate_rows,
                    "answer_query_count": collected.answer_query_count,
                })
                sample_metadata.append(metadata)
            except Exception as exc:
                skipped = {
                    **sample.identity(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                if args.strict:
                    raise
                skipped_samples.append(skipped)
                print(f"  skipping sample {sample.source_index}: {skipped['error']}",
                      flush=True)
            finally:
                if collected is not None:
                    release_collected(collected)

    if accumulator.count <= 1:
        raise RuntimeError(
            f"Not enough candidate rows ({accumulator.count}) for correlation"
        )

    # ── Compute correlations ────────────────────────────────────────────
    pearson_result = accumulator.pearson()
    if args.spearman_reservoir_size > 0:
        spearman = reservoir.spearman()
    else:
        spearman = None

    summary_rows = summarize_by_feature(feature_labels, pearson_result.pearson, spearman)

    # ── Save outputs ────────────────────────────────────────────────────
    stats_path = output_dir / "correlation_stats.npz"
    np.savez_compressed(
        stats_path,
        pearson=pearson_result.pearson,
        spearman_sampled=np.asarray([]) if spearman is None else spearman,
        x_mean=pearson_result.x_mean,
        x_std=pearson_result.x_std,
        y_mean=pearson_result.y_mean,
        y_std=pearson_result.y_std,
        sum_x=accumulator.sum_x,
        sum_x2=accumulator.sum_x2,
        sum_xy=accumulator.sum_xy,
        sum_y=accumulator.sum_y,
        sum_y2=accumulator.sum_y2,
        count=np.asarray(accumulator.count, dtype=np.int64),
    )
    print(f"Saved {stats_path}")

    correlations_csv = output_dir / "correlations.csv"
    write_correlations_csv(correlations_csv, feature_labels, pearson_result, spearman)
    print(f"Saved {correlations_csv}")

    summary_csv = output_dir / "summary_by_feature.csv"
    write_summary_csv(summary_csv, summary_rows)
    print(f"Saved {summary_csv}")

    figure_paths: list[str] = []
    if not args.no_plots:
        figure_paths = write_visualizations(
            output_dir, feature_labels,
            pearson_result.pearson, spearman, pearson_result.x_mean,
        )
        for p in figure_paths:
            print(f"Saved {p}")

    # ── Metadata ────────────────────────────────────────────────────────
    metadata = {
        "schema_version": 1,
        "task": "kvzip_distance_bucket_correlation",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(Path(args.model).resolve()),
        "model": model_signature(model),
        "data_path": str(Path(args.data).resolve()),
        "split": {"start_index": args.start_index, "num_samples": args.num_samples},
        "processed_samples": len(sample_metadata),
        "skipped_samples": skipped_samples,
        "candidate_rows": accumulator.count,
        "bucket_upper_bounds": list(bounds),
        "feature_labels": feature_labels,
        "sink_size": args.sink_size,
        "recent_size": args.recent_size,
        "max_context_tokens": args.max_context_tokens,
        "max_answer_tokens": args.max_answer_tokens,
        "query_chunk_size": args.query_chunk_size,
        "kvzip_chunk_size": args.kvzip_chunk_size,
        "kvzip_scoring": {
            "implementation": "official_chunk_local_softmax",
            "repeat_prompt": "official_qwen3_wrapper",
            "cache_reset_per_chunk": True,
            "kvzip_max_reduction": "max_over_gqa_groups_and_all_scoring_input_queries",
        },
        "gqa_reduce": args.gqa_reduce,
        "feature_reduce": args.feature_reduce,
        "target_reduce": args.target_reduce,
        "spearman": {
            "reservoir_size": args.spearman_reservoir_size,
            "reservoir_filled": reservoir.filled,
            "population_rows_seen": reservoir.total_rows,
            "seed": args.seed,
        },
        "samples": sample_metadata,
        "outputs": {
            "stats_npz": str(stats_path),
            "correlations_csv": str(correlations_csv),
            "summary_csv": str(summary_csv),
            "figures": figure_paths,
        },
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved {metadata_path}")

    # ── Summary ─────────────────────────────────────────────────────────
    best = max(summary_rows, key=lambda row: _nan_to_neg_inf(row["pearson_mean"]))
    print(f"\nprocessed={len(sample_metadata)}, skipped={len(skipped_samples)}")
    print(f"candidate_rows={accumulator.count}")
    print(
        f"best mean Pearson feature: {best['feature_label']} "
        f"({best['pearson_mean']:.4f})"
    )

    # Compare kvzip_total vs best bucket
    kvzip_rows = [r for r in summary_rows if r["feature_label"] == "kvzip_total"]
    if kvzip_rows and len(summary_rows) > 1:
        kvzip_pearson = kvzip_rows[0]["pearson_mean"]
        bucket_rows = [r for r in summary_rows
                       if r["feature_label"] not in ("kvzip_total", "kvzip_max")]
        if bucket_rows:
            best_bucket = max(bucket_rows, key=lambda r: _nan_to_neg_inf(r["pearson_mean"]))
            delta = best_bucket["pearson_mean"] - kvzip_pearson
            print(
                f"kvzip_total Pearson: {kvzip_pearson:.4f}, "
                f"best bucket ({best_bucket['feature_label']}): "
                f"{best_bucket['pearson_mean']:.4f} "
                f"(delta: {delta:+.4f})"
            )


def _nan_to_neg_inf(value: float) -> float:
    return float(value) if np.isfinite(value) else float("-inf")


if __name__ == "__main__":
    main()
