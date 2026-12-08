#!/usr/bin/env python3
"""Fit distance-aware KVzip NNLS scores and evaluate held-out recall.

The data flow is query-agnostic: context-only prefill and reconstruction scoring
happen before question prefill.  Answer attention is used only as a supervised
training target or a held-out oracle; it never enters an eviction feature.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from dataclasses import asdict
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
    ensure_output_dir,
    load_qwen3,
    model_signature,
    release_collected,
)
from kvzip_corr.data import encode_query_agnostic_sample, iter_longalign
from kvzip_corr.evaluation import RecallEvaluator, resolve_kv_budgets
from kvzip_corr.fitting import (
    METHOD_NAMES,
    NNLSSufficientStats,
    predict_methods,
)
from kvzip_corr.reporting import (
    write_coefficients_csv,
    write_confusion_csvs,
    write_dict_rows,
    write_nnls_visualizations,
)


MODEL_PATH = "/root/data-public/huggingface-models/Qwen/Qwen3-4B"
LONGALIGN_PATH = "/root/data-public/huggingface-datasets/THUDM/LongAlign-10k/long.jsonl"
DEFAULT_OUTPUT = str(ROOT / "artifacts/kvzip_distance_nnls_multichunk_8192")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit per-layer/KV-head distance NNLS and evaluate held-out recall"
    )
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--data", default=LONGALIGN_PATH)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--train-start-index", type=int, default=0)
    parser.add_argument("--num-train-samples", type=int, default=30)
    parser.add_argument(
        "--eval-start-index",
        type=int,
        default=None,
        help="Defaults to train-start-index + num-train-samples",
    )
    parser.add_argument("--num-eval-samples", type=int, default=20)
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    parser.add_argument("--max-answer-tokens", type=int, default=256)
    parser.add_argument("--query-chunk-size", type=int, default=128)
    parser.add_argument(
        "--kvzip-chunk-size",
        type=int,
        default=2000,
        help="Official KVzip ModelKVzip.self_task default",
    )
    parser.add_argument("--sink-size", type=int, default=32)
    parser.add_argument("--recent-size", type=int, default=512)
    parser.add_argument(
        "--kv-budget",
        type=int,
        default=2048,
        help="Total KV budget per layer/KV head, including sink and recent",
    )
    parser.add_argument(
        "--candidate-kv-budget",
        type=int,
        default=None,
        help="Historical compatibility: candidate-only budget; overrides --kv-budget",
    )
    parser.add_argument("--gqa-reduce", choices=("max", "mean"), default="max")
    parser.add_argument("--feature-reduce", choices=("sum", "max"), default="sum")
    parser.add_argument("--target-reduce", choices=("sum", "mean", "max"), default="max")
    parser.add_argument(
        "--nnls-ridge",
        type=float,
        default=0.0,
        help="Optional ridge on column-normalized normal equations; 0 is exact NNLS",
    )
    parser.add_argument(
        "--bucket-upper-bounds",
        default=None,
        help="Comma-separated internal distance boundaries; defaults to powers of two",
    )
    parser.add_argument(
        "--quantile-bins",
        default="5,20",
        help="Bin counts; 5 gives 20%% intervals and 20 gives 5%% intervals",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.num_train_samples <= 0 or args.num_eval_samples <= 0:
        raise ValueError("training and evaluation sample counts must be positive")
    if args.train_start_index < 0:
        raise ValueError("train-start-index must be non-negative")
    if args.eval_start_index is None:
        args.eval_start_index = args.train_start_index + args.num_train_samples
    if args.eval_start_index < 0:
        raise ValueError("eval-start-index must be non-negative")
    train = set(range(args.train_start_index, args.train_start_index + args.num_train_samples))
    evaluation = set(range(args.eval_start_index, args.eval_start_index + args.num_eval_samples))
    overlap = train.intersection(evaluation)
    if overlap:
        raise ValueError(
            f"training/evaluation splits overlap at source indices "
            f"{min(overlap)}..{max(overlap)}"
        )
    if args.max_context_tokens <= 1:
        raise ValueError("max-context-tokens must be greater than one")
    if args.sink_size < 0 or args.recent_size < 0:
        raise ValueError("sink-size and recent-size must be non-negative")
    if args.max_context_tokens <= args.sink_size + args.recent_size:
        raise ValueError("max-context-tokens must exceed sink-size + recent-size")
    if args.query_chunk_size <= 0 or args.kvzip_chunk_size <= 0:
        raise ValueError("query-chunk-size and kvzip-chunk-size must be positive")
    resolve_kv_budgets(
        args.kv_budget, args.sink_size, args.recent_size, args.candidate_kv_budget
    )
    if args.nnls_ridge < 0:
        raise ValueError("nnls-ridge must be non-negative")


def candidate_span(context_len: int, sink_size: int, recent_size: int) -> tuple[int, int]:
    start = min(max(int(sink_size), 0), context_len)
    end = max(start, context_len - max(int(recent_size), 0))
    return start, end


def parse_quantile_bins(text: str) -> tuple[int, ...]:
    values = tuple(sorted({int(part.strip()) for part in text.split(",") if part.strip()}))
    if not values or any(value <= 1 for value in values):
        raise ValueError("quantile-bins must contain integers greater than one")
    return values


def collect_candidate_tensors(
    model,
    tokenizer,
    collector: KvzipDistanceCollector,
    encoded,
    args: argparse.Namespace,
):
    context_len = len(encoded.context_ids)
    start, end = candidate_span(context_len, args.sink_size, args.recent_size)
    if end <= start:
        raise ValueError(
            f"no candidate tokens: context={context_len}, sink={args.sink_size}, "
            f"recent={args.recent_size}"
        )
    collected = collect_kvzip_attention(
        model,
        tokenizer,
        collector,
        encoded.context_ids,
        encoded.question_prompt_ids,
        encoded.answer_ids,
        args.query_chunk_size,
        args.kvzip_chunk_size,
        score_start=start,
        score_end=end,
        scoring_sink_size=start,
    )
    tensors = (
        collected.x[:, :, start:end, :],
        collected.y_answer[:, :, start:end],
        collected.kvzip_max[:, :, start:end],
        collected.kvzip_total[:, :, start:end],
    )
    return collected, tensors, start, end


def process_error(
    split: str,
    source_index: int,
    context_len: int | None,
    exc: Exception,
) -> dict[str, Any]:
    record = {
        "split": split,
        "source_index": int(source_index),
        "context_length": context_len,
        "error": f"{type(exc).__name__}: {exc}",
    }
    print(
        f"ERROR: split={split}, source_index={source_index}, "
        f"context_length={context_len if context_len is not None else 'unknown'}, "
        f"{record['error']}",
        flush=True,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def main() -> None:
    args = parse_args()
    validate_args(args)
    quantile_bins = parse_quantile_bins(args.quantile_bins)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    candidate_kv_budget, total_kv_budget = resolve_kv_budgets(
        args.kv_budget, args.sink_size, args.recent_size, args.candidate_kv_budget
    )
    distance_cap = min(
        args.kvzip_chunk_size,
        args.max_context_tokens - args.sink_size - args.recent_size,
    )
    bounds = (
        parse_upper_bounds(args.bucket_upper_bounds)
        if args.bucket_upper_bounds
        else distance_bucket_upper_bounds_for_max_context(distance_cap)
    )
    label_cap = distance_cap if bounds[-1] < distance_cap else None
    feature_labels = bucket_labels(bounds, final_upper_bound=label_cap)
    output_dir = ensure_output_dir(args.output_dir)

    print(f"Output directory: {output_dir}")
    print(f"Distance features ({len(feature_labels)}): {feature_labels}")
    print(
        f"KV budget per layer/head: total={total_kv_budget}, "
        f"unconditional={args.sink_size + args.recent_size} "
        f"(sink={args.sink_size}, recent={args.recent_size}), "
        f"scored candidates={candidate_kv_budget}"
    )
    print(
        f"Train split: [{args.train_start_index}, "
        f"{args.train_start_index + args.num_train_samples})"
    )
    print(
        f"Eval split:  [{args.eval_start_index}, "
        f"{args.eval_start_index + args.num_eval_samples})"
    )
    print(f"Loading model: {args.model}")
    model, tokenizer = load_qwen3(args.model, args.device, args.dtype)
    num_layers = int(model.config.num_hidden_layers)
    num_kv_heads = int(model.config.num_key_value_heads)
    collector = KvzipDistanceCollector(
        model,
        bounds,
        gqa_reduce=args.gqa_reduce,
        feature_reduce=args.feature_reduce,
        target_reduce=args.target_reduce,
    )

    train_stats = NNLSSufficientStats(num_layers, num_kv_heads, len(feature_labels))
    train_samples: list[dict[str, Any]] = []
    eval_samples: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    with collector:
        train_iterator = iter_longalign(
            args.data, args.train_start_index, args.num_train_samples
        )
        for sample in tqdm(
            train_iterator, total=args.num_train_samples, desc="NNLS train"
        ):
            collected = None
            context_len: int | None = None
            try:
                encoded = encode_query_agnostic_sample(
                    tokenizer,
                    sample,
                    args.max_context_tokens,
                    args.max_answer_tokens,
                )
                context_len = len(encoded.context_ids)
                collected, tensors, start, end = collect_candidate_tensors(
                    model, tokenizer, collector, encoded, args
                )
                x, y, kvzip_max, kvzip_total = tensors
                rows = train_stats.add(x, y, kvzip_max, kvzip_total)
                train_samples.append(
                    {
                        **encoded.metadata,
                        "candidate_start": start,
                        "candidate_end": end,
                        "candidate_tokens": rows,
                        "reconstruction_chunks": (end - start + args.kvzip_chunk_size - 1) // args.kvzip_chunk_size,
                        "answer_query_count": collected.answer_query_count,
                    }
                )
            except Exception as exc:
                skipped.append(
                    process_error("train", sample.source_index, context_len, exc)
                )
                if args.strict:
                    raise
            finally:
                if collected is not None:
                    release_collected(collected)

        if not train_samples:
            raise RuntimeError("all training samples failed; NNLS cannot be fitted")
        print(
            f"Fitting NNLS from {len(train_samples)} samples / "
            f"{train_stats.rows} candidate-token rows"
        )
        fitted = train_stats.fit(ridge=args.nnls_ridge)

        evaluator = RecallEvaluator(METHOD_NAMES, candidate_kv_budget, quantile_bins)
        eval_iterator = iter_longalign(
            args.data, args.eval_start_index, args.num_eval_samples
        )
        for sample in tqdm(
            eval_iterator, total=args.num_eval_samples, desc="Held-out recall"
        ):
            collected = None
            context_len = None
            try:
                encoded = encode_query_agnostic_sample(
                    tokenizer,
                    sample,
                    args.max_context_tokens,
                    args.max_answer_tokens,
                )
                context_len = len(encoded.context_ids)
                collected, tensors, start, end = collect_candidate_tensors(
                    model, tokenizer, collector, encoded, args
                )
                x, y, kvzip_max, kvzip_total = tensors
                predictions = predict_methods(x, kvzip_max, kvzip_total, fitted)
                evaluator.add(sample.source_index, y, predictions)
                eval_samples.append(
                    {
                        **encoded.metadata,
                        "candidate_start": start,
                        "candidate_end": end,
                        "candidate_tokens": end - start,
                        "reconstruction_chunks": (end - start + args.kvzip_chunk_size - 1) // args.kvzip_chunk_size,
                        "answer_query_count": collected.answer_query_count,
                    }
                )
            except Exception as exc:
                skipped.append(
                    process_error("eval", sample.source_index, context_len, exc)
                )
                if args.strict:
                    raise
            finally:
                if collected is not None:
                    release_collected(collected)

    if evaluator.samples == 0:
        raise RuntimeError("all held-out evaluation samples failed")

    coefficient_npz = output_dir / "nnls_coefficients.npz"
    np.savez_compressed(
        coefficient_npz,
        **{f"coef_{name}": value for name, value in fitted.coefficients.items()},
        feature_norms=fitted.feature_norms,
        gram=train_stats.gram,
        **{f"rhs_{name}": value for name, value in train_stats.rhs.items()},
    )
    coefficients_csv = output_dir / "nnls_coefficients.csv"
    write_coefficients_csv(coefficients_csv, fitted, feature_labels)

    overlap_rows = evaluator.overlap_summary()
    overlap_csv = output_dir / "global_overlap.csv"
    write_dict_rows(overlap_csv, overlap_rows)
    per_sample_csv = output_dir / "global_overlap_per_sample.csv"
    write_dict_rows(per_sample_csv, [asdict(row) for row in evaluator.sample_overlaps])
    extreme_overlap_rows = evaluator.extreme_overlap_summary()
    extreme_overlap_csv = output_dir / "extreme_overlap.csv"
    write_dict_rows(extreme_overlap_csv, extreme_overlap_rows)
    extreme_per_sample_csv = output_dir / "extreme_overlap_per_sample.csv"
    write_dict_rows(
        extreme_per_sample_csv,
        [asdict(row) for row in evaluator.sample_extreme_overlaps],
    )
    confusion_paths = write_confusion_csvs(output_dir, evaluator)

    figure_paths: list[str] = []
    if not args.no_plots:
        figure_paths = write_nnls_visualizations(
            output_dir, feature_labels, fitted, evaluator
        )

    metadata = {
        "schema_version": 2,
        "task": "kvzip_distance_nnls_heldout_recall",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "arguments": vars(args),
        "model": model_signature(model),
        "model_path": str(Path(args.model).resolve()),
        "data_path": str(Path(args.data).resolve()),
        "bucket_upper_bounds": list(bounds),
        "distance_feature_labels": feature_labels,
        "methods": list(METHOD_NAMES),
        "processed_train_samples": len(train_samples),
        "processed_eval_samples": len(eval_samples),
        "skipped": skipped,
        "train_candidate_rows": train_stats.rows,
        "budget": {
            "total_per_layer_kv_head": total_kv_budget,
            "unconditional_sink": args.sink_size,
            "unconditional_recent": args.recent_size,
            "scored_candidate": candidate_kv_budget,
        },
        "nnls": {
            "per_layer_per_kv_head": True,
            "nonnegative": True,
            "intercept": False,
            "ridge_on_normalized_gram": fitted.ridge,
            "additive_baseline_coefficient": 1.0,
            "max_kkt_violation": fitted.max_kkt_violation,
        },
        "global_overlap": {
            "scope": "all candidate pairs across layers and KV heads, per sample",
            "pair_budget_per_sample": "layers * kv_heads * min(scored_candidate_budget, candidate_tokens)",
            "summary": overlap_rows,
        },
        "extreme_overlap": {
            "scope": "all candidate pairs across layers and KV heads, per sample",
            "selection": "same-size exact top-k sets for oracle and prediction",
            "fractions": list(evaluator.extreme_fractions),
            "rounding": "ceil(total_candidate_pairs * fraction), minimum one pair",
            "summary": extreme_overlap_rows,
        },
        "quantile_bins": list(quantile_bins),
        "kvzip_scoring": {
            "implementation": "official_chunk_local_softmax",
            "official_default_chunk_size": 2000,
            "cache_reset_per_reconstruction_chunk": True,
            "scored_context_interval": "[sink_size, context_length - recent_size)",
            "sink_keys_in_softmax_normalization": True,
            "sink_and_recent_receive_scores": False,
            "sink_and_recent_enter_nnls_or_eviction": False,
            "kvzip_max": "max_over_gqa_group_and_all_reconstruction_queries",
            "kvzip_total": "sum_over_queries_of_max_over_gqa_group",
            "distance_queries": "copied_current_chunk_tokens_only",
        },
        "train_samples": train_samples,
        "eval_samples": eval_samples,
        "outputs": {
            "coefficients_npz": str(coefficient_npz),
            "coefficients_csv": str(coefficients_csv),
            "global_overlap_csv": str(overlap_csv),
            "global_overlap_per_sample_csv": str(per_sample_csv),
            "extreme_overlap_csv": str(extreme_overlap_csv),
            "extreme_overlap_per_sample_csv": str(extreme_per_sample_csv),
            "confusion_csvs": confusion_paths,
            "figures": figure_paths,
        },
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nHeld-out Global Overlap")
    print("method\tmicro\tmean\tstd\tsamples")
    for row in overlap_rows:
        print(
            f"{row['method']}\t{row['global_overlap_micro']:.6f}\t"
            f"{row['global_overlap_mean']:.6f}\t{row['global_overlap_std']:.6f}\t"
            f"{row['eval_samples']}"
        )
    print("\nHeld-out Extreme Oracle Overlap")
    print("method\ttop_percent\tmicro\tmean\tstd\tsamples")
    for row in extreme_overlap_rows:
        print(
            f"{row['method']}\t{row['top_percent']:g}%\t"
            f"{row['overlap_micro']:.6f}\t{row['overlap_mean']:.6f}\t"
            f"{row['overlap_std']:.6f}\t{row['eval_samples']}"
        )
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
