#!/usr/bin/env python3
"""Fit weighted-before-max distance models and evaluate held-out recall.

The experiment remains query-agnostic: only context reconstruction attention
enters an eviction score.  Answer attention is a supervised target on the
training split and an oracle on the disjoint evaluation split.
"""

from __future__ import annotations

import argparse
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

from evaluate_kvzip_distance_nnls import (
    candidate_span,
    collect_candidate_tensors,
    parse_quantile_bins,
    process_error,
)
from kvzip_corr.buckets import (
    bucket_labels,
    distance_bucket_upper_bounds_for_max_context,
    parse_upper_bounds,
    uniform_distance_bucket_upper_bounds,
)
from kvzip_corr.collector import (
    CollectedKvzipStream,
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
    BASELINE_KVZIP_MAX,
    BASELINE_KVZIP_TOTAL,
    NNLS_DISTANCE,
    NNLSSufficientStats,
)
from kvzip_corr.max_fitting import (
    MAX_WEIGHTED_METHODS,
    TokenReservoir,
    fit_weighted_max_models,
)
from kvzip_corr.max_reporting import (
    write_weighted_max_coefficients,
    write_weighted_max_visualizations,
)
from kvzip_corr.reporting import (
    write_coefficients_csv,
    write_confusion_csvs,
    write_dict_rows,
)


MODEL_PATH = "/root/data-public/huggingface-models/Qwen/Qwen3-4B"
LONGALIGN_PATH = "/root/data-public/huggingface-datasets/THUDM/LongAlign-10k/long.jsonl"
DEFAULT_OUTPUT = str(ROOT / "artifacts/kvzip_distance_max_0715")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit c>=0 in max_b(c[l,h,b] * x[l,h,j,b]) and evaluate "
            "held-out attention recall"
        )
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
    parser.add_argument("--num-eval-samples", type=int, default=30)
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
    # These explicit one-choice flags make the mathematical experiment visible
    # in command lines while preventing accidental evaluation of another model.
    parser.add_argument("--gqa-reduce", choices=("max",), default="max")
    parser.add_argument("--feature-reduce", choices=("max",), default="max")
    parser.add_argument("--target-reduce", choices=("max",), default="max")
    parser.add_argument(
        "--nnls-ridge",
        type=float,
        default=0.0,
        help="Ridge for the previous max-then-weight-then-sum reference",
    )
    parser.add_argument(
        "--evaluate-nnls",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Fit and evaluate the dense NNLS reference. Use "
            "--no-evaluate-nnls to skip its quadratic Gram matrix and enable "
            "streamed training feature collection."
        ),
    )
    parser.add_argument(
        "--fit-methods",
        default=",".join(MAX_WEIGHTED_METHODS),
        help="Comma-separated weighted-max fitting methods",
    )
    parser.add_argument(
        "--fit-reservoir-size",
        type=int,
        default=16384,
        help="Uniformly sampled training token rows retained on CPU",
    )
    parser.add_argument("--fit-steps", type=int, default=300)
    parser.add_argument("--fit-learning-rate", type=float, default=0.03)
    parser.add_argument("--fit-batch-size", type=int, default=1024)
    parser.add_argument("--alternating-iterations", type=int, default=20)
    parser.add_argument(
        "--fit-device",
        default=None,
        help="Defaults to --device; use cpu if GPU memory is constrained",
    )
    parser.add_argument(
        "--bucket-upper-bounds",
        default=None,
        help="Comma-separated internal distance boundaries; defaults to powers of two",
    )
    parser.add_argument(
        "--uniform-bucket-width",
        type=int,
        default=None,
        help=(
            "Use equal-width distance buckets instead of powers of two; width=1 "
            "gives exact integer distances"
        ),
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


def parse_fit_methods(text: str) -> tuple[str, ...]:
    methods = tuple(dict.fromkeys(part.strip() for part in text.split(",") if part.strip()))
    if not methods:
        raise ValueError("fit-methods cannot be empty")
    unknown = sorted(set(methods) - set(MAX_WEIGHTED_METHODS))
    if unknown:
        raise ValueError(f"unknown fit methods: {unknown}")
    return methods


def validate_args(args: argparse.Namespace) -> tuple[str, ...]:
    if args.num_train_samples <= 0 or args.num_eval_samples <= 0:
        raise ValueError("training and evaluation sample counts must be positive")
    if args.train_start_index < 0:
        raise ValueError("train-start-index must be non-negative")
    if args.eval_start_index is None:
        args.eval_start_index = args.train_start_index + args.num_train_samples
    if args.eval_start_index < 0:
        raise ValueError("eval-start-index must be non-negative")
    train_end = args.train_start_index + args.num_train_samples
    eval_end = args.eval_start_index + args.num_eval_samples
    if max(args.train_start_index, args.eval_start_index) < min(train_end, eval_end):
        raise ValueError("training and evaluation source-index ranges overlap")
    if args.max_context_tokens <= args.sink_size + args.recent_size:
        raise ValueError("max-context-tokens must exceed sink-size + recent-size")
    if args.query_chunk_size <= 0 or args.kvzip_chunk_size <= 0:
        raise ValueError("query-chunk-size and kvzip-chunk-size must be positive")
    if args.max_answer_tokens <= 0:
        raise ValueError("max-answer-tokens must be positive")
    resolve_kv_budgets(
        args.kv_budget, args.sink_size, args.recent_size, args.candidate_kv_budget
    )
    if args.nnls_ridge < 0:
        raise ValueError("nnls-ridge must be non-negative")
    if args.fit_reservoir_size <= 0:
        raise ValueError("fit-reservoir-size must be positive")
    if args.fit_steps <= 0 or args.fit_batch_size <= 0:
        raise ValueError("fit-steps and fit-batch-size must be positive")
    if args.fit_learning_rate <= 0 or args.alternating_iterations <= 0:
        raise ValueError("fit learning rate and alternating iterations must be positive")
    if args.bucket_upper_bounds and args.uniform_bucket_width is not None:
        raise ValueError(
            "--bucket-upper-bounds and --uniform-bucket-width are mutually exclusive"
        )
    if args.uniform_bucket_width is not None and args.uniform_bucket_width <= 0:
        raise ValueError("--uniform-bucket-width must be positive")
    return parse_fit_methods(args.fit_methods)


def collect_streamed_candidate_attention(
    model,
    tokenizer,
    collector: KvzipDistanceCollector,
    encoded,
    args: argparse.Namespace,
    *,
    start: int,
    end: int,
    token_indices: torch.Tensor,
    x_output: torch.Tensor | None = None,
    y_output: torch.Tensor | None = None,
    prediction_methods: dict[str, tuple[Any, str]] | None = None,
    collect_baselines: bool,
) -> CollectedKvzipStream:
    result = collect_kvzip_attention(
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
        stream_token_indices=token_indices,
        stream_x_output=x_output,
        stream_y_output=y_output,
        stream_prediction_methods=prediction_methods,
        stream_collect_baselines=collect_baselines,
    )
    if not isinstance(result, CollectedKvzipStream):
        raise RuntimeError("streamed collection returned a dense result")
    return result


def main() -> None:
    args = parse_args()
    fit_methods = validate_args(args)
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
    if args.uniform_bucket_width is not None:
        bounds = uniform_distance_bucket_upper_bounds(
            distance_cap, args.uniform_bucket_width
        )
        bucket_scheme = {
            "type": "uniform",
            "width": int(args.uniform_bucket_width),
            "distance_range": [0, int(distance_cap)],
        }
    elif args.bucket_upper_bounds:
        bounds = parse_upper_bounds(args.bucket_upper_bounds)
        bucket_scheme = {"type": "explicit"}
    else:
        bounds = distance_bucket_upper_bounds_for_max_context(distance_cap)
        bucket_scheme = {"type": "power_of_two"}
    label_cap = distance_cap if bounds[-1] < distance_cap else None
    feature_labels = bucket_labels(bounds, final_upper_bound=label_cap)
    output_dir = ensure_output_dir(args.output_dir)
    fit_device = args.fit_device or args.device

    print(f"Output directory: {output_dir}")
    print(f"Distance features ({len(feature_labels)}): {feature_labels}")
    print(f"Distance bucket scheme: {bucket_scheme}")
    print(f"Weighted-max fit methods: {list(fit_methods)}")
    print(
        f"KV budget per layer/head: total={total_kv_budget}, "
        f"unconditional={args.sink_size + args.recent_size}, "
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
    feature_count = len(feature_labels)
    element_bytes = np.dtype(np.float32).itemsize
    sample_feature_gib = (
        num_layers
        * num_kv_heads
        * args.max_context_tokens
        * feature_count
        * element_bytes
        / (1024**3)
    )
    stream_scratch_gib = (
        num_kv_heads
        * min(args.kvzip_chunk_size, distance_cap)
        * feature_count
        * element_bytes
        / (1024**3)
    )
    reservoir_feature_gib = (
        num_layers
        * num_kv_heads
        * args.fit_reservoir_size
        * feature_count
        * element_bytes
        / (1024**3)
    )
    gram_gib = (
        num_layers
        * num_kv_heads
        * feature_count
        * feature_count
        * np.dtype(np.float64).itemsize
        / (1024**3)
    )
    print(f"Evaluate dense NNLS reference: {args.evaluate_nnls}")
    if args.evaluate_nnls:
        print(
            "Estimated distance-feature memory: "
            f"dense sample<={sample_feature_gib:.2f} GiB on scoring device, "
            f"reservoir<={reservoir_feature_gib:.2f} GiB on CPU, "
            f"NNLS Gram={gram_gib:.2f} GiB on CPU"
        )
    else:
        print(
            "Estimated streamed distance-feature memory: "
            f"per-layer scratch<={stream_scratch_gib:.2f} GiB on scoring device, "
            f"reservoir<={reservoir_feature_gib:.2f} GiB on CPU"
        )
    collector = KvzipDistanceCollector(
        model,
        bounds,
        gqa_reduce="max",
        feature_reduce="max",
        target_reduce="max",
    )

    linear_stats = (
        NNLSSufficientStats(num_layers, num_kv_heads, feature_count)
        if args.evaluate_nnls
        else None
    )
    reservoir = TokenReservoir(args.fit_reservoir_size, seed=args.seed)
    train_samples: list[dict[str, Any]] = []
    eval_samples: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    with collector:
        train_iterator = iter_longalign(
            args.data, args.train_start_index, args.num_train_samples
        )
        for sample in tqdm(
            train_iterator, total=args.num_train_samples, desc="Weighted-max train data"
        ):
            collected = None
            reservoir_update = None
            context_len: int | None = None
            try:
                encoded = encode_query_agnostic_sample(
                    tokenizer,
                    sample,
                    args.max_context_tokens,
                    args.max_answer_tokens,
                )
                context_len = len(encoded.context_ids)
                start, end = candidate_span(
                    context_len, args.sink_size, args.recent_size
                )
                rows = end - start
                if rows <= 0:
                    raise ValueError("training sample has no candidate tokens")
                if linear_stats is not None:
                    collected, tensors, start, end = collect_candidate_tensors(
                        model, tokenizer, collector, encoded, args
                    )
                    x, y, kvzip_max, kvzip_total = tensors
                    rows = linear_stats.add(x, y, kvzip_max, kvzip_total)
                    reservoir.add(x, y)
                else:
                    reservoir_update = reservoir.begin_update(
                        rows,
                        layers=num_layers,
                        heads=num_kv_heads,
                        features=feature_count,
                    )
                    selected_indices = (
                        torch.from_numpy(reservoir_update.new_indices) + start
                    )
                    collected = collect_streamed_candidate_attention(
                        model,
                        tokenizer,
                        collector,
                        encoded,
                        args,
                        start=start,
                        end=end,
                        token_indices=selected_indices,
                        x_output=reservoir_update.new_x,
                        y_output=reservoir_update.new_y,
                        collect_baselines=False,
                    )
                    reservoir.commit_update(reservoir_update)
                    reservoir_update = None
                train_samples.append(
                    {
                        **encoded.metadata,
                        "candidate_start": start,
                        "candidate_end": end,
                        "candidate_tokens": rows,
                        "reconstruction_chunks": (
                            end - start + args.kvzip_chunk_size - 1
                        )
                        // args.kvzip_chunk_size,
                        "answer_query_count": collected.answer_query_count,
                    }
                )
            except Exception as exc:
                if reservoir_update is not None:
                    reservoir.abort_update(reservoir_update)
                    reservoir_update = None
                skipped.append(
                    process_error("train", sample.source_index, context_len, exc)
                )
                if args.strict:
                    raise
            finally:
                if collected is not None:
                    release_collected(collected)

        if not train_samples:
            raise RuntimeError("all training samples failed; models cannot be fitted")
        print(
            f"Fitting from {len(train_samples)} samples / "
            f"{reservoir.rows_seen} token rows; "
            f"weighted-max reservoir retains {reservoir.retained_rows} rows"
        )
        fitted_nnls = (
            linear_stats.fit(ridge=args.nnls_ridge)
            if linear_stats is not None
            else None
        )
        fitted_max = fit_weighted_max_models(
            reservoir,
            methods=fit_methods,
            steps=args.fit_steps,
            learning_rate=args.fit_learning_rate,
            batch_size=args.fit_batch_size,
            alternating_iterations=args.alternating_iterations,
            fit_device=fit_device,
            seed=args.seed,
        )
        for method, metrics in fitted_max.fit_metrics.items():
            print(
                f"Fit {method}: normalized_mse={metrics['normalized_mse']:.6g}, "
                f"log_mse={metrics['log_mse']:.6g}"
            )

        method_names = (
            BASELINE_KVZIP_MAX,
            BASELINE_KVZIP_TOTAL,
            *((NNLS_DISTANCE,) if fitted_nnls is not None else ()),
            *fit_methods,
        )
        evaluator = RecallEvaluator(
            method_names, candidate_kv_budget, quantile_bins
        )
        stream_prediction_methods: dict[str, tuple[Any, str]] = {
            method: (coefficient, "max")
            for method, coefficient in fitted_max.coefficients.items()
        }
        if fitted_nnls is not None:
            stream_prediction_methods[NNLS_DISTANCE] = (
                fitted_nnls.coefficients[NNLS_DISTANCE],
                "sum",
            )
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
                start, end = candidate_span(
                    context_len, args.sink_size, args.recent_size
                )
                if end <= start:
                    raise ValueError("evaluation sample has no candidate tokens")
                selected_indices = torch.arange(start, end, dtype=torch.long)
                collected = collect_streamed_candidate_attention(
                    model,
                    tokenizer,
                    collector,
                    encoded,
                    args,
                    start=start,
                    end=end,
                    token_indices=selected_indices,
                    prediction_methods=stream_prediction_methods,
                    collect_baselines=True,
                )
                if collected.kvzip_max is None or collected.kvzip_total is None:
                    raise RuntimeError("streamed evaluation baselines are missing")
                predictions = {
                    BASELINE_KVZIP_MAX: collected.kvzip_max,
                    BASELINE_KVZIP_TOTAL: collected.kvzip_total,
                    **collected.predictions,
                }
                evaluator.add(sample.source_index, collected.y_answer, predictions)
                eval_samples.append(
                    {
                        **encoded.metadata,
                        "candidate_start": start,
                        "candidate_end": end,
                        "candidate_tokens": end - start,
                        "reconstruction_chunks": (
                            end - start + args.kvzip_chunk_size - 1
                        )
                        // args.kvzip_chunk_size,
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

    coefficient_npz = output_dir / "max_weighted_coefficients.npz"
    nnls_archive = (
        {"coef_nnls_distance": fitted_nnls.coefficients[NNLS_DISTANCE]}
        if fitted_nnls is not None
        else {}
    )
    np.savez_compressed(
        coefficient_npz,
        **nnls_archive,
        **{
            f"coef_{method}": coefficient
            for method, coefficient in fitted_max.coefficients.items()
        },
        **{
            f"winning_fraction_{method}": fraction
            for method, fraction in fitted_max.winning_fraction.items()
        },
        winning_fraction_kvzip_max=fitted_max.kvzip_max_winning_fraction,
        bucket_upper_bounds=np.asarray(bounds, dtype=np.int64),
    )
    max_coefficient_csv, winning_csv = write_weighted_max_coefficients(
        output_dir, fitted_max, feature_labels
    )
    nnls_coefficient_csv: Path | None = None
    if fitted_nnls is not None:
        nnls_coefficient_csv = output_dir / "nnls_reference_coefficients.csv"
        write_coefficients_csv(
            nnls_coefficient_csv, fitted_nnls, feature_labels
        )

    overlap_rows = evaluator.overlap_summary()
    overlap_csv = output_dir / "global_overlap.csv"
    write_dict_rows(overlap_csv, overlap_rows)
    per_sample_csv = output_dir / "global_overlap_per_sample.csv"
    write_dict_rows(
        per_sample_csv, [asdict(row) for row in evaluator.sample_overlaps]
    )
    extreme_overlap_rows = evaluator.extreme_overlap_summary()
    extreme_overlap_csv = output_dir / "extreme_overlap.csv"
    write_dict_rows(extreme_overlap_csv, extreme_overlap_rows)
    extreme_per_sample_csv = output_dir / "extreme_overlap_per_sample.csv"
    write_dict_rows(
        extreme_per_sample_csv,
        [asdict(row) for row in evaluator.sample_extreme_overlaps],
    )
    fit_metrics_csv = output_dir / "fit_metrics.csv"
    write_dict_rows(
        fit_metrics_csv,
        [
            {"method": method, **metrics}
            for method, metrics in fitted_max.fit_metrics.items()
        ],
    )
    loss_history_csv = output_dir / "fit_loss_history.csv"
    write_dict_rows(
        loss_history_csv,
        [
            {"method": method, "iteration": index + 1, "loss": loss}
            for method, history in fitted_max.loss_history.items()
            for index, loss in enumerate(history)
        ],
    )
    confusion_paths = write_confusion_csvs(output_dir, evaluator)

    figure_paths: list[str] = []
    if not args.no_plots:
        figure_paths = write_weighted_max_visualizations(
            output_dir,
            feature_labels,
            fitted_max,
            evaluator,
            baseline=BASELINE_KVZIP_MAX,
        )

    metadata = {
        "schema_version": 1,
        "task": "kvzip_distance_weight_before_max_heldout_recall",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "arguments": vars(args),
        "model": model_signature(model),
        "model_path": str(Path(args.model).resolve()),
        "data_path": str(Path(args.data).resolve()),
        "bucket_upper_bounds": list(bounds),
        "distance_bucket_scheme": bucket_scheme,
        "distance_feature_labels": feature_labels,
        "methods": list(evaluator.method_names),
        "processed_train_samples": len(train_samples),
        "processed_eval_samples": len(eval_samples),
        "skipped": skipped,
        "train_candidate_rows": reservoir.rows_seen,
        "budget": {
            "total_per_layer_kv_head": total_kv_budget,
            "unconditional_sink": args.sink_size,
            "unconditional_recent": args.recent_size,
            "scored_candidate": candidate_kv_budget,
        },
        "weighted_max": {
            "formula": "max_b(c[layer,head,b] * x[layer,head,token,b])",
            "equivalent_raw_formula": "max_{g,i_in_chunk}(attention[g,i,j] * c[layer,head,bucket(abs(i-j))])",
            "nonnegative": True,
            "intercept": False,
            "inference_reduce": "exact_hard_max",
            "fit_methods": list(fit_methods),
            "fit_device": str(fit_device),
            "reservoir_sampling": "uniform priority sample over candidate token rows; layer/head axes retained jointly",
            "training_feature_collection": (
                "dense_full_sample_for_nnls_and_reservoir"
                if fitted_nnls is not None
                else "lossless_stream_selected_reservoir_tokens"
            ),
            "evaluation_feature_collection": (
                "lossless_stream_final_scalar_predictions"
            ),
            "rows_seen": fitted_max.train_rows_seen,
            "rows_retained": fitted_max.retained_rows,
            "fit_metrics": fitted_max.fit_metrics,
            "winning_fraction_diagnostics": {
                "data": "same uniformly sampled training token reservoir used for weighted-max fitting",
                "kvzip_max": "argmax_b(x[layer,head,token,b])",
                "weighted_max": "argmax_b(c[layer,head,b] * x[layer,head,token,b])",
            },
        },
        "nnls_reference": (
            {
                "enabled": True,
                "method": NNLS_DISTANCE,
                "formula": "sum_b(c[layer,head,b] * x[layer,head,token,b])",
                "ridge_on_normalized_gram": fitted_nnls.ridge,
            }
            if fitted_nnls is not None
            else {"enabled": False}
        ),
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
            "cache_reset_per_reconstruction_chunk": True,
            "scored_context_interval": "[sink_size, context_length - recent_size)",
            "sink_keys_in_softmax_normalization": True,
            "sink_and_recent_enter_fit_or_eviction": False,
            "kvzip_max": "max_over_gqa_group_and_all_reconstruction_queries",
            "kvzip_total": "sum_over_queries_of_max_over_gqa_group",
            "distance_queries": "copied_current_chunk_tokens_only",
            "distance_feature_reduce": "max_over_gqa_group_and_queries_in_bucket",
            "answer_target_reduce": "max_over_gqa_group_and_answer_queries",
        },
        "train_samples": train_samples,
        "eval_samples": eval_samples,
        "outputs": {
            "coefficients_npz": str(coefficient_npz),
            "max_weighted_coefficients_csv": max_coefficient_csv,
            "winning_fraction_csv": winning_csv,
            "nnls_reference_coefficients_csv": (
                str(nnls_coefficient_csv)
                if nnls_coefficient_csv is not None
                else None
            ),
            "fit_metrics_csv": str(fit_metrics_csv),
            "fit_loss_history_csv": str(loss_history_csv),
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
            f"{row['global_overlap_mean']:.6f}\t"
            f"{row['global_overlap_std']:.6f}\t{row['eval_samples']}"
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
