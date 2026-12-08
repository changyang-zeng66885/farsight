#!/usr/bin/env python3
"""Evaluate KVzip and weighted-distance variants on official RULER data."""

from __future__ import annotations

import argparse
import gc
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

import evaluate_kvzip_longbench as kvzip_evaluator  # noqa: E402
from evaluate_kvzip_longbench import (  # noqa: E402
    DirectLongBenchScoreCollector,
    _load_coefficient_bundle,
    _normalize_methods,
    _resolve_scoring_backend,
    collect_context_scores_and_cache,
    generate_all_methods,
    prefill_context_only,
)
from kvzip_corr.collector import KvzipDistanceCollector, load_qwen3, model_signature  # noqa: E402
from kvzip_corr.max_fitting import MAX_WEIGHTED_METHODS  # noqa: E402
from kvzip_corr.ppl import FULLCACHE  # noqa: E402
from kvzip_corr.ruler import (  # noqa: E402
    DEFAULT_RULER_TASKS,
    TASK_MAX_GEN,
    encode_ruler_query_agnostic_sample,
    evaluate_predictions,
    format_markdown,
    load_ruler_data,
    summary_rows,
    write_outputs,
)


DEFAULT_MODEL = "/root/data-public/huggingface-models/Qwen/Qwen3-4B"
DEFAULT_COEFFICIENTS = ROOT / "artifacts/kvzip_distance_uniform1_isotonic_128samples_0720/max_weighted_coefficients.npz"
DEFAULT_OUTPUT = ROOT / "artifacts/ruler/ruler_kvzip.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query-agnostic RULER evaluation for KVzip methods"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--coefficients", default=str(DEFAULT_COEFFICIENTS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_RULER_TASKS))
    parser.add_argument(
        "--methods", nargs="+", default=["kvzip_max", "max_weighted_isotonic"]
    )
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--subset", default="validation")
    parser.add_argument("--context-length", type=int, required=True)
    parser.add_argument("--max-context-tokens", type=int, default=None)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--sink-size", type=int, default=32)
    parser.add_argument("--recent-size", type=int, required=True)
    parser.add_argument("--prefill-chunk-size", type=int, default=128)
    parser.add_argument("--kvzip-chunk-size", type=int, default=2000)
    parser.add_argument(
        "--scoring-backend", choices=("auto", "direct", "dense"), default="auto"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace, methods: list[str]) -> None:
    unknown_tasks = sorted(set(args.tasks).difference(DEFAULT_RULER_TASKS))
    if unknown_tasks:
        raise ValueError(f"unknown RULER tasks: {unknown_tasks}")
    for name in (
        "samples",
        "context_length",
        "budget",
        "recent_size",
        "prefill_chunk_size",
        "kvzip_chunk_size",
    ):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.start_index < 0 or args.sink_size < 0:
        raise ValueError("start index and sink size must be non-negative")
    if args.max_context_tokens is not None and args.max_context_tokens <= 0:
        raise ValueError("--max-context-tokens must be positive")
    if args.budget < args.sink_size + args.recent_size:
        raise ValueError("budget must cover mandatory sink plus recent tokens")
    if args.budget >= args.context_length:
        raise ValueError("budget must be smaller than the target RULER context length")
    if FULLCACHE in methods and len(methods) > 1:
        # Supported, but make it explicit that every compressed comparison stays paired.
        pass


def error_record(
    task: str,
    method: str,
    item: dict[str, Any],
    context_tokens: int | None,
    prompt_tokens: int | None,
    exception: Exception,
) -> dict[str, Any]:
    message = f"{type(exception).__name__}: {exception}"
    print(
        f"ERROR: task={task}, method={method}, "
        f"source_index={item.get('_eval_source_index')}, "
        f"current_input_length={prompt_tokens if prompt_tokens is not None else 'unknown'}, "
        f"context_length={context_tokens if context_tokens is not None else 'unknown'}, "
        f"{message}",
        file=sys.stderr,
        flush=True,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "task": task,
        "failed_method": method,
        "source_index": item.get("_eval_source_index"),
        "fingerprint": item.get("_eval_fingerprint"),
        "context_tokens": context_tokens,
        "prompt_tokens": prompt_tokens,
        "error": message,
    }


def main() -> None:
    args = parse_args()
    methods = _normalize_methods(args.methods)
    validate_args(args, methods)
    compressed_methods = [method for method in methods if method != FULLCACHE]
    if compressed_methods:
        scoring_backend = _resolve_scoring_backend(
            args.scoring_backend, compressed_methods
        )
        coefficients, coefficient_metadata, feature_reduce = _load_coefficient_bundle(
            args.coefficients, compressed_methods
        )
        bounds = tuple(
            int(value) for value in coefficient_metadata["bucket_upper_bounds"]
        )
    else:
        scoring_backend = "none"
        coefficients = {}
        coefficient_metadata = {}
        feature_reduce = None
        bounds = ()

    torch.manual_seed(42)
    np.random.seed(42)
    task_data = {
        task: load_ruler_data(
            args.data_dir,
            task,
            args.samples,
            args.start_index,
            args.subset,
        )
        for task in args.tasks
    }
    model, tokenizer = load_qwen3(args.model, args.device, args.dtype)
    device = next(model.parameters()).device
    signature = model_signature(model)
    collector: KvzipDistanceCollector | None = None
    if compressed_methods:
        if coefficient_metadata.get("model", {}).get(
            "config_sha256"
        ) != signature.get("config_sha256"):
            raise ValueError("coefficient/model signatures do not match")
        if scoring_backend == "direct":
            collector = DirectLongBenchScoreCollector(
                model, bounds, compressed_methods, coefficients
            )
        else:
            collector = KvzipDistanceCollector(
                model,
                bounds,
                gqa_reduce="max",
                feature_reduce=feature_reduce,
                target_reduce="max",
            )

    payload: dict[str, Any] = {
        "metadata": {
            "schema_version": 1,
            "benchmark": "NVIDIA/RULER",
            "protocol": "original_13_task_synthetic_suite_query_agnostic",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "backend": "kvzip",
            "model_path": str(Path(args.model).resolve()),
            "model": signature,
            "data_dir": str(Path(args.data_dir).resolve()),
            "tasks": list(args.tasks),
            "methods": methods,
            "samples": args.samples,
            "start_index": args.start_index,
            "subset": args.subset,
            "context_length": args.context_length,
            "budget": args.budget,
            "budget_strategy": "global_non_uniform",
            "sink_size": args.sink_size,
            "recent_size": args.recent_size,
            "query_agnostic_boundary": "after_haystack_before_question",
            "chat_template": not args.no_chat_template,
            "generation": "greedy_argmax_do_sample_false",
            "task_max_generation_tokens": {
                task: TASK_MAX_GEN[task] for task in args.tasks
            },
            "scoring_backend": scoring_backend,
            "coefficient_path": (
                str(Path(args.coefficients).resolve()) if compressed_methods else None
            ),
            "coefficient_methods_loaded": sorted(coefficients),
            "weighted_max_methods_loaded": sorted(
                set(coefficients).intersection(MAX_WEIGHTED_METHODS)
            ),
            "distance_feature_reduce": feature_reduce,
            "distance_bucket_upper_bounds": list(bounds),
            "eviction_execution": (
                "physically_compacted_ragged_cache_with_masked_padding"
                if compressed_methods
                else "none_fullcache"
            ),
            "error_policy": "print_and_skip_entire_sample_for_paired_comparison",
        },
        "results": {method: {} for method in methods},
    }

    print("=" * 80)
    print("RULER query-agnostic KVzip evaluation")
    print(f"tasks={args.tasks}, samples={args.samples}, start={args.start_index}")
    print(f"methods={methods}, context_length={args.context_length}")
    print(
        f"global budget={args.budget}, sink={args.sink_size}, recent={args.recent_size}"
    )
    print(f"device={args.device}, data={Path(args.data_dir).resolve()}")
    print("=" * 80, flush=True)

    try:
        for task in args.tasks:
            predictions = {method: [] for method in methods}
            details = {method: [] for method in methods}
            evaluated_items: list[dict[str, Any]] = []
            skipped: list[dict[str, Any]] = []
            for item in tqdm(task_data[task], desc=task):
                context_tokens = None
                prompt_tokens = None
                collected = None
                base_cache = None
                try:
                    encoded = encode_ruler_query_agnostic_sample(
                        tokenizer,
                        task,
                        item,
                        use_chat_template=not args.no_chat_template,
                        max_context_tokens=args.max_context_tokens,
                    )
                    context_tokens = len(encoded.context_ids)
                    prompt_tokens = context_tokens + len(encoded.question_prompt_ids)
                    if context_tokens > args.budget and compressed_methods:
                        collected, base_cache = collect_context_scores_and_cache(
                            model,
                            tokenizer,
                            collector,
                            encoded.context_ids,
                            args.prefill_chunk_size,
                            args.kvzip_chunk_size,
                            args.sink_size,
                            args.recent_size,
                        )
                    else:
                        base_cache = prefill_context_only(
                            model, encoded.context_ids, args.prefill_chunk_size, device
                        )
                    generated = generate_all_methods(
                        model,
                        tokenizer,
                        encoded,
                        collected,
                        base_cache,
                        coefficients,
                        methods,
                        args.budget,
                        args.sink_size,
                        args.recent_size,
                        args.prefill_chunk_size,
                        TASK_MAX_GEN[task],
                        device,
                    )
                except Exception as exception:
                    skipped.append(
                        error_record(
                            task,
                            kvzip_evaluator._ACTIVE_METHOD,
                            item,
                            context_tokens,
                            prompt_tokens,
                            exception,
                        )
                    )
                    kvzip_evaluator._ACTIVE_METHOD = "shared_pipeline"
                    if args.strict:
                        raise
                    continue

                evaluated_items.append(item)
                for method in methods:
                    prediction, generation_metadata = generated[method]
                    predictions[method].append(prediction)
                    details[method].append(
                        {**encoded.metadata, **generation_metadata}
                    )
                del generated, collected, base_cache
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            for method in methods:
                result = evaluate_predictions(
                    task,
                    predictions[method],
                    evaluated_items,
                    details[method],
                )
                result.update(
                    {
                        "requested_n": len(task_data[task]),
                        "skipped": len(skipped),
                        "skipped_details": skipped,
                    }
                )
                payload["results"][method][task] = result
            write_outputs(args.output, payload)
    finally:
        if collector is not None:
            collector.close()

    rows = summary_rows(payload["results"], args.tasks, methods)
    print(format_markdown(rows, methods))
    print(f"saved: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
