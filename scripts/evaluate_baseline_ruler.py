#!/usr/bin/env python3
"""Evaluate H2O, SnapKV, and PyramidKV on official RULER data.

The algorithm implementations are imported read-only from the sibling
distance_based_attention repository used by the existing LongBench runner.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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


DEFAULT_BASELINE_ROOT = Path("/root/distance_based_attention")
DEFAULT_MODEL = "/root/data-public/huggingface-models/Qwen/Qwen3-4B"
DEFAULT_COEFFICIENTS = (
    DEFAULT_BASELINE_ROOT
    / "artifacts/longbench_comparison_20260709_131631/calibration_sum/coefficients.npz"
)
DEFAULT_OUTPUT = ROOT / "artifacts/ruler/ruler_baselines.json"
SNAPKV_EXTERNAL_NAME = "snapkv_context_avgpool_k5_w32"
METHOD_ALIASES = {"snapkv": SNAPKV_EXTERNAL_NAME}
OUTPUT_ALIASES = {SNAPKV_EXTERNAL_NAME: "snapkv"}


def _load_baseline_module(baseline_root: Path):
    script = baseline_root / "scripts/evaluate_longbench.py"
    if not script.is_file():
        raise FileNotFoundError(f"baseline implementation not found: {script}")
    spec = importlib.util.spec_from_file_location("distance_attention_longbench", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not import baseline implementation from {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query-agnostic RULER evaluation for H2O/SnapKV/PyramidKV"
    )
    parser.add_argument("--baseline-root", default=str(DEFAULT_BASELINE_ROOT))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--coefficients", default=str(DEFAULT_COEFFICIENTS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_RULER_TASKS))
    parser.add_argument("--methods", nargs="+", default=["h2o", "snapkv", "pyramidkv"])
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--subset", default="validation")
    parser.add_argument("--context-length", type=int, required=True)
    parser.add_argument("--max-context-tokens", type=int, default=None)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--sink-size", type=int, default=32)
    parser.add_argument("--recent-size", type=int, required=True)
    parser.add_argument("--query-chunk-size", type=int, default=128)
    parser.add_argument("--pyramidkv-window", type=int, default=8)
    parser.add_argument("--pyramidkv-kernel-size", type=int, default=7)
    parser.add_argument(
        "--pyramidkv-pooling", choices=("avgpool", "maxpool"), default="maxpool"
    )
    parser.add_argument("--pyramidkv-beta", type=int, default=20)
    parser.add_argument(
        "--pyramidkv-gqa-reduce", choices=("mean", "max", "sum"), default="mean"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    unknown_tasks = sorted(set(args.tasks).difference(DEFAULT_RULER_TASKS))
    if unknown_tasks:
        raise ValueError(f"unknown RULER tasks: {unknown_tasks}")
    external_methods = [METHOD_ALIASES.get(method, method) for method in args.methods]
    allowed = {"h2o", SNAPKV_EXTERNAL_NAME, "pyramidkv"}
    unknown_methods = sorted(set(external_methods).difference(allowed))
    if unknown_methods:
        raise ValueError(f"unknown baseline methods: {unknown_methods}")
    output_methods = [OUTPUT_ALIASES.get(method, method) for method in external_methods]
    if len(set(output_methods)) != len(output_methods):
        raise ValueError("methods must not contain duplicates")
    for name in (
        "samples",
        "context_length",
        "budget",
        "recent_size",
        "query_chunk_size",
        "pyramidkv_window",
        "pyramidkv_kernel_size",
        "pyramidkv_beta",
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
    if args.pyramidkv_kernel_size % 2 == 0:
        raise ValueError("PyramidKV kernel size must be odd")
    return external_methods, output_methods


def _error_record(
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
    external_methods, output_methods = validate_args(args)
    baseline_root = Path(args.baseline_root).resolve()
    baseline = _load_baseline_module(baseline_root)
    coefficients, coefficient_metadata, intercepts = (
        baseline.load_coefficients_with_intercepts(args.coefficients)
    )
    method_specs = baseline.build_method_specs(
        external_methods,
        coefficients,
        intercepts,
        pyramidkv_window=args.pyramidkv_window,
        pyramidkv_kernel_size=args.pyramidkv_kernel_size,
        pyramidkv_pooling=args.pyramidkv_pooling,
        pyramidkv_beta=args.pyramidkv_beta,
        pyramidkv_gqa_reduce=args.pyramidkv_gqa_reduce,
    )
    bucket_bounds = baseline.validate_upper_bounds(
        coefficient_metadata["bucket_upper_bounds"]
    )
    age_raw = coefficient_metadata.get("age_bucket_upper_bounds")
    age_bounds = baseline.validate_upper_bounds(age_raw) if age_raw else None
    gqa_reduce = coefficient_metadata.get("gqa_reduce", "max")
    feature_reduce = baseline.normalize_attention_reduce(
        coefficient_metadata.get("feature_reduce", "sum"), name="feature_reduce"
    )
    score_transform = baseline.normalize_score_transform(
        coefficient_metadata.get("score_transform", "attention")
    )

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
    model, tokenizer, device = baseline.load_qwen3_for_longbench(
        args.model, args.device, args.dtype
    )
    signature = baseline.model_signature(model)
    if signature["config_sha256"] != coefficient_metadata["model"]["config_sha256"]:
        raise ValueError("coefficient/model configuration mismatch")

    payload: dict[str, Any] = {
        "metadata": {
            "schema_version": 1,
            "benchmark": "NVIDIA/RULER",
            "protocol": "original_13_task_synthetic_suite_query_agnostic",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "backend": "distance_based_attention_baselines",
            "baseline_root": str(baseline_root),
            "model_path": str(Path(args.model).resolve()),
            "model": signature,
            "data_dir": str(Path(args.data_dir).resolve()),
            "tasks": list(args.tasks),
            "methods": output_methods,
            "external_method_names": external_methods,
            "samples": args.samples,
            "start_index": args.start_index,
            "subset": args.subset,
            "context_length": args.context_length,
            "budget": args.budget,
            "budget_strategy": "global_non_uniform",
            "global_budget_execution": "masked_full_cache",
            "sink_size": args.sink_size,
            "recent_size": args.recent_size,
            "query_agnostic_boundary": "after_haystack_before_question",
            "chat_template": not args.no_chat_template,
            "generation": "greedy_argmax_do_sample_false",
            "task_max_generation_tokens": {
                task: TASK_MAX_GEN[task] for task in args.tasks
            },
            "coefficient_path": str(Path(args.coefficients).resolve()),
            "distance_feature_reduce": feature_reduce,
            "distance_bucket_upper_bounds": list(bucket_bounds),
            "score_transform": score_transform,
            "pyramidkv": {
                "window": args.pyramidkv_window,
                "kernel_size": args.pyramidkv_kernel_size,
                "pooling": args.pyramidkv_pooling,
                "beta": args.pyramidkv_beta,
                "gqa_reduce": args.pyramidkv_gqa_reduce,
                "budget_allocation": "official_layerwise_schedule",
            },
            "error_policy": "print_and_skip_failed_method_sample",
        },
        "results": {method: {} for method in output_methods},
    }

    print("=" * 80)
    print("RULER query-agnostic baseline evaluation")
    print(f"tasks={args.tasks}, samples={args.samples}, start={args.start_index}")
    print(f"methods={output_methods}, context_length={args.context_length}")
    print(
        f"global budget={args.budget}, sink={args.sink_size}, recent={args.recent_size}"
    )
    print(f"device={args.device}, data={Path(args.data_dir).resolve()}")
    print("=" * 80, flush=True)

    for method_spec, output_method in zip(method_specs, output_methods):
        for task in args.tasks:
            predictions: list[str] = []
            details: list[dict[str, Any]] = []
            evaluated_items: list[dict[str, Any]] = []
            skipped: list[dict[str, Any]] = []
            for item in tqdm(task_data[task], desc=f"{output_method} {task}"):
                context_tokens = None
                prompt_tokens = None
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
                    prediction, generation_metadata = (
                        baseline.generate_query_agnostic_with_kv_eviction(
                            model,
                            tokenizer,
                            encoded.context_ids,
                            encoded.question_prompt_ids,
                            method_spec,
                            bucket_bounds,
                            age_bounds,
                            gqa_reduce,
                            args.budget,
                            args.sink_size,
                            args.recent_size,
                            TASK_MAX_GEN[task],
                            args.query_chunk_size,
                            device,
                            feature_reduce=feature_reduce,
                            score_transform=score_transform,
                            budget_strategy=baseline.BUDGET_STRATEGY_GLOBAL,
                        )
                    )
                except Exception as exception:
                    skipped.append(
                        _error_record(
                            task,
                            output_method,
                            item,
                            context_tokens,
                            prompt_tokens,
                            exception,
                        )
                    )
                    if args.strict:
                        raise
                    continue
                predictions.append(prediction)
                evaluated_items.append(item)
                details.append({**encoded.metadata, **generation_metadata})

            result = evaluate_predictions(task, predictions, evaluated_items, details)
            result.update(
                {
                    "requested_n": len(task_data[task]),
                    "skipped": len(skipped),
                    "skipped_details": skipped,
                }
            )
            payload["results"][output_method][task] = result
            write_outputs(args.output, payload)

    rows = summary_rows(payload["results"], args.tasks, output_methods)
    print(format_markdown(rows, output_methods))
    print(f"saved: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
