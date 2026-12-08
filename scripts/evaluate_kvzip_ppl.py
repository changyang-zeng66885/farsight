#!/usr/bin/env python3
"""Evaluate query-agnostic KVzip variants with PPL or LongPPL.

The eviction boundary is strictly between context and question. Compressed
methods use one global/non-uniform KV-pair budget and a physically packed
ragged cache; only dense padding slots are attention-masked.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import inspect
import json
import sys
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvzip_corr.collector import (
    KvzipDistanceCollector,
    _crop_cache,
    _official_qwen3_repeat_input,
    load_qwen3,
    model_signature,
    scoring_chunk_ranges,
)
from kvzip_corr.coefficients import load_distance_coefficient_bundle
from kvzip_corr.max_fitting import predict_weighted_max

from kvzip_corr.data import encode_query_agnostic_sample, iter_longalign
from kvzip_corr.ppl import (
    DEFAULT_METHODS,
    FULLCACHE,
    KVZIP_MAX,
    KVZIP_TOTAL,
    LONGPPL,
    MAX_WEIGHTED_METHODS,
    NNLS_DISTANCE,
    PPL,
    PPL_METHODS,
    PPL_STRATEGIES,
    PackedCacheAttentionMask,
    cache_seq_len,
    global_keep_masks,
    keep_mask_metadata,
    longppl_selection_from_losses,
    nll_stats,
    pack_cache_by_keep_masks,
)


MODEL_PATH = "/root/data-public/huggingface-models/Qwen/Qwen3-4B"
LONGALIGN_PATH = "/root/data-public/huggingface-datasets/THUDM/LongAlign-10k/long.jsonl"
COEFFICIENTS_PATH = (
    ROOT
    / "artifacts/kvzip_distance_nnls_30samples"
    / "nnls_coefficients.npz"
)
DEFAULT_OUTPUT = ROOT / "artifacts/kvzip_ppl/ppl_metrics.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LongAlign PPL/LongPPL after global query-agnostic KVzip eviction"
    )
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--data", default=LONGALIGN_PATH)
    parser.add_argument("--coefficients", default=str(COEFFICIENTS_PATH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument(
        "--start-index",
        type=int,
        default=60,
        help="Held-out default follows NNLS train [0,30) and recall eval [30,60)",
    )
    parser.add_argument("--num-samples", type=int, default=30)
    parser.add_argument("--max-context-tokens", type=int, default=None)
    parser.add_argument("--max-answer-tokens", type=int, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--sink-size", type=int, default=None)
    parser.add_argument("--recent-size", type=int, default=None)
    parser.add_argument("--query-chunk-size", type=int, default=128)
    parser.add_argument("--kvzip-chunk-size", type=int, default=None)
    parser.add_argument("--ppl-strategy", choices=PPL_STRATEGIES, default=PPL)
    parser.add_argument("--longppl-short-context", type=int, default=512)
    parser.add_argument("--longppl-sliding-window", type=int, default=1024)
    parser.add_argument("--longppl-alpha", type=float, default=2.0)
    parser.add_argument("--longppl-beta", type=float, default=-2.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def _normalize_methods(raw_methods: list[str]) -> list[str]:
    aliases = {"full_cache": FULLCACHE, "nnls": NNLS_DISTANCE}
    methods = [aliases.get(name, name) for name in raw_methods]
    unknown = sorted(set(methods).difference(PPL_METHODS))
    if unknown:
        raise ValueError(f"unknown methods: {unknown}; choose from {PPL_METHODS}")
    if len(methods) != len(set(methods)):
        raise ValueError("methods must not contain duplicates")
    return methods


def _load_coefficient_bundle(
    path: str | Path,
    methods: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, Any], str]:
    coefficient_methods = [
        method
        for method in methods
        if method == NNLS_DISTANCE or method in MAX_WEIGHTED_METHODS
    ]
    return load_distance_coefficient_bundle(
        path,
        methods=coefficient_methods,
        consumer="PPL/LongPPL evaluation",
    )


def _fill_defaults(args: argparse.Namespace, metadata: dict[str, Any]) -> None:
    trained = metadata.get("arguments", {})
    defaults = {
        "max_context_tokens": 8192,
        "max_answer_tokens": 256,
        "budget": 2048,
        "sink_size": 32,
        "recent_size": 512,
        "kvzip_chunk_size": 2000,
    }
    for name, fallback in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, int(trained.get(name.replace("budget", "kv_budget"), fallback)))
    if args.max_context_tokens <= args.sink_size + args.recent_size:
        raise ValueError("max context must exceed mandatory sink plus recent regions")
    if args.budget < args.sink_size + args.recent_size:
        raise ValueError("budget must cover mandatory sink plus recent tokens")
    for name in (
        "num_samples",
        "max_context_tokens",
        "max_answer_tokens",
        "budget",
        "query_chunk_size",
        "kvzip_chunk_size",
        "longppl_short_context",
        "longppl_sliding_window",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")


def _supports_arg(model, name: str) -> bool:
    try:
        return name in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


@torch.no_grad()
def collect_context_scores_and_cache(
    model,
    tokenizer,
    collector: KvzipDistanceCollector,
    context_ids: list[int],
    prefill_chunk_size: int,
    kvzip_chunk_size: int,
    sink_size: int,
    recent_size: int,
):
    """Run the exact existing official-KVzip reconstruction scorer."""
    context_len = len(context_ids)
    score_start = sink_size
    score_end = context_len - recent_size
    if not 0 <= sink_size <= score_start < score_end <= context_len:
        raise ValueError(
            f"no score candidates: context={context_len}, sink={sink_size}, recent={recent_size}"
        )

    collector.reset(context_len, scoring_sink_size=sink_size)
    cache = None
    base_model = model.model
    supports_position_ids = _supports_arg(model, "position_ids")
    supports_logits_to_keep = _supports_arg(model, "logits_to_keep")

    def forward_base(ids: list[int], logical_start: int, past_key_values):
        input_ids = torch.tensor([ids], dtype=torch.long, device=collector.device)
        kwargs = {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": True,
        }
        if supports_position_ids:
            kwargs["position_ids"] = torch.arange(
                logical_start,
                logical_start + len(ids),
                dtype=torch.long,
                device=collector.device,
            ).unsqueeze(0)
        if supports_logits_to_keep:
            kwargs["logits_to_keep"] = 1
        outputs = base_model(**kwargs)
        return outputs.past_key_values

    for offset in range(0, context_len, prefill_chunk_size):
        cache = forward_base(
            context_ids[offset : offset + prefill_chunk_size], offset, cache
        )

    collector._install_hooks(collector._make_repeat_hook)
    try:
        previous_chunk: list[int] | None = None
        for start, end in scoring_chunk_ranges(
            score_start, score_end, kvzip_chunk_size
        ):
            current_chunk = context_ids[start:end]
            scoring_ids, content_start = _official_qwen3_repeat_input(
                tokenizer, current_chunk, previous_chunk
            )
            collector.prepare_chunk(
                "repeat",
                context_len,
                len(scoring_ids),
                context_len + len(scoring_ids),
                score_start=start,
                score_end=end,
                repeat_content_start=content_start,
            )
            try:
                cache = forward_base(scoring_ids, context_len, cache)
            finally:
                if cache is not None:
                    _crop_cache(cache, context_len)
            previous_chunk = current_chunk
    finally:
        collector._remove_hooks()

    if cache_seq_len(cache) != context_len:
        raise RuntimeError("reconstruction inputs leaked into the reusable context cache")
    return collector.finish_scores(), cache


def _prediction_scores(
    collected,
    coefficients: dict[str, np.ndarray],
) -> dict[str, torch.Tensor]:
    predictions = {
        KVZIP_MAX: collected.kvzip_max.float(),
        KVZIP_TOTAL: collected.kvzip_total.float(),
    }
    for method, coefficient in coefficients.items():
        expected = (
            int(collected.x.shape[0]),
            int(collected.x.shape[1]),
            int(collected.x.shape[3]),
        )
        if tuple(coefficient.shape) != expected:
            raise ValueError(
                f"{method} coefficient shape {coefficient.shape} does not match "
                f"features {tuple(collected.x.shape)}"
            )
        if method == NNLS_DISTANCE:
            coef = torch.as_tensor(
                coefficient, dtype=torch.float32, device=collected.x.device
            )
            predictions[method] = torch.einsum(
                "lhtf,lhf->lht", collected.x.float(), coef
            )
        elif method in MAX_WEIGHTED_METHODS:
            predictions[method] = predict_weighted_max(
                collected.x, coefficient
            )
        else:
            raise ValueError(f"unsupported coefficient method: {method}")
    return predictions


@torch.no_grad()
def _forward_lm(
    model,
    token_ids: list[int],
    past_key_values,
    logical_start: int,
    device: torch.device,
    logits_to_keep: int,
):
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    physical_start = cache_seq_len(past_key_values)
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "past_key_values": past_key_values,
        "use_cache": True,
    }
    if _supports_arg(model, "position_ids"):
        kwargs["position_ids"] = torch.arange(
            logical_start,
            logical_start + len(token_ids),
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)
    if _supports_arg(model, "cache_position"):
        kwargs["cache_position"] = torch.arange(
            physical_start,
            physical_start + len(token_ids),
            dtype=torch.long,
            device=device,
        )
    if _supports_arg(model, "logits_to_keep"):
        kwargs["logits_to_keep"] = int(logits_to_keep)
    outputs = model(**kwargs)
    return outputs.past_key_values, outputs.logits


@torch.no_grad()
def _prefill_question(
    model,
    cache,
    question_ids: list[int],
    context_len: int,
    chunk_size: int,
    device: torch.device,
):
    next_logits = None
    for offset in range(0, len(question_ids), chunk_size):
        chunk = question_ids[offset : offset + chunk_size]
        cache, logits = _forward_lm(
            model,
            chunk,
            cache,
            context_len + offset,
            device,
            logits_to_keep=1,
        )
        next_logits = logits[:, -1, :].detach()
        del logits
    if next_logits is None:
        raise RuntimeError("question prefill produced no logits")
    return cache, next_logits


@torch.no_grad()
def _score_answer_raw(
    model,
    cache,
    next_logits: torch.Tensor,
    answer_ids: list[int],
    full_prompt_len: int,
    chunk_size: int,
    device: torch.device,
) -> tuple[list[float], int]:
    first_target = torch.tensor([answer_ids[0]], dtype=torch.long, device=device)
    losses = [
        float(F.cross_entropy(next_logits.float(), first_target, reduction="sum"))
    ]
    previous = answer_ids[:-1]
    for offset in range(0, len(previous), chunk_size):
        chunk = previous[offset : offset + chunk_size]
        targets = answer_ids[offset + 1 : offset + 1 + len(chunk)]
        cache, logits = _forward_lm(
            model,
            chunk,
            cache,
            full_prompt_len + offset,
            device,
            logits_to_keep=len(chunk),
        )
        selected_logits = logits[:, -len(chunk) :, :][0]
        target_tensor = torch.tensor(targets, dtype=torch.long, device=device)
        chunk_losses = F.cross_entropy(
            selected_logits.float(), target_tensor, reduction="none"
        )
        losses.extend(float(value) for value in chunk_losses)
        del logits, selected_logits, target_tensor, chunk_losses
    return losses, cache_seq_len(cache)


@torch.no_grad()
def _score_short_context_answer(
    model,
    prompt_ids: list[int],
    answer_ids: list[int],
    short_context: int,
    sliding_window: int,
    device: torch.device,
) -> list[float]:
    combined = list(prompt_ids) + list(answer_ids)
    prompt_len = len(prompt_ids)
    token_nlls: list[float] = []
    for offset in range(0, len(answer_ids), sliding_window):
        chunk_len = min(sliding_window, len(answer_ids) - offset)
        target_start = prompt_len + offset
        context_start = max(0, target_start - short_context)
        input_slice = combined[context_start : target_start + chunk_len]
        prefix_len = target_start - context_start
        if prefix_len <= 0:
            raise ValueError("LongPPL short context requires at least one prefix token")

        input_ids = torch.tensor([input_slice], dtype=torch.long, device=device)
        kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
        if _supports_arg(model, "position_ids"):
            kwargs["position_ids"] = torch.arange(
                len(input_slice), dtype=torch.long, device=device
            ).unsqueeze(0)
        if _supports_arg(model, "logits_to_keep"):
            kwargs["logits_to_keep"] = chunk_len + 1
        outputs = model(**kwargs)
        returned = outputs.logits[0]
        if int(returned.shape[0]) == len(input_slice):
            logits = returned[prefix_len - 1 : prefix_len - 1 + chunk_len]
        else:
            expected = min(chunk_len + 1, len(input_slice))
            if int(returned.shape[0]) < expected:
                raise RuntimeError("model returned too few logits for LongPPL")
            logits = returned[-expected:-1]
        targets = torch.tensor(
            combined[target_start : target_start + chunk_len],
            dtype=torch.long,
            device=device,
        )
        losses = F.cross_entropy(logits.float(), targets, reduction="none")
        token_nlls.extend(float(value) for value in losses)
        del outputs, returned, logits, targets, losses, input_ids
    return token_nlls


def _finish_metrics(
    token_nlls: list[float],
    metric_indices: list[int],
    strategy: str,
    longppl_info: dict[str, Any] | None,
) -> dict[str, Any]:
    selected = [token_nlls[index] for index in metric_indices]
    post_first = [token_nlls[index] for index in metric_indices if index > 0]
    metric = nll_stats(selected)
    post = nll_stats(post_first)
    traditional = nll_stats(token_nlls)
    traditional_post = nll_stats(token_nlls[1:])
    result = {
        "ppl_strategy": strategy,
        "metric_token_indices": metric_indices,
        "metric_token_fraction": (
            len(metric_indices) / len(token_nlls) if token_nlls else 0.0
        ),
        **metric,
        "first_token_nll": float(token_nlls[0]),
        "post_first_total_nll": post["total_nll"],
        "post_first_tokens": post["num_tokens"],
        "post_first_nll": post["nll"],
        "post_first_ppl": post["ppl"],
        "traditional_total_nll": traditional["total_nll"],
        "traditional_num_tokens": traditional["num_tokens"],
        "traditional_nll": traditional["nll"],
        "traditional_ppl": traditional["ppl"],
        "traditional_post_first_total_nll": traditional_post["total_nll"],
        "traditional_post_first_tokens": traditional_post["num_tokens"],
        "traditional_post_first_nll": traditional_post["nll"],
        "traditional_post_first_ppl": traditional_post["ppl"],
    }
    if longppl_info is not None:
        result.update(longppl_info)
        result["longppl_total_nll"] = metric["total_nll"]
        result["longppl_num_tokens"] = metric["num_tokens"]
        result["longppl_nll"] = metric["nll"]
        result["longppl_ppl"] = metric["ppl"]
    return result


@torch.no_grad()
def evaluate_sample_methods(
    model,
    encoded,
    collected,
    base_context_cache,
    coefficients: dict[str, np.ndarray],
    methods: list[str],
    budget: int,
    sink_size: int,
    recent_size: int,
    query_chunk_size: int,
    ppl_strategy: str,
    longppl_short_context: int,
    longppl_sliding_window: int,
    longppl_alpha: float,
    longppl_beta: float,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    predictions = _prediction_scores(collected, coefficients)
    context_len = len(encoded.context_ids)
    prompt_len = context_len + len(encoded.question_prompt_ids)
    raw: dict[str, dict[str, Any]] = {}

    for method in methods:
        cache = copy.deepcopy(base_context_cache)
        mask_context = nullcontext()
        if method == FULLCACHE:
            num_layers = int(model.config.num_hidden_layers)
            num_heads = int(model.config.num_key_value_heads)
            selection_metadata = {
                "eviction_mode": "none_fullcache",
                "selected_kv_pairs_total": num_layers * num_heads * context_len,
                "effective_kv_tokens_per_layer_head_mean": float(context_len),
                "effective_kv_tokens_per_layer_head_min": context_len,
                "effective_kv_tokens_per_layer_head_max": context_len,
                "packed_context_cache_tokens": context_len,
                "packed_kv_pair_slots_total": num_layers * num_heads * context_len,
                "ragged_padding_kv_pairs_total": 0,
            }
        else:
            keep_masks = global_keep_masks(
                predictions[method], budget, sink_size, recent_size
            )
            cache, packed_valid, selection_metadata = pack_cache_by_keep_masks(
                cache, keep_masks
            )
            mask_context = PackedCacheAttentionMask(model, packed_valid)

        with mask_context:
            cache, next_logits = _prefill_question(
                model,
                cache,
                encoded.question_prompt_ids,
                context_len,
                query_chunk_size,
                device,
            )
            token_nlls, final_physical_len = _score_answer_raw(
                model,
                cache,
                next_logits,
                encoded.answer_ids,
                prompt_len,
                query_chunk_size,
                device,
            )
        raw[method] = {
            "token_nlls": token_nlls,
            "prefill_cache_tokens_before": context_len,
            "prefill_cache_tokens_after_physical": selection_metadata[
                "packed_context_cache_tokens"
            ],
            "final_cache_tokens_physical": final_physical_len,
            **selection_metadata,
        }
        del cache, next_logits
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    longppl_info = None
    if ppl_strategy == LONGPPL:
        if FULLCACHE not in raw:
            raise ValueError("LongPPL requires fullcache among --methods")
        short_losses = _score_short_context_answer(
            model,
            encoded.context_ids + encoded.question_prompt_ids,
            encoded.answer_ids,
            longppl_short_context,
            longppl_sliding_window,
            device,
        )
        longppl_info = longppl_selection_from_losses(
            raw[FULLCACHE]["token_nlls"],
            short_losses,
            longppl_alpha,
            longppl_beta,
            longppl_short_context,
            longppl_sliding_window,
        )
        metric_indices = longppl_info["longppl_key_token_indices"]
    else:
        metric_indices = list(range(len(encoded.answer_ids)))

    results: dict[str, dict[str, Any]] = {}
    for method, values in raw.items():
        token_nlls = values.pop("token_nlls")
        results[method] = {
            **_finish_metrics(
                token_nlls,
                metric_indices,
                ppl_strategy,
                longppl_info,
            ),
            **values,
        }
    return results


def summarize_rows(
    rows: list[dict[str, Any]], method_order: list[str]
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)

    summary: dict[str, Any] = {}
    for method in method_order:
        method_rows = grouped.get(method, [])
        valid = [row for row in method_rows if row["num_tokens"] > 0]
        total = sum(row["total_nll"] for row in method_rows)
        tokens = sum(row["num_tokens"] for row in method_rows)
        nll_values = np.asarray([row["nll"] for row in valid], dtype=np.float64)
        traditional_total = sum(row["traditional_total_nll"] for row in method_rows)
        traditional_tokens = sum(row["traditional_num_tokens"] for row in method_rows)
        values = {
            "examples": len(method_rows),
            "examples_with_metric_tokens": len(valid),
            "ppl_strategy": method_rows[0]["ppl_strategy"] if method_rows else None,
            "tokens": int(tokens),
            "total_nll": float(total),
            "nll_micro": float(total / tokens) if tokens else 0.0,
            "ppl_micro": nll_stats([total / tokens])["ppl"] if tokens else 1.0,
            "nll_macro": float(nll_values.mean()) if nll_values.size else 0.0,
            "traditional_tokens": int(traditional_tokens),
            "traditional_nll_micro": (
                float(traditional_total / traditional_tokens)
                if traditional_tokens
                else 0.0
            ),
            "traditional_ppl_micro": (
                nll_stats([traditional_total / traditional_tokens])["ppl"]
                if traditional_tokens
                else 1.0
            ),
            "effective_kv_tokens_per_layer_head_mean": float(
                np.mean(
                    [
                        row["effective_kv_tokens_per_layer_head_mean"]
                        for row in method_rows
                    ]
                )
            )
            if method_rows
            else 0.0,
            "effective_kv_tokens_per_layer_head_min": min(
                (row["effective_kv_tokens_per_layer_head_min"] for row in method_rows),
                default=0,
            ),
            "effective_kv_tokens_per_layer_head_max": max(
                (row["effective_kv_tokens_per_layer_head_max"] for row in method_rows),
                default=0,
            ),
            "packed_context_cache_tokens_mean": float(
                np.mean(
                    [row["packed_context_cache_tokens"] for row in method_rows]
                )
            )
            if method_rows
            else 0.0,
        }
        if method_rows and method_rows[0]["ppl_strategy"] == LONGPPL:
            answer_tokens = sum(row["longppl_total_answer_tokens"] for row in method_rows)
            values.update(
                {
                    "longppl_key_tokens": int(tokens),
                    "longppl_total_answer_tokens": int(answer_tokens),
                    "longppl_key_token_fraction_micro": (
                        float(tokens / answer_tokens) if answer_tokens else 0.0
                    ),
                }
            )
        summary[method] = values

    if FULLCACHE in grouped:
        baseline = {row["source_index"]: row for row in grouped[FULLCACHE]}
        comparisons = {}
        for method in method_order:
            if method == FULLCACHE:
                continue
            deltas = []
            for row in grouped.get(method, []):
                full = baseline.get(row["source_index"])
                if full and row["num_tokens"] > 0 and full["num_tokens"] > 0:
                    deltas.append(row["nll"] - full["nll"])
            delta_array = np.asarray(deltas, dtype=np.float64)
            comparisons[f"{method}_vs_{FULLCACHE}"] = {
                "paired_examples": int(delta_array.size),
                "paired_nll_delta_macro": (
                    float(delta_array.mean()) if delta_array.size else 0.0
                ),
                "win_rate_lower_nll": (
                    float((delta_array < 0).mean()) if delta_array.size else 0.0
                ),
            }
        summary["comparisons"] = comparisons
    return summary


def markdown_summary(summary: dict[str, Any], methods: list[str]) -> str:
    longppl = any(
        summary.get(method, {}).get("ppl_strategy") == LONGPPL for method in methods
    )
    token_label = "LongPPL tokens" if longppl else "tokens"
    lines = [
        f"|method|examples|{token_label}|NLL micro|PPL micro|KV mean|min|max|packed len|ΔNLL vs fullcache|win vs fullcache|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    comparisons = summary.get("comparisons", {})
    for method in methods:
        values = summary.get(method, {})
        comparison = comparisons.get(f"{method}_vs_{FULLCACHE}", {})
        delta = comparison.get("paired_nll_delta_macro")
        win = comparison.get("win_rate_lower_nll")
        lines.append(
            f"|{method}|{values.get('examples', 0)}|{values.get('tokens', 0)}|"
            f"{values.get('nll_micro', 0.0):.6f}|{values.get('ppl_micro', 1.0):.6f}|"
            f"{values.get('effective_kv_tokens_per_layer_head_mean', 0.0):.2f}|"
            f"{values.get('effective_kv_tokens_per_layer_head_min', 0)}|"
            f"{values.get('effective_kv_tokens_per_layer_head_max', 0)}|"
            f"{values.get('packed_context_cache_tokens_mean', 0.0):.2f}|"
            f"{f'{delta:+.6f}' if delta is not None else '-'}|"
            f"{f'{win:.4f}' if win is not None else '-'}|"
        )
    return "\n".join(lines)


def write_outputs(
    output_path: str | Path,
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    methods: list[str],
) -> dict[str, Any]:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_rows(rows, methods)
    payload = {"metadata": metadata, "summary": summary, "rows": rows}
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if rows:
        fieldnames: list[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with output.with_suffix(".csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    output.with_suffix(".md").write_text(
        markdown_summary(summary, methods) + "\n", encoding="utf-8"
    )
    return summary


def _process_error(
    source_index: int,
    context_length: int | None,
    exception: Exception,
) -> dict[str, Any]:
    error = f"{type(exception).__name__}: {exception}"
    print(
        f"ERROR: source_index={source_index}, "
        f"context_length={context_length if context_length is not None else 'unknown'}, "
        f"{error}",
        flush=True,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "source_index": int(source_index),
        "context_length": context_length,
        "error": error,
    }


def main() -> None:
    args = parse_args()
    methods = _normalize_methods(args.methods)
    coefficients, coefficient_metadata, feature_reduce = _load_coefficient_bundle(
        args.coefficients, methods
    )
    _fill_defaults(args, coefficient_metadata)
    if args.ppl_strategy == LONGPPL and FULLCACHE not in methods:
        raise ValueError("--ppl-strategy longppl requires fullcache in --methods")

    torch.manual_seed(42)
    np.random.seed(42)
    print(f"Loading model: {args.model}")
    model, tokenizer = load_qwen3(args.model, args.device, args.dtype)
    signature = model_signature(model)
    trained_signature = coefficient_metadata.get("model", {})
    if trained_signature.get("config_sha256") != signature.get("config_sha256"):
        raise ValueError("coefficient/model signatures do not match")

    bounds = tuple(int(value) for value in coefficient_metadata["bucket_upper_bounds"])
    collector = KvzipDistanceCollector(
        model,
        bounds,
        gqa_reduce="max",
        feature_reduce=feature_reduce,
        target_reduce="max",
    )
    device = next(model.parameters()).device
    rows: list[dict[str, Any]] = []
    samples_metadata: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    print(
        f"Evaluation: strategy={args.ppl_strategy}, methods={methods}, "
        f"split=[{args.start_index},{args.start_index + args.num_samples}), "
        f"global budget={args.budget}, sink={args.sink_size}, recent={args.recent_size}"
        f", feature_reduce={feature_reduce}"
    )
    try:
        iterator = iter_longalign(args.data, args.start_index, args.num_samples)
        for sample_index, sample in enumerate(
            tqdm(iterator, total=args.num_samples, desc=args.ppl_strategy)
        ):
            context_length = None
            try:
                encoded = encode_query_agnostic_sample(
                    tokenizer,
                    sample,
                    args.max_context_tokens,
                    args.max_answer_tokens,
                )
                context_length = len(encoded.context_ids)
                collected, base_cache = collect_context_scores_and_cache(
                    model,
                    tokenizer,
                    collector,
                    encoded.context_ids,
                    args.query_chunk_size,
                    args.kvzip_chunk_size,
                    args.sink_size,
                    args.recent_size,
                )
                metrics = evaluate_sample_methods(
                    model,
                    encoded,
                    collected,
                    base_cache,
                    coefficients,
                    methods,
                    args.budget,
                    args.sink_size,
                    args.recent_size,
                    args.query_chunk_size,
                    args.ppl_strategy,
                    args.longppl_short_context,
                    args.longppl_sliding_window,
                    args.longppl_alpha,
                    args.longppl_beta,
                    device,
                )
                for method in methods:
                    rows.append(
                        {
                            "method": method,
                            "sample_index": sample_index,
                            "source_index": sample.source_index,
                            "sample_id": sample.sample_id,
                            "fingerprint": sample.fingerprint,
                            "context_tokens": context_length,
                            "question_prompt_tokens": len(encoded.question_prompt_ids),
                            "answer_tokens": len(encoded.answer_ids),
                            "context_truncated": encoded.metadata["context_truncated"],
                            "answer_truncated": encoded.metadata["answer_truncated"],
                            **metrics[method],
                        }
                    )
                samples_metadata.append(encoded.metadata)
                del collected, base_cache, metrics
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as exception:
                skipped.append(
                    _process_error(sample.source_index, context_length, exception)
                )
                if args.strict:
                    raise
    finally:
        collector.close()

    metadata = {
        "schema_version": 1,
        "task": "longalign_query_agnostic_ppl_after_global_kvzip_eviction",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "arguments": vars(args),
        "model": signature,
        "model_path": str(Path(args.model).resolve()),
        "data_path": str(Path(args.data).resolve()),
        "coefficient_path": str(Path(args.coefficients).resolve()),
        "coefficient_metadata_path": str(
            (Path(args.coefficients).parent / "metadata.json").resolve()
        ),
        "methods": methods,
        "ppl_strategy": args.ppl_strategy,
        "budget_strategy": "global_non_uniform",
        "global_budget_scope": "all layers and KV heads per sample",
        "eviction_execution": (
            "physically_compacted_ragged_cache_with_masked_dense_padding"
        ),
        "query_agnostic_boundary": "evict_after_context_before_question",
        "kvzip_scoring": coefficient_metadata.get("kvzip_scoring"),
        "distance_bucket_upper_bounds": list(bounds),
        "distance_feature_reduce": feature_reduce,
        "coefficient_methods_loaded": sorted(coefficients),
        "nnls_feature_reduce": (
            feature_reduce if NNLS_DISTANCE in coefficients else None
        ),
        "nnls_variant": (
            "distance_only_without_additive_alpha_baseline"
            if NNLS_DISTANCE in coefficients
            else None
        ),
        "weighted_max_variant": (
            "fit_objective_specific_coefficients_with_exact_hard_max_inference"
            if set(coefficients).intersection(MAX_WEIGHTED_METHODS)
            else None
        ),
        "weighted_max_methods_loaded": sorted(
            set(coefficients).intersection(MAX_WEIGHTED_METHODS)
        ),
        "weighted_max_training": (
            coefficient_metadata.get("weighted_max")
            if set(coefficients).intersection(MAX_WEIGHTED_METHODS)
            else None
        ),
        "longppl": {
            "short_context": args.longppl_short_context,
            "sliding_window": args.longppl_sliding_window,
            "alpha": args.longppl_alpha,
            "beta": args.longppl_beta,
            "selection_rule": (
                "(short_nll - fullcache_nll) > alpha and fullcache_nll < -beta"
            ),
        }
        if args.ppl_strategy == LONGPPL
        else None,
        "processed_samples": len(samples_metadata),
        "skipped": skipped,
        "samples": samples_metadata,
    }
    summary = write_outputs(args.output, rows, metadata, methods)
    table = markdown_summary(summary, methods)
    print(table)
    print(f"JSON: {Path(args.output).resolve()}")
    print(f"CSV:  {Path(args.output).with_suffix('.csv').resolve()}")
    print(f"MD:   {Path(args.output).with_suffix('.md').resolve()}")


if __name__ == "__main__":
    main()
