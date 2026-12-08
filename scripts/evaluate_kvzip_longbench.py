#!/usr/bin/env python3
"""Evaluate query-agnostic KVzip variants on LongBench (not LongBench-E).

Each sample is scored once before its question is visible. Compressed methods
use one exact global/non-uniform KV-pair budget and a physically packed ragged
cache. A sample is committed only when every requested method succeeds, which
keeps all downstream comparisons paired.
"""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
from kvzip_corr.buckets import bucketize_torch
from kvzip_corr.max_fitting import MAX_WEIGHTED_METHODS, predict_weighted_max

from kvzip_corr.longbench import (
    DEFAULT_CODE_QUERY_TOKENS,
    DEFAULT_DATASETS,
    NO_CHAT_TASKS,
    TASK_MAX_GEN,
    build_summary_rows,
    encode_longbench_query_agnostic_sample,
    evaluate_predictions,
    format_markdown_summary,
    load_longbench_data,
    postprocess_prediction,
    should_apply_chat_template,
    write_summary_csv,
)
from kvzip_corr.ppl import (
    FULLCACHE,
    KVZIP_MAX,
    KVZIP_TOTAL,
    METHODS,
    NNLS_DISTANCE,
    PPL_METHODS,
    PackedCacheAttentionMask,
    cache_seq_len,
    global_keep_masks,
    pack_cache_by_keep_masks,
)


MODEL_PATH = "/root/data-public/huggingface-models/Qwen/Qwen3-4B"
DATA_DIR = "/root/LongBench/data/data"
COEFFICIENTS_PATH = (
    ROOT
    / "artifacts/kvzip_distance_nnls_30samples"
    / "nnls_coefficients.npz"
)
DEFAULT_OUTPUT = ROOT / "artifacts/kvzip_longbench/longbench_metrics.json"
_ACTIVE_METHOD = "shared_pipeline"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LongBench generation after global query-agnostic KVzip eviction"
    )
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--coefficients", default=str(COEFFICIENTS_PATH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-context-tokens", type=int, default=32000)
    parser.add_argument(
        "--code-query-tokens",
        type=int,
        default=DEFAULT_CODE_QUERY_TOKENS,
        help="Final code tokens kept as the query for lcc and repobench-p.",
    )
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--sink-size", type=int, default=32)
    parser.add_argument("--recent-size", type=int, default=512)
    parser.add_argument("--prefill-chunk-size", type=int, default=128)
    parser.add_argument("--kvzip-chunk-size", type=int, default=2000)
    parser.add_argument(
        "--scoring-backend",
        choices=("auto", "direct", "dense"),
        default="auto",
        help=(
            "Reconstruction score implementation. auto uses lossless direct "
            "weighted-max scoring unless nnls_distance requires dense features."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument(
        "--longbench-e",
        action="store_true",
        help="Opt in to LongBench-E. The default and formal experiment use LongBench.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Stop on the first failed sample; default prints the error and skips it.",
    )
    return parser.parse_args()


def _normalize_methods(raw_methods: list[str]) -> list[str]:
    aliases = {"full_cache": FULLCACHE, "nnls": NNLS_DISTANCE}
    methods = [aliases.get(method, method) for method in raw_methods]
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
        consumer="LongBench evaluation",
    )


def _validate_args(args: argparse.Namespace) -> None:
    for name in (
        "samples",
        "max_context_tokens",
        "budget",
        "prefill_chunk_size",
        "kvzip_chunk_size",
    ):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if args.sink_size < 0 or args.recent_size < 0:
        raise ValueError("sink and recent sizes must be non-negative")
    if args.code_query_tokens < 0:
        raise ValueError("--code-query-tokens must be non-negative")
    if args.budget < args.sink_size + args.recent_size:
        raise ValueError("budget must cover mandatory sink plus recent tokens")
    if args.max_context_tokens <= args.sink_size + args.recent_size:
        raise ValueError("max context must exceed mandatory sink plus recent regions")


def _resolve_scoring_backend(requested: str, methods: list[str]) -> str:
    """Choose the score implementation without changing estimator semantics."""

    if requested not in {"auto", "direct", "dense"}:
        raise ValueError(f"unknown scoring backend: {requested}")
    needs_dense_features = NNLS_DISTANCE in methods
    if requested == "direct" and needs_dense_features:
        raise ValueError(
            "direct scoring does not support nnls_distance; use auto or dense"
        )
    if requested == "auto":
        return "dense" if needs_dense_features else "direct"
    return requested


def _supports_arg(model, name: str) -> bool:
    try:
        return name in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


@torch.no_grad()
def _forward_context_chunk(
    model,
    token_ids: list[int],
    past_key_values,
    logical_start: int,
    device: torch.device,
):
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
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
    if _supports_arg(model, "logits_to_keep"):
        kwargs["logits_to_keep"] = 1
    return model.model(**kwargs).past_key_values


@torch.no_grad()
def prefill_context_only(
    model,
    context_ids: list[int],
    chunk_size: int,
    device: torch.device,
):
    cache = None
    for offset in range(0, len(context_ids), chunk_size):
        cache = _forward_context_chunk(
            model,
            context_ids[offset : offset + chunk_size],
            cache,
            offset,
            device,
        )
    return cache


def _direct_chunk_scores(
    attention: torch.Tensor,
    repeat_content_start: int,
    bounds: tuple[int, ...],
    coefficients: dict[str, torch.Tensor],
    methods: tuple[str, ...],
    bucket_ids: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Reduce one reconstruction chunk directly to final per-key scores.

    For non-negative weighted-max coefficients this is algebraically identical
    to materializing x[head, key, distance_bucket] and subsequently taking
    max_bucket(coefficient * x). The direct form avoids both the full feature
    tensor and its equally-sized broadcast multiplication temporary.
    """

    scores: dict[str, torch.Tensor] = {}
    group_max = attention.amax(dim=1)
    if KVZIP_MAX in methods or KVZIP_TOTAL in methods:
        if KVZIP_MAX in methods:
            scores[KVZIP_MAX] = group_max.amax(dim=1).float()
        if KVZIP_TOTAL in methods:
            scores[KVZIP_TOTAL] = group_max.float().sum(dim=1)
    content_attention = group_max[:, repeat_content_start:, :]
    keys = int(content_attention.shape[-1])
    if int(content_attention.shape[-2]) != keys:
        raise ValueError("repeated-context query suffix must match the key chunk")
    if bucket_ids is None:
        positions = torch.arange(keys, device=attention.device)
        bucket_ids = bucketize_torch(
            (positions[:, None] - positions[None, :]).abs(), bounds
        )
    if tuple(bucket_ids.shape) != (keys, keys):
        raise ValueError("bucket ids must have shape [chunk_keys, chunk_keys]")
    flat_bucket_ids = bucket_ids.reshape(-1)
    for method in methods:
        if method in MAX_WEIGHTED_METHODS:
            coefficient = coefficients[method]
            expected = (int(attention.shape[0]), len(bounds) + 1)
            if tuple(coefficient.shape) != expected:
                raise ValueError(
                    f"{method} coefficient shape must be {expected}, "
                    f"got {tuple(coefficient.shape)}"
                )
            weights = coefficient.index_select(1, flat_bucket_ids).view(
                expected[0], keys, keys
            )
            scores[method] = (
                content_attention.float() * weights
            ).amax(dim=1)
    return scores


class DirectLongBenchScoreCollector(KvzipDistanceCollector):
    """Collect final LongBench scores without dense distance features."""

    def __init__(
        self,
        model,
        bucket_upper_bounds,
        methods: list[str],
        coefficients: dict[str, np.ndarray],
    ) -> None:
        super().__init__(
            model,
            bucket_upper_bounds,
            gqa_reduce="max",
            feature_reduce="max",
            target_reduce="max",
        )
        score_methods = tuple(method for method in methods if method != FULLCACHE)
        supported = {KVZIP_MAX, KVZIP_TOTAL, *MAX_WEIGHTED_METHODS}
        unsupported = sorted(set(score_methods).difference(supported))
        if unsupported:
            raise ValueError(f"direct scoring does not support methods: {unsupported}")
        self._direct_methods = score_methods
        self._direct_coefficients = {
            method: torch.as_tensor(
                coefficients[method], dtype=torch.float32, device=self.device
            ).contiguous()
            for method in score_methods
            if method in MAX_WEIGHTED_METHODS
        }
        expected = (self.num_layers, self.num_kv_heads, self.num_buckets)
        for method, coefficient in self._direct_coefficients.items():
            if tuple(coefficient.shape) != expected:
                raise ValueError(
                    f"{method} coefficient shape must be {expected}, "
                    f"got {tuple(coefficient.shape)}"
                )
            if not bool(torch.isfinite(coefficient).all()) or bool(
                (coefficient < 0).any()
            ):
                raise ValueError(f"{method} coefficients must be finite and nonnegative")
        self._direct_scores: dict[str, torch.Tensor] | None = None
        self._direct_bucket_ids: torch.Tensor | None = None

    def reset(self, context_len: int, scoring_sink_size: int = 0) -> None:
        if context_len <= 0:
            raise ValueError("context_len must be positive")
        if not 0 <= scoring_sink_size <= context_len:
            raise ValueError("scoring_sink_size must lie inside the context")
        self._clear_streaming_state()
        self._x = None
        self._kvzip_total = None
        self._kvzip_max = None
        self._y_answer = None
        self._context_len = int(context_len)
        self._scoring_sink_size = int(scoring_sink_size)
        self._phase = None
        shape = (self.num_layers, self.num_kv_heads, context_len)
        self._direct_scores = {
            method: torch.zeros(shape, dtype=torch.float32, device=self.device)
            for method in self._direct_methods
        }

    def prepare_chunk(
        self,
        phase: str,
        q_start: int,
        q_len: int,
        key_len: int,
        *,
        score_start: int = 0,
        score_end: int = 0,
        repeat_content_start: int = 0,
    ) -> None:
        super().prepare_chunk(
            phase,
            q_start,
            q_len,
            key_len,
            score_start=score_start,
            score_end=score_end,
            repeat_content_start=repeat_content_start,
        )
        self._direct_bucket_ids = None
        if phase == "repeat":
            chunk_len = score_end - score_start
            positions = torch.arange(chunk_len, device=self.device)
            self._direct_bucket_ids = bucketize_torch(
                (positions[:, None] - positions[None, :]).abs(), self.bounds
            )

    def _make_repeat_hook(self, layer_idx: int):
        @torch.no_grad()
        def hook(module, args, kwargs, output):
            if self._phase != "repeat":
                return
            if self._direct_scores is None:
                raise RuntimeError("direct collector has no active sample")
            attention = self._recompute_kvzip_chunk_attention(module, args, kwargs)
            layer_coefficients = {
                method: coefficient[layer_idx]
                for method, coefficient in self._direct_coefficients.items()
            }
            if self._direct_bucket_ids is None:
                raise RuntimeError("direct distance buckets are not prepared")
            chunk_scores = _direct_chunk_scores(
                attention,
                self._repeat_content_start,
                self.bounds,
                layer_coefficients,
                self._direct_methods,
                self._direct_bucket_ids,
            )
            for method, score in chunk_scores.items():
                self._direct_scores[method][
                    layer_idx, :, self._score_start : self._score_end
                ].copy_(score)

        return hook

    def finish_scores(self) -> dict[str, torch.Tensor]:
        if self._direct_scores is None:
            raise RuntimeError("direct collector has no active sample")
        result = self._direct_scores
        self._direct_scores = None
        self._phase = None
        return result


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
    """Run the same official-KVzip reconstruction scorer as the PPL evaluator."""
    context_len = len(context_ids)
    score_start = sink_size
    score_end = context_len - recent_size
    if not 0 <= sink_size <= score_start < score_end <= context_len:
        raise ValueError(
            f"no score candidates: context={context_len}, sink={sink_size}, "
            f"recent={recent_size}"
        )

    collector.reset(context_len, scoring_sink_size=sink_size)
    cache = prefill_context_only(
        model, context_ids, prefill_chunk_size, collector.device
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
                cache = _forward_context_chunk(
                    model, scoring_ids, cache, context_len, collector.device
                )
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
    if isinstance(collected, dict):
        return {method: score.float() for method, score in collected.items()}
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
            predictions[method] = predict_weighted_max(collected.x, coefficient)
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
        kwargs["logits_to_keep"] = 1
    outputs = model(**kwargs)
    return outputs.past_key_values, outputs.logits[:, -1, :]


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
        cache, next_logits = _forward_lm(
            model,
            question_ids[offset : offset + chunk_size],
            cache,
            context_len + offset,
            device,
        )
    if next_logits is None:
        raise RuntimeError("question prefill produced no logits")
    return cache, next_logits


def _eos_token_ids(model, tokenizer) -> set[int]:
    value = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if value is None:
        value = tokenizer.eos_token_id
    if value is None:
        return set()
    if isinstance(value, int):
        return {int(value)}
    return {int(token_id) for token_id in value}


@torch.no_grad()
def _generate_greedy(
    model,
    tokenizer,
    cache,
    next_logits: torch.Tensor,
    full_prompt_len: int,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[str, int, int]:
    generated: list[int] = []
    eos_ids = _eos_token_ids(model, tokenizer)
    for step in range(max_new_tokens):
        next_token = next_logits.argmax(dim=-1).view(1, 1)
        token_id = int(next_token.item())
        if token_id in eos_ids:
            break
        generated.append(token_id)
        if step == max_new_tokens - 1:
            break
        cache, next_logits = _forward_lm(
            model,
            [token_id],
            cache,
            full_prompt_len + step,
            device,
        )
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text, len(generated), cache_seq_len(cache)


def _fullcache_metadata(model, context_len: int, mode: str) -> dict[str, Any]:
    layers = int(model.config.num_hidden_layers)
    heads = int(model.config.num_key_value_heads)
    total = layers * heads * context_len
    return {
        "eviction_mode": mode,
        "selected_kv_pairs_total": total,
        "effective_kv_tokens_per_layer_head_mean": float(context_len),
        "effective_kv_tokens_per_layer_head_min": context_len,
        "effective_kv_tokens_per_layer_head_max": context_len,
        "packed_context_cache_tokens": context_len,
        "packed_kv_pair_slots_total": total,
        "ragged_padding_kv_pairs_total": 0,
    }


@torch.no_grad()
def generate_all_methods(
    model,
    tokenizer,
    encoded,
    collected,
    base_context_cache,
    coefficients: dict[str, np.ndarray],
    methods: list[str],
    budget: int,
    sink_size: int,
    recent_size: int,
    prefill_chunk_size: int,
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, tuple[str, dict[str, Any]]]:
    context_len = len(encoded.context_ids)
    prompt_len = context_len + len(encoded.question_prompt_ids)
    scores = (
        _prediction_scores(collected, coefficients) if collected is not None else {}
    )
    outputs: dict[str, tuple[str, dict[str, Any]]] = {}

    global _ACTIVE_METHOD
    for method in methods:
        _ACTIVE_METHOD = method
        cache = copy.deepcopy(base_context_cache)
        mask_context = nullcontext()
        if method == FULLCACHE:
            selection = _fullcache_metadata(model, context_len, "none_fullcache")
        elif context_len <= budget:
            selection = _fullcache_metadata(
                model, context_len, "no_op_context_within_budget"
            )
        else:
            keep_masks = global_keep_masks(
                scores[method], budget, sink_size, recent_size
            )
            cache, packed_valid, selection = pack_cache_by_keep_masks(
                cache, keep_masks
            )
            mask_context = PackedCacheAttentionMask(model, packed_valid)

        with mask_context:
            cache, next_logits = _prefill_question(
                model,
                cache,
                encoded.question_prompt_ids,
                context_len,
                prefill_chunk_size,
                device,
            )
            post_question_cache_tokens = cache_seq_len(cache)
            text, generated_tokens, final_cache_tokens = _generate_greedy(
                model,
                tokenizer,
                cache,
                next_logits,
                prompt_len,
                max_new_tokens,
                device,
            )
        outputs[method] = (
            text,
            {
                **selection,
                "generated_tokens": generated_tokens,
                "post_question_cache_tokens_physical": post_question_cache_tokens,
                "final_cache_tokens_physical": final_cache_tokens,
            },
        )
        del cache, next_logits
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _ACTIVE_METHOD = "shared_pipeline"
    return outputs


def write_outputs(
    output_path: str | Path,
    payload: dict[str, Any],
    methods: list[str],
    tasks: list[str],
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    rows = build_summary_rows(payload["results"], tasks)
    write_summary_csv(output.with_suffix(".csv"), rows, methods)
    output.with_suffix(".md").write_text(
        format_markdown_summary(rows, methods) + "\n", encoding="utf-8"
    )


def _error_record(
    task: str,
    method: str,
    item: dict[str, Any],
    context_length: int | None,
    current_input_length: int | None,
    exception: Exception,
) -> dict[str, Any]:
    error = f"{type(exception).__name__}: {exception}"
    print(
        f"ERROR: task={task}, method={method}, "
        f"source_index={item.get('_eval_source_index')}, "
        f"current_input_length={current_input_length if current_input_length is not None else 'unknown'}, "
        f"context_length={context_length if context_length is not None else 'unknown'}, "
        f"{error}",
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
        "context_length": context_length,
        "current_input_length": current_input_length,
        "error": error,
    }


def main() -> None:
    global _ACTIVE_METHOD
    args = parse_args()
    methods = _normalize_methods(args.methods)
    _validate_args(args)
    scoring_backend = _resolve_scoring_backend(args.scoring_backend, methods)
    coefficients, coefficient_metadata, feature_reduce = _load_coefficient_bundle(
        args.coefficients, methods
    )
    bounds = tuple(int(value) for value in coefficient_metadata["bucket_upper_bounds"])

    torch.manual_seed(42)
    np.random.seed(42)
    print("=" * 80)
    print("LongBench query-agnostic KVzip evaluation")
    print(f"model={args.model}")
    print(f"data_dir={args.data_dir}, longbench_e={args.longbench_e}")
    print(
        f"tasks={args.tasks}, split=[{args.start_index},"
        f"{args.start_index + args.samples})"
    )
    print(f"methods={methods}")
    print(f"scoring_backend={scoring_backend}")
    print(f"distance_feature_reduce={feature_reduce}")
    print(
        f"global budget={args.budget}, sink={args.sink_size}, "
        f"recent={args.recent_size}, max_context={args.max_context_tokens}"
    )
    print(f"code query suffix={args.code_query_tokens} tokens")
    print("eviction=physically_compacted_ragged_cache")
    print("=" * 80, flush=True)

    task_data = {
        task: load_longbench_data(
            args.data_dir,
            task,
            samples=args.samples,
            start_index=args.start_index,
            longbench_e=args.longbench_e,
        )
        for task in args.tasks
    }
    model, tokenizer = load_qwen3(args.model, args.device, args.dtype)
    device = next(model.parameters()).device
    signature = model_signature(model)
    if (
        coefficient_metadata.get("model", {}).get("config_sha256")
        != signature.get("config_sha256")
    ):
        raise ValueError("coefficient/model signatures do not match")
    if scoring_backend == "direct":
        collector = DirectLongBenchScoreCollector(
            model, bounds, methods, coefficients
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
            "schema_version": 2,
            "task": "longbench_query_agnostic_generation_after_global_kvzip_eviction",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "arguments": vars(args),
            "model": signature,
            "model_path": str(Path(args.model).resolve()),
            "data_dir": str(Path(args.data_dir).resolve()),
            "longbench_e": bool(args.longbench_e),
            "tasks": list(args.tasks),
            "methods": methods,
            "scoring_backend": scoring_backend,
            "coefficient_path": str(Path(args.coefficients).resolve()),
            "coefficient_metadata_path": str(
                (Path(args.coefficients).parent / "metadata.json").resolve()
            ),
            "coefficient_methods_loaded": sorted(coefficients),
            "distance_feature_reduce": feature_reduce,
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
            "budget_strategy": "global_non_uniform",
            "global_budget_scope": "all_layers_and_kv_heads_per_sample",
            "eviction_execution": "physically_compacted_ragged_cache_with_masked_dense_padding",
            "query_agnostic_boundary": "evict_after_reusable_context_before_query",
            "code_query_policy": "last_tokens_before_completion_cue",
            "code_query_tokens": args.code_query_tokens,
            "kvzip_scoring": coefficient_metadata.get("kvzip_scoring"),
            "distance_bucket_upper_bounds": list(bounds),
            "nnls_feature_reduce": (
                feature_reduce if NNLS_DISTANCE in coefficients else None
            ),
            "chat_template_policy": "longbench_official",
            "chat_template_excluded_tasks": sorted(NO_CHAT_TASKS),
            "task_chat_template": {
                task: should_apply_chat_template(task, not args.no_chat_template)
                for task in args.tasks
            },
            "task_max_generation_tokens": {
                task: TASK_MAX_GEN[task] for task in args.tasks
            },
            "generation": "greedy_argmax_do_sample_false",
            "error_policy": "print_and_skip_entire_sample_for_paired_comparison",
        },
        "results": {method: {} for method in methods},
    }

    try:
        for task in args.tasks:
            data = task_data[task]
            predictions = {method: [] for method in methods}
            details = {method: [] for method in methods}
            evaluated_data: list[dict[str, Any]] = []
            skipped: list[dict[str, Any]] = []
            for item in tqdm(data, desc=task):
                context_length: int | None = None
                current_input_length: int | None = None
                collected = None
                base_cache = None
                try:
                    encoded = encode_longbench_query_agnostic_sample(
                        tokenizer,
                        task,
                        item,
                        args.max_context_tokens,
                        use_chat_template=not args.no_chat_template,
                        code_query_tokens=args.code_query_tokens,
                    )
                    context_length = len(encoded.context_ids)
                    current_input_length = (
                        context_length + len(encoded.question_prompt_ids)
                    )
                    if context_length > args.budget:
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
                            model,
                            encoded.context_ids,
                            args.prefill_chunk_size,
                            device,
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
                        _error_record(
                            task,
                            _ACTIVE_METHOD,
                            item,
                            context_length,
                            current_input_length,
                            exception,
                        )
                    )
                    _ACTIVE_METHOD = "shared_pipeline"
                    collected = None
                    base_cache = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if args.strict:
                        raise
                    continue

                evaluated_data.append(item)
                for method in methods:
                    prediction, generation_metadata = generated[method]
                    predictions[method].append(
                        postprocess_prediction(task, prediction)
                    )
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
                    evaluated_data,
                    details[method],
                )
                result.update(
                    {
                        "requested_n": len(data),
                        "skipped": len(skipped),
                        "skipped_details": skipped,
                    }
                )
                payload["results"][method][task] = result
            write_outputs(args.output, payload, methods, args.tasks)
    finally:
        collector.close()

    rows = build_summary_rows(payload["results"], args.tasks)
    print(format_markdown_summary(rows, methods))
    output = Path(args.output)
    print(f"JSON: {output.resolve()}")
    print(f"CSV:  {output.with_suffix('.csv').resolve()}")
    print(f"MD:   {output.with_suffix('.md').resolve()}")


if __name__ == "__main__":
    main()
