#!/usr/bin/env python3
"""Benchmark KVzip preprocessing and real-cache off-policy decoding.

This is intentionally independent of ``evaluate_kvzip_ppl.py``.  Each method
rebuilds its own context cache, compressed methods physically replace dropped
KV tensors before the decode phase, and no full-cache copy remains resident
while decode memory is measured.  PPL follows the old evaluator's chunked
teacher-forcing path and can be checked automatically against one of its JSON
outputs.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import inspect
import json
import math
import sys
import time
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

from kvzip_corr.collector import (  # noqa: E402
    KvzipDistanceCollector,
    _crop_cache,
    _official_qwen3_repeat_input,
    load_qwen3,
    model_signature,
    scoring_chunk_ranges,
)
from kvzip_corr.coefficients import load_distance_coefficient_bundle  # noqa: E402
from kvzip_corr.data import encode_query_agnostic_sample, iter_longalign  # noqa: E402
from kvzip_corr.efficiency import (  # noqa: E402
    kvzip_max_score,
    weighted_distance_score,
)
from kvzip_corr.ppl import (  # noqa: E402
    FULLCACHE,
    KVZIP_MAX,
    MAX_WEIGHTED_ISOTONIC,
    cache_seq_len,
    global_keep_masks,
    nll_stats,
)
from kvzip_corr.ragged_cache import (  # noqa: E402
    RaggedHeadCache,
    RaggedQwen3Attention,
    pack_cache_to_ragged,
    ragged_attention_mask_mapping,
)


MODEL_PATH = "/root/data-public/huggingface-models/Qwen/Qwen3-4B"
LONGALIGN_PATH = "/root/data-public/huggingface-datasets/THUDM/LongAlign-10k/long.jsonl"
COEFFICIENTS_PATH = (
    ROOT
    / "artifacts/kvzip_distance_uniform50_isotonic_128samples_0719"
    / "max_weighted_coefficients.npz"
)
METHODS = (FULLCACHE, KVZIP_MAX, MAX_WEIGHTED_ISOTONIC)
GIB = float(1024**3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Independent KVzip real-eviction efficiency and PPL benchmark"
    )
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--data", default=LONGALIGN_PATH)
    parser.add_argument("--coefficients", default=str(COEFFICIENTS_PATH))
    parser.add_argument(
        "--output",
        default=str(ROOT / "artifacts/kvzip_efficiency/efficiency_metrics.json"),
    )
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--start-index", type=int, default=256)
    parser.add_argument("--num-samples", type=int, default=30)
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    parser.add_argument("--max-answer-tokens", type=int, default=256)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--sink-size", type=int, default=32)
    parser.add_argument("--recent-size", type=int, default=512)
    parser.add_argument("--prefill-chunk-size", type=int, default=128)
    parser.add_argument("--kvzip-chunk-size", type=int, default=2000)
    parser.add_argument(
        "--ppl-chunk-size",
        type=int,
        default=128,
        help="Must match QUERY_CHUNK_SIZE in the reference PPL run",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument(
        "--reference-ppl-json",
        default=None,
        help="Optional JSON produced by scripts/evaluate_kvzip_ppl.py",
    )
    parser.add_argument("--ppl-atol", type=float, default=1e-2)
    parser.add_argument("--ppl-rtol", type=float, default=1e-5)
    parser.add_argument(
        "--strict-ppl-match",
        action="store_true",
        help="Exit non-zero if any comparable row differs from reference PPL",
    )
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> list[str]:
    methods = [str(method) for method in args.methods]
    unknown = sorted(set(methods).difference(METHODS))
    if unknown:
        raise ValueError(f"unsupported methods {unknown}; choose from {METHODS}")
    if len(methods) != len(set(methods)):
        raise ValueError("--methods must not contain duplicates")
    for name in (
        "num_samples",
        "max_context_tokens",
        "max_answer_tokens",
        "budget",
        "prefill_chunk_size",
        "kvzip_chunk_size",
        "ppl_chunk_size",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if args.sink_size < 0 or args.recent_size < 0:
        raise ValueError("sink and recent sizes must be non-negative")
    if args.budget < args.sink_size + args.recent_size:
        raise ValueError("budget must cover mandatory sink plus recent tokens")
    if args.strict_ppl_match and not args.reference_ppl_json:
        raise ValueError("--strict-ppl-match requires --reference-ppl-json")
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("efficiency measurement requires an available CUDA device")
    return methods


def _supports_arg(model, name: str) -> bool:
    try:
        return name in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()


def _start_cuda_phase(device: torch.device) -> float:
    _cleanup_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    return time.perf_counter()


def _finish_cuda_phase(device: torch.device, started_at: float) -> dict[str, float]:
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started_at
    return {
        "latency_s": float(elapsed),
        "peak_allocated_gb": float(torch.cuda.max_memory_allocated(device) / GIB),
        "peak_reserved_gb": float(torch.cuda.max_memory_reserved(device) / GIB),
    }


def _timed_cuda_call(device: torch.device, function, *args, **kwargs):
    torch.cuda.synchronize(device)
    started_at = time.perf_counter()
    result = function(*args, **kwargs)
    torch.cuda.synchronize(device)
    return result, float(time.perf_counter() - started_at)


@torch.no_grad()
def _forward_base(
    model,
    token_ids: list[int],
    logical_start: int,
    cache,
    device: torch.device,
):
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "past_key_values": cache,
        "use_cache": True,
    }
    if _supports_arg(model, "position_ids"):
        kwargs["position_ids"] = torch.arange(
            logical_start,
            logical_start + len(token_ids),
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)
    outputs = model.model(**kwargs)
    return outputs.past_key_values


@torch.no_grad()
def _prefill_context(
    model, context_ids: list[int], chunk_size: int, device: torch.device
):
    cache = None
    for offset in range(0, len(context_ids), chunk_size):
        cache = _forward_base(
            model,
            context_ids[offset : offset + chunk_size],
            offset,
            cache,
            device,
        )
    if cache_seq_len(cache) != len(context_ids):
        raise RuntimeError("context prefill cache length mismatch")
    return cache


class EfficiencyScoreCollector(KvzipDistanceCollector):
    """Collect only the final score needed by one benchmark method."""

    def __init__(
        self,
        model,
        bucket_upper_bounds,
        method: str,
        coefficients: np.ndarray | None = None,
    ) -> None:
        super().__init__(
            model,
            bucket_upper_bounds,
            gqa_reduce="max",
            feature_reduce="max",
            target_reduce="max",
        )
        if method not in (KVZIP_MAX, MAX_WEIGHTED_ISOTONIC):
            raise ValueError(f"unsupported scoring method: {method}")
        self.method = method
        self._method_scores: torch.Tensor | None = None
        self._method_coefficients: torch.Tensor | None = None
        if method == MAX_WEIGHTED_ISOTONIC:
            if coefficients is None:
                raise ValueError("isotonic scoring requires coefficients")
            value = torch.as_tensor(
                coefficients, dtype=torch.float32, device=self.device
            ).contiguous()
            expected = (self.num_layers, self.num_kv_heads, self.num_buckets)
            if tuple(value.shape) != expected:
                raise ValueError(f"coefficient shape must be {expected}, got {tuple(value.shape)}")
            if not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
                raise ValueError("coefficients must be finite and non-negative")
            self._method_coefficients = value

    def reset_method_scores(self, context_len: int, scoring_sink_size: int) -> None:
        self._remove_hooks()
        self._clear_streaming_state()
        self._x = None
        self._kvzip_total = None
        self._kvzip_max = None
        self._y_answer = None
        self._context_len = int(context_len)
        self._scoring_sink_size = int(scoring_sink_size)
        self._phase = None
        self._method_scores = torch.zeros(
            (self.num_layers, self.num_kv_heads, context_len),
            dtype=torch.float32,
            device=self.device,
        )

    def finish_method_scores(self) -> torch.Tensor:
        if self._method_scores is None:
            raise RuntimeError("collector has no active efficiency sample")
        result = self._method_scores
        self._method_scores = None
        self._phase = None
        return result

    def _make_efficiency_hook(self, layer_idx: int):
        @torch.no_grad()
        def hook(module, args, kwargs, output):
            if self._phase != "repeat":
                return
            if self._method_scores is None:
                raise RuntimeError("efficiency score output is not initialized")
            attention = self._recompute_kvzip_chunk_attention(module, args, kwargs)
            if self.method == KVZIP_MAX:
                score = kvzip_max_score(attention)
            else:
                assert self._method_coefficients is not None
                score = weighted_distance_score(
                    attention,
                    self._repeat_content_start,
                    self.bounds,
                    self._method_coefficients[layer_idx],
                )
            self._method_scores[
                layer_idx, :, self._score_start : self._score_end
            ].copy_(score)

        return hook


@torch.no_grad()
def _score_reconstruction_chunks(
    model,
    tokenizer,
    collector: EfficiencyScoreCollector,
    cache,
    context_ids: list[int],
    kvzip_chunk_size: int,
    sink_size: int,
    recent_size: int,
    device: torch.device,
):
    context_len = len(context_ids)
    score_start = sink_size
    score_end = context_len - recent_size
    if not 0 <= score_start < score_end <= context_len:
        raise ValueError(
            f"no scoring candidates: context={context_len}, sink={sink_size}, recent={recent_size}"
        )

    collector._install_hooks(collector._make_efficiency_hook)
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
                cache = _forward_base(
                    model, scoring_ids, context_len, cache, device
                )
            finally:
                if cache is not None:
                    _crop_cache(cache, context_len)
            previous_chunk = current_chunk
    finally:
        collector._remove_hooks()

    if cache_seq_len(cache) != context_len:
        raise RuntimeError("reconstruction input leaked into the context cache")
    return cache


def _fullcache_metadata(model, context_len: int) -> dict[str, Any]:
    layers = int(model.config.num_hidden_layers)
    heads = int(model.config.num_key_value_heads)
    pairs = layers * heads * context_len
    head_dim = int(model.config.head_dim)
    element_size = int(next(model.parameters()).element_size())
    return {
        "eviction_mode": "none_fullcache",
        "selected_kv_pairs_total": pairs,
        "effective_kv_tokens_per_layer_head_mean": float(context_len),
        "effective_kv_tokens_per_layer_head_min": context_len,
        "effective_kv_tokens_per_layer_head_max": context_len,
        "packed_context_cache_tokens": context_len,
        "packed_kv_pair_slots_total": pairs,
        "ragged_padding_kv_pairs_total": 0,
        "ragged_context_kv_pairs_total": pairs,
        "ragged_future_capacity_tokens_per_head": 0,
        "ragged_storage_kv_pairs_capacity_total": pairs,
        "ragged_storage_bytes_capacity": pairs * head_dim * element_size * 2,
    }


@torch.no_grad()
def _build_method_cache(
    model,
    tokenizer,
    collector: EfficiencyScoreCollector | None,
    method: str,
    context_ids: list[int],
    prefill_chunk_size: int,
    kvzip_chunk_size: int,
    budget: int,
    sink_size: int,
    recent_size: int,
    future_capacity: int,
    device: torch.device,
):
    phase_started = _start_cuda_phase(device)
    scoring_setup_s = 0.0
    if collector is not None:
        setup_started = time.perf_counter()
        collector.reset_method_scores(len(context_ids), sink_size)
        torch.cuda.synchronize(device)
        scoring_setup_s = time.perf_counter() - setup_started

    cache, context_prefill_s = _timed_cuda_call(
        device, _prefill_context, model, context_ids, prefill_chunk_size, device
    )
    scoring_s = 0.0
    selection_eviction_s = 0.0

    if method == FULLCACHE:
        selection_metadata = _fullcache_metadata(model, len(context_ids))
    else:
        assert collector is not None
        cache, scoring_s = _timed_cuda_call(
            device,
            _score_reconstruction_chunks,
            model,
            tokenizer,
            collector,
            cache,
            context_ids,
            kvzip_chunk_size,
            sink_size,
            recent_size,
            device,
        )
        scores = collector.finish_method_scores()

        def select_and_pack():
            keep_masks = global_keep_masks(
                scores, budget, sink_size, recent_size
            )
            return pack_cache_to_ragged(
                cache,
                keep_masks,
                future_capacity=future_capacity,
                num_query_heads=int(model.config.num_attention_heads),
            )

        (cache, selection_metadata), selection_eviction_s = (
            _timed_cuda_call(device, select_and_pack)
        )
        del scores

    phase_metrics = _finish_cuda_phase(device, phase_started)
    phase_metrics.update(
        {
            "context_prefill_s": context_prefill_s,
            "chunk_scoring_s": scoring_s,
            "scoring_setup_s": float(scoring_setup_s),
            "selection_eviction_s": selection_eviction_s,
        }
    )
    return cache, selection_metadata, phase_metrics


@torch.no_grad()
def _forward_lm(
    model,
    token_ids: list[int],
    cache,
    logical_start: int,
    device: torch.device,
    logits_to_keep: int,
):
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    logical_cache_start = cache_seq_len(cache)
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "past_key_values": cache,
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
            logical_cache_start,
            logical_cache_start + len(token_ids),
            dtype=torch.long,
            device=device,
        )
    if isinstance(cache, RaggedHeadCache):
        # Causality is handled by varlen FlashAttention.  A mapping bypasses
        # Transformers' dense [query, key] causal-mask construction.
        kwargs["attention_mask"] = ragged_attention_mask_mapping(model)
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
def _score_answer_for_ppl(
    model,
    cache,
    next_logits: torch.Tensor,
    answer_ids: list[int],
    full_prompt_len: int,
    chunk_size: int,
    device: torch.device,
) -> list[float]:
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
    return losses


@torch.no_grad()
def _decode_off_policy_one_token(
    model,
    cache,
    answer_ids: list[int],
    full_prompt_len: int,
    device: torch.device,
):
    # The question prefill already predicts answer_ids[0].  Feeding each known
    # answer token except the last reproduces autoregressive one-token cache
    # updates without sampling; this is off-policy decoding.
    decode_inputs = answer_ids[:-1]
    for offset, token_id in enumerate(decode_inputs):
        cache, logits = _forward_lm(
            model,
            [token_id],
            cache,
            full_prompt_len + offset,
            device,
            logits_to_keep=1,
        )
        del logits
    return cache, len(decode_inputs)


@torch.no_grad()
def evaluate_method_sample(
    model,
    tokenizer,
    collector: EfficiencyScoreCollector | None,
    method: str,
    encoded,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    context_len = len(encoded.context_ids)
    future_capacity = len(encoded.question_prompt_ids) + max(
        len(encoded.answer_ids) - 1, 0
    )
    cache, selection, preprocess = _build_method_cache(
        model,
        tokenizer,
        collector,
        method,
        encoded.context_ids,
        args.prefill_chunk_size,
        args.kvzip_chunk_size,
        args.budget,
        args.sink_size,
        args.recent_size,
        future_capacity,
        device,
    )

    # Ensure score tensors and the source storage replaced during packing have
    # been released before any post-eviction memory measurement begins.
    _cleanup_cuda(device)
    mask_context = (
        RaggedQwen3Attention(model)
        if isinstance(cache, RaggedHeadCache)
        else nullcontext()
    )
    prompt_len = context_len + len(encoded.question_prompt_ids)

    with mask_context:
        question_started = _start_cuda_phase(device)
        cache, next_logits = _prefill_question(
            model,
            cache,
            encoded.question_prompt_ids,
            context_len,
            args.prefill_chunk_size,
            device,
        )
        question_metrics = _finish_cuda_phase(device, question_started)

        # PPL correctness uses exactly the old evaluator's chunked teacher-
        # forcing shape.  Its cache copy and loss computation are deliberately
        # outside every efficiency phase.
        ppl_cache = copy.deepcopy(cache)
        token_nlls = _score_answer_for_ppl(
            model,
            ppl_cache,
            next_logits,
            encoded.answer_ids,
            prompt_len,
            args.ppl_chunk_size,
            device,
        )
        del ppl_cache, next_logits
        _cleanup_cuda(device)

        decode_started = _start_cuda_phase(device)
        cache, decode_tokens = _decode_off_policy_one_token(
            model,
            cache,
            encoded.answer_ids,
            prompt_len,
            device,
        )
        decode_metrics = _finish_cuda_phase(device, decode_started)
        if isinstance(cache, RaggedHeadCache):
            final_physical_len = cache.max_head_length()
            final_kv_pairs_used = cache.physical_kv_pairs_used
            final_kv_pairs_capacity = cache.physical_kv_pairs_capacity
            final_storage_bytes = sum(
                layer.keys.numel() * layer.keys.element_size()
                + layer.values.numel() * layer.values.element_size()
                for layer in cache.ragged_layers
            )
        else:
            final_physical_len = cache_seq_len(cache)
            final_kv_pairs_used = 0
            final_storage_bytes = 0
            for layer in cache.layers:
                if not getattr(layer, "is_initialized", False):
                    continue
                head_dim = int(layer.keys.shape[-1])
                final_kv_pairs_used += int(layer.keys.numel() // head_dim)
                final_storage_bytes += int(
                    layer.keys.numel() * layer.keys.element_size()
                    + layer.values.numel() * layer.values.element_size()
                )
            final_kv_pairs_capacity = final_kv_pairs_used

    ppl = nll_stats(token_nlls)
    decode_s = decode_metrics["latency_s"]
    result = {
        "ppl_total_nll": ppl["total_nll"],
        "ppl_num_tokens": ppl["num_tokens"],
        "ppl_nll": ppl["nll"],
        "ppl": ppl["ppl"],
        "prefill_scoring_latency_s": (
            preprocess["scoring_setup_s"]
            + preprocess["context_prefill_s"]
            + preprocess["chunk_scoring_s"]
        ),
        "preprocessing_latency_s": preprocess["latency_s"],
        "context_prefill_latency_s": preprocess["context_prefill_s"],
        "chunk_scoring_latency_s": preprocess["chunk_scoring_s"],
        "scoring_setup_latency_s": preprocess["scoring_setup_s"],
        "selection_eviction_latency_s": preprocess["selection_eviction_s"],
        "prefill_scoring_peak_allocated_gb": preprocess["peak_allocated_gb"],
        "prefill_scoring_peak_reserved_gb": preprocess["peak_reserved_gb"],
        "question_prefill_latency_s": question_metrics["latency_s"],
        "question_prefill_peak_allocated_gb": question_metrics["peak_allocated_gb"],
        "question_prefill_peak_reserved_gb": question_metrics["peak_reserved_gb"],
        "decode_forward_tokens": decode_tokens,
        "decode_latency_s": decode_s,
        "decode_latency_ms_per_token": (
            1000.0 * decode_s / decode_tokens if decode_tokens else 0.0
        ),
        "decode_throughput_tokens_s": (
            decode_tokens / decode_s if decode_s > 0 else 0.0
        ),
        "decode_peak_allocated_gb": decode_metrics["peak_allocated_gb"],
        "decode_peak_reserved_gb": decode_metrics["peak_reserved_gb"],
        "final_cache_tokens_physical": final_physical_len,
        "final_kv_pairs_used_total": final_kv_pairs_used,
        "final_kv_pairs_capacity_total": final_kv_pairs_capacity,
        "final_kv_storage_gb": float(final_storage_bytes / GIB),
        **selection,
    }
    del cache, token_nlls
    _cleanup_cuda(device)
    return result


def _group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)
    return grouped


def summarize_rows(rows: list[dict[str, Any]], methods: list[str]) -> dict[str, Any]:
    grouped = _group_rows(rows)
    summary: dict[str, Any] = {}
    for method in methods:
        values = grouped.get(method, [])
        ppl_tokens = sum(row["ppl_num_tokens"] for row in values)
        ppl_total = sum(row["ppl_total_nll"] for row in values)
        decode_tokens = sum(row["decode_forward_tokens"] for row in values)
        decode_seconds = sum(row["decode_latency_s"] for row in values)
        summary[method] = {
            "examples": len(values),
            "context_tokens_mean": (
                float(np.mean([row["context_tokens"] for row in values]))
                if values
                else 0.0
            ),
            "ppl_tokens": int(ppl_tokens),
            "ppl_nll_micro": float(ppl_total / ppl_tokens) if ppl_tokens else 0.0,
            "ppl_micro": (
                float(math.exp(min(ppl_total / ppl_tokens, 80.0)))
                if ppl_tokens
                else 1.0
            ),
            "prefill_scoring_latency_s_mean": (
                float(np.mean([row["prefill_scoring_latency_s"] for row in values]))
                if values
                else 0.0
            ),
            "preprocessing_latency_s_mean": (
                float(np.mean([row["preprocessing_latency_s"] for row in values]))
                if values
                else 0.0
            ),
            "context_prefill_latency_s_mean": (
                float(np.mean([row["context_prefill_latency_s"] for row in values]))
                if values
                else 0.0
            ),
            "chunk_scoring_latency_s_mean": (
                float(np.mean([row["chunk_scoring_latency_s"] for row in values]))
                if values
                else 0.0
            ),
            "selection_eviction_latency_s_mean": (
                float(np.mean([row["selection_eviction_latency_s"] for row in values]))
                if values
                else 0.0
            ),
            "prefill_scoring_peak_allocated_gb_max": max(
                (row["prefill_scoring_peak_allocated_gb"] for row in values),
                default=0.0,
            ),
            "prefill_scoring_peak_reserved_gb_max": max(
                (row["prefill_scoring_peak_reserved_gb"] for row in values),
                default=0.0,
            ),
            "question_prefill_latency_s_mean": (
                float(np.mean([row["question_prefill_latency_s"] for row in values]))
                if values
                else 0.0
            ),
            "decode_forward_tokens": int(decode_tokens),
            "decode_latency_s_total": float(decode_seconds),
            "decode_latency_ms_per_token": (
                1000.0 * decode_seconds / decode_tokens if decode_tokens else 0.0
            ),
            "decode_throughput_tokens_s": (
                decode_tokens / decode_seconds if decode_seconds > 0 else 0.0
            ),
            "decode_peak_allocated_gb_max": max(
                (row["decode_peak_allocated_gb"] for row in values), default=0.0
            ),
            "decode_peak_reserved_gb_max": max(
                (row["decode_peak_reserved_gb"] for row in values), default=0.0
            ),
            "effective_kv_tokens_per_layer_head_mean": (
                float(
                    np.mean(
                        [
                            row["effective_kv_tokens_per_layer_head_mean"]
                            for row in values
                        ]
                    )
                )
                if values
                else 0.0
            ),
            "effective_kv_tokens_per_layer_head_min": min(
                (row["effective_kv_tokens_per_layer_head_min"] for row in values),
                default=0,
            ),
            "effective_kv_tokens_per_layer_head_max": max(
                (row["effective_kv_tokens_per_layer_head_max"] for row in values),
                default=0,
            ),
            "packed_context_cache_tokens_mean": (
                float(np.mean([row["packed_context_cache_tokens"] for row in values]))
                if values
                else 0.0
            ),
            "final_kv_pairs_used_total_mean": (
                float(np.mean([row["final_kv_pairs_used_total"] for row in values]))
                if values
                else 0.0
            ),
            "final_kv_pairs_capacity_total_mean": (
                float(
                    np.mean([row["final_kv_pairs_capacity_total"] for row in values])
                )
                if values
                else 0.0
            ),
            "final_kv_storage_gb_mean": (
                float(np.mean([row["final_kv_storage_gb"] for row in values]))
                if values
                else 0.0
            ),
        }

    baseline = summary.get(FULLCACHE)
    comparisons: dict[str, Any] = {}
    if baseline and baseline["examples"]:
        for method in methods:
            if method == FULLCACHE or not summary[method]["examples"]:
                continue
            current = summary[method]

            def percent(key: str) -> float:
                denominator = float(baseline[key])
                return (
                    100.0 * (float(current[key]) / denominator - 1.0)
                    if denominator
                    else 0.0
                )

            comparisons[f"{method}_vs_{FULLCACHE}"] = {
                "prefill_scoring_latency_percent": percent(
                    "prefill_scoring_latency_s_mean"
                ),
                "prefill_scoring_peak_allocated_percent": percent(
                    "prefill_scoring_peak_allocated_gb_max"
                ),
                "decode_latency_percent": percent("decode_latency_ms_per_token"),
                "decode_throughput_percent": percent("decode_throughput_tokens_s"),
                "decode_peak_allocated_percent": percent(
                    "decode_peak_allocated_gb_max"
                ),
            }
    summary["comparisons"] = comparisons
    return summary


def _fmt_change(value: float | None) -> str:
    return "-" if value is None else f"{value:+.2f}%"


def pairwise_ppl_win_loss(
    rows: list[dict[str, Any]], methods: list[str]
) -> dict[str, Any]:
    """Count per-sample PPL wins and losses for every ordered pair of methods.

    A "win" for method A vs method B means A has lower PPL on that sample.
    """
    by_sample: dict[int, dict[str, float]] = defaultdict(dict)
    for row in rows:
        by_sample[row["source_index"]][row["method"]] = float(row["ppl"])

    pairwise: dict[str, dict[str, Any]] = {}
    for method_a in methods:
        for method_b in methods:
            if method_a == method_b:
                continue
            wins = 0
            losses = 0
            ties = 0
            diffs: list[float] = []
            for sample_idx in sorted(by_sample):
                ppls = by_sample[sample_idx]
                if method_a not in ppls or method_b not in ppls:
                    continue
                diff = float(ppls[method_b] - ppls[method_a])  # positive → A better
                diffs.append(diff)
                if diff > 0:
                    wins += 1
                elif diff < 0:
                    losses += 1
                else:
                    ties += 1
            total = wins + losses + ties
            pairwise[f"{method_a}_vs_{method_b}"] = {
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "total": total,
                "win_rate": wins / total if total else 0.0,
                "mean_diff": float(np.mean(diffs)) if diffs else 0.0,
                "median_diff": float(np.median(diffs)) if diffs else 0.0,
                "max_win": float(max(diffs)) if diffs else 0.0,
                "max_loss": float(min(diffs)) if diffs else 0.0,
            }
    return pairwise


def format_ppl_win_loss(pairwise: dict[str, Any], methods: list[str]) -> str:
    """Render pairwise PPL win/loss as a markdown table."""
    lines = [
        "|comparison|wins|losses|ties|win rate|mean ΔPPL|median ΔPPL|max win|max loss|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method_a in methods:
        for method_b in methods:
            if method_a == method_b:
                continue
            key = f"{method_a}_vs_{method_b}"
            stats = pairwise.get(key, {})
            if not stats:
                continue
            lines.append(
                f"|{method_a} vs {method_b}|"
                f"{stats['wins']}|{stats['losses']}|{stats['ties']}|"
                f"{stats['win_rate']:.1%}|"
                f"{stats['mean_diff']:+.4f}|"
                f"{stats['median_diff']:+.4f}|"
                f"{stats['max_win']:+.4f}|"
                f"{stats['max_loss']:+.4f}|"
            )
    return "\n".join(lines)


def markdown_summary(
    summary: dict[str, Any],
    methods: list[str],
    pairwise_win_loss: dict[str, Any] | None = None,
) -> str:
    comparisons = summary.get("comparisons", {})
    preprocessing = [
        "|method|examples|prefill+scoring (s)|end-to-end incl. eviction (s)|context prefill (s)|chunk scoring (s)|eviction (s)|peak allocated (GB)|vs full time|vs full peak|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    decoding = [
        "|method|decode tokens|latency (ms/token)|throughput (tokens/s)|peak allocated (GB)|final KV storage (GB)|vs full latency|vs full throughput|vs full peak|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ppl = [
        "|method|examples|PPL tokens|NLL micro|PPL micro|KV mean|min|max|flat KV/head|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        values = summary.get(method, {})
        change = comparisons.get(f"{method}_vs_{FULLCACHE}", {})
        preprocessing.append(
            f"|{method}|{values.get('examples', 0)}|"
            f"{values.get('prefill_scoring_latency_s_mean', 0.0):.4f}|"
            f"{values.get('preprocessing_latency_s_mean', 0.0):.4f}|"
            f"{values.get('context_prefill_latency_s_mean', 0.0):.4f}|"
            f"{values.get('chunk_scoring_latency_s_mean', 0.0):.4f}|"
            f"{values.get('selection_eviction_latency_s_mean', 0.0):.4f}|"
            f"{values.get('prefill_scoring_peak_allocated_gb_max', 0.0):.3f}|"
            f"{_fmt_change(change.get('prefill_scoring_latency_percent'))}|"
            f"{_fmt_change(change.get('prefill_scoring_peak_allocated_percent'))}|"
        )
        decoding.append(
            f"|{method}|{values.get('decode_forward_tokens', 0)}|"
            f"{values.get('decode_latency_ms_per_token', 0.0):.4f}|"
            f"{values.get('decode_throughput_tokens_s', 0.0):.2f}|"
            f"{values.get('decode_peak_allocated_gb_max', 0.0):.3f}|"
            f"{values.get('final_kv_storage_gb_mean', 0.0):.3f}|"
            f"{_fmt_change(change.get('decode_latency_percent'))}|"
            f"{_fmt_change(change.get('decode_throughput_percent'))}|"
            f"{_fmt_change(change.get('decode_peak_allocated_percent'))}|"
        )
        ppl.append(
            f"|{method}|{values.get('examples', 0)}|{values.get('ppl_tokens', 0)}|"
            f"{values.get('ppl_nll_micro', 0.0):.6f}|"
            f"{values.get('ppl_micro', 1.0):.6f}|"
            f"{values.get('effective_kv_tokens_per_layer_head_mean', 0.0):.2f}|"
            f"{values.get('effective_kv_tokens_per_layer_head_min', 0)}|"
            f"{values.get('effective_kv_tokens_per_layer_head_max', 0)}|"
            f"{values.get('packed_context_cache_tokens_mean', 0.0):.2f}|"
        )
    sections = [
        "## Context prefill / scoring / physical eviction\n\n" + "\n".join(preprocessing),
        "## Off-policy one-token decoding\n\n" + "\n".join(decoding),
        "## PPL correctness\n\n" + "\n".join(ppl),
    ]
    if pairwise_win_loss:
        sections.append(
            "## Per-sample PPL win/loss\n\n"
            + format_ppl_win_loss(pairwise_win_loss, methods)
        )
    return "\n\n".join(sections)


def compare_reference_ppl(
    rows: list[dict[str, Any]],
    reference_path: str | Path,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    payload = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    references = {
        (int(row["source_index"]), str(row["method"])): row
        for row in payload.get("rows", [])
        if "source_index" in row and "method" in row
    }
    details: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for row in rows:
        key = (int(row["source_index"]), str(row["method"]))
        reference = references.get(key)
        if reference is None:
            missing.append({"source_index": key[0], "method": key[1]})
            continue
        old_nll = float(reference.get("traditional_nll", reference["nll"]))
        new_nll = float(row["ppl_nll"])
        matches = math.isclose(new_nll, old_nll, abs_tol=atol, rel_tol=rtol)
        details.append(
            {
                "source_index": key[0],
                "method": key[1],
                "new_nll": new_nll,
                "reference_nll": old_nll,
                "absolute_delta": abs(new_nll - old_nll),
                "matches": matches,
            }
        )
    mismatches = [detail for detail in details if not detail["matches"]]
    return {
        "reference_path": str(Path(reference_path).resolve()),
        "atol": float(atol),
        "rtol": float(rtol),
        "compared_rows": len(details),
        "matched_rows": len(details) - len(mismatches),
        "mismatched_rows": len(mismatches),
        "missing_rows": missing,
        "max_absolute_nll_delta": max(
            (detail["absolute_delta"] for detail in details), default=0.0
        ),
        "passed": bool(details) and not mismatches and not missing,
        "mismatches": mismatches,
    }


def write_outputs(
    output_path: str | Path,
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    methods: list[str],
    pairwise_win_loss: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_rows(rows, methods)
    if pairwise_win_loss:
        summary["pairwise_ppl_win_loss"] = pairwise_win_loss
    payload = {"metadata": metadata, "summary": summary, "rows": rows}
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if rows:
        with output.with_suffix(".csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    output.with_suffix(".md").write_text(
        markdown_summary(summary, methods, pairwise_win_loss) + "\n",
        encoding="utf-8",
    )
    return summary


def _print_error(method: str, source_index: int, context_len, error: Exception) -> dict[str, Any]:
    message = f"{type(error).__name__}: {error}"
    print(
        f"ERROR: method={method}, source_index={source_index}, "
        f"context_length={context_len if context_len is not None else 'unknown'}, "
        f"{message}",
        flush=True,
    )
    return {
        "method": method,
        "source_index": int(source_index),
        "context_length": context_len,
        "error": message,
    }


def main() -> None:
    args = parse_args()
    methods = _validate_args(args)
    coefficient_bundle, coefficient_metadata, feature_reduce = (
        load_distance_coefficient_bundle(
            args.coefficients,
            methods=(MAX_WEIGHTED_ISOTONIC,),
            consumer="efficiency benchmark",
        )
    )
    if feature_reduce != "max":
        raise ValueError("max_weighted_isotonic efficiency requires feature_reduce=max")

    torch.manual_seed(42)
    np.random.seed(42)
    print(f"Loading model: {args.model}")
    model, tokenizer = load_qwen3(args.model, args.device, args.dtype)
    device = next(model.parameters()).device
    signature = model_signature(model)
    trained_signature = coefficient_metadata.get("model", {})
    if trained_signature.get("config_sha256") != signature.get("config_sha256"):
        raise ValueError("coefficient/model signatures do not match")
    bounds = tuple(int(value) for value in coefficient_metadata["bucket_upper_bounds"])

    collectors: dict[str, EfficiencyScoreCollector] = {}
    if KVZIP_MAX in methods:
        collectors[KVZIP_MAX] = EfficiencyScoreCollector(
            model, bounds, KVZIP_MAX
        )
    if MAX_WEIGHTED_ISOTONIC in methods:
        collectors[MAX_WEIGHTED_ISOTONIC] = EfficiencyScoreCollector(
            model,
            bounds,
            MAX_WEIGHTED_ISOTONIC,
            coefficient_bundle[MAX_WEIGHTED_ISOTONIC],
        )
    _cleanup_cuda(device)
    model_allocated_gb = float(torch.cuda.memory_allocated(device) / GIB)

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    samples_metadata: list[dict[str, Any]] = []
    print(
        f"Benchmark: methods={methods}, split=[{args.start_index},"
        f"{args.start_index + args.num_samples}), max_context={args.max_context_tokens}, "
        f"budget={args.budget}, sink={args.sink_size}, recent={args.recent_size}"
    )
    try:
        iterator = iter_longalign(args.data, args.start_index, args.num_samples)
        for sample_index, sample in enumerate(
            tqdm(iterator, total=args.num_samples, desc="efficiency")
        ):
            context_len = None
            try:
                encoded = encode_query_agnostic_sample(
                    tokenizer,
                    sample,
                    args.max_context_tokens,
                    args.max_answer_tokens,
                )
                context_len = len(encoded.context_ids)
                samples_metadata.append(encoded.metadata)
            except Exception as error:
                for method in methods:
                    skipped.append(
                        _print_error(method, sample.source_index, context_len, error)
                    )
                if args.strict:
                    raise
                continue

            for method in methods:
                try:
                    metrics = evaluate_method_sample(
                        model,
                        tokenizer,
                        collectors.get(method),
                        method,
                        encoded,
                        args,
                        device,
                    )
                    row = {
                        "method": method,
                        "sample_index": sample_index,
                        "source_index": sample.source_index,
                        "sample_id": sample.sample_id,
                        "fingerprint": sample.fingerprint,
                        "context_tokens": context_len,
                        "question_prompt_tokens": len(encoded.question_prompt_ids),
                        "answer_tokens": len(encoded.answer_ids),
                        "context_truncated": encoded.metadata["context_truncated"],
                        "answer_truncated": encoded.metadata["answer_truncated"],
                        **metrics,
                    }
                    rows.append(row)
                    print(
                        f"sample={sample.source_index} method={method} "
                        f"prefill+scoring={metrics['prefill_scoring_latency_s']:.3f}s "
                        f"end_to_end={metrics['preprocessing_latency_s']:.3f}s "
                        f"decode={metrics['decode_latency_ms_per_token']:.3f}ms/token "
                        f"PPL={metrics['ppl']:.4f}",
                        flush=True,
                    )
                except Exception as error:
                    skipped.append(
                        _print_error(method, sample.source_index, context_len, error)
                    )
                    _cleanup_cuda(device)
                    if args.strict:
                        raise
    finally:
        for collector in collectors.values():
            collector.close()

    verification = None
    if args.reference_ppl_json:
        verification = compare_reference_ppl(
            rows, args.reference_ppl_json, args.ppl_atol, args.ppl_rtol
        )
        print(
            "PPL verification: "
            f"matched={verification['matched_rows']}/"
            f"{verification['compared_rows']}, "
            f"missing={len(verification['missing_rows'])}, "
            f"max_abs_delta={verification['max_absolute_nll_delta']:.8g}"
        )

    metadata = {
        "schema_version": 2,
        "task": "kvzip_real_eviction_efficiency_and_ppl",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "arguments": vars(args),
        "model": signature,
        "model_path": str(Path(args.model).resolve()),
        "data_path": str(Path(args.data).resolve()),
        "coefficient_path": str(Path(args.coefficients).resolve()),
        "methods": methods,
        "model_only_allocated_gb": model_allocated_gb,
        "timing": {
            "clock": "synchronized_wall_clock_perf_counter",
            "prefill_scoring": (
                "scoring setup + context prefill + method-specific reconstruction scoring"
            ),
            "preprocessing": (
                "context prefill + method-specific reconstruction scoring + "
                "global selection and physical cache packing"
            ),
            "question_prefill": "reported separately and excluded from decode latency",
            "decode": (
                "one-token off-policy answer forwards; first answer token is "
                "predicted by question prefill and is not a decode forward"
            ),
        },
        "memory": {
            "primary_metric": "torch.cuda.max_memory_allocated",
            "secondary_metric": "torch.cuda.max_memory_reserved",
            "reset_scope": "each phase of each method/sample",
            "compressed_cache": (
                "exact global non-uniform head allocations are flattened without "
                "padding and consumed by varlen FlashAttention"
            ),
            "future_updates": (
                "question and answer capacity is preallocated per head and appended "
                "in place; seqused_k exposes only live KV pairs to the kernel"
            ),
            "decode_measurement_has_live_fullcache_copy": False,
        },
        "ppl": {
            "strategy": "traditional teacher-forced PPL",
            "chunk_size": args.ppl_chunk_size,
            "path": "same tokenization, positions, keep mask, and chunking; varlen BF16 attention kernel",
            "measured_inside_efficiency_phase": False,
            "reference_verification": verification,
        },
        "bucket_upper_bounds": list(bounds),
        "distance_feature_reduce": feature_reduce,
        "isotonic_scoring": (
            "direct max_i(attention_i_j * coefficient_bucket_abs_i_minus_j), "
            "algebraically equal to feature materialization for nonnegative coefficients"
        ),
        "processed_samples": len(samples_metadata),
        "successful_rows": len(rows),
        "skipped": skipped,
        "samples": samples_metadata,
    }
    pairwise = pairwise_ppl_win_loss(rows, methods)
    summary = write_outputs(args.output, rows, metadata, methods, pairwise)
    print(markdown_summary(summary, methods, pairwise))
    print()
    print("## Per-sample PPL win/loss")
    for method_a in methods:
        for method_b in methods:
            if method_a == method_b:
                continue
            key = f"{method_a}_vs_{method_b}"
            stats = pairwise.get(key, {})
            if not stats:
                continue
            print(
                f"  {method_a} vs {method_b}: "
                f"{stats['wins']} wins / {stats['losses']} losses / {stats['ties']} ties "
                f"({stats['win_rate']:.1%}), "
                f"mean ΔPPL={stats['mean_diff']:+.4f}"
            )
    print()
    output = Path(args.output).resolve()
    print(f"JSON: {output}")
    print(f"CSV:  {output.with_suffix('.csv')}")
    print(f"MD:   {output.with_suffix('.md')}")

    if args.strict_ppl_match and verification and not verification["passed"]:
        raise RuntimeError("PPL verification against the old evaluator failed")


if __name__ == "__main__":
    main()
