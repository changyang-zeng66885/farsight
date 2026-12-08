from __future__ import annotations

import gc
import hashlib
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from .buckets import bucketize_torch, validate_upper_bounds


@dataclass
class CollectedKvzipAttention:
    x: torch.Tensor          # [layers, kv_heads, context_tokens, num_buckets]
    kvzip_total: torch.Tensor  # [layers, kv_heads, context_tokens] — SUM_i MAX_g A[g,i,j]
    kvzip_max: torch.Tensor    # [layers, kv_heads, context_tokens] — MAX_{g,i} A[g,i,j]
    y_answer: torch.Tensor   # [layers, kv_heads, context_tokens]
    answer_query_count: int



@dataclass
class CollectedKvzipScores:
    """Query-agnostic context-reconstruction scores, without answer labels."""

    x: torch.Tensor            # [layers, kv_heads, context_tokens, num_buckets]
    kvzip_total: torch.Tensor  # [layers, kv_heads, context_tokens]
    kvzip_max: torch.Tensor    # [layers, kv_heads, context_tokens]


@dataclass
class CollectedKvzipStream:
    """Selected training features or final evaluation scores kept on CPU."""

    token_indices: torch.Tensor
    x: torch.Tensor | None
    kvzip_total: torch.Tensor | None
    kvzip_max: torch.Tensor | None
    y_answer: torch.Tensor
    predictions: dict[str, torch.Tensor]
    answer_query_count: int


def _reduce_selected_distance_features(
    content_attention: torch.Tensor,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    bounds: Iterable[int],
    feature_reduce: str,
) -> torch.Tensor:
    """Reduce attention into exact bucket features for selected key tokens."""

    if content_attention.ndim != 3:
        raise ValueError("content_attention must have shape [heads, queries, keys]")
    heads, queries, keys = content_attention.shape
    if query_positions.shape != (queries,) or key_positions.shape != (keys,):
        raise ValueError("query/key positions do not match attention dimensions")
    if feature_reduce not in {"max", "sum"}:
        raise ValueError("feature_reduce must be max or sum")
    validated_bounds = validate_upper_bounds(bounds)
    features = torch.zeros(
        (heads, keys, len(validated_bounds) + 1),
        dtype=torch.float32,
        device=content_attention.device,
    )
    if keys == 0:
        return features

    distances = (query_positions[:, None] - key_positions[None, :]).abs()
    bucket_ids = bucketize_torch(distances, validated_bounds)
    key_slots = torch.arange(keys, device=content_attention.device).repeat(queries)
    scatter_index = (
        key_slots * features.shape[-1] + bucket_ids.reshape(-1)
    )
    for head in range(heads):
        destination = features[head].view(-1)
        values = content_attention[head].reshape(-1).float()
        if feature_reduce == "max":
            destination.scatter_reduce_(
                0, scatter_index, values, reduce="amax", include_self=True
            )
        else:
            destination.scatter_add_(0, scatter_index, values)
    return features


class KvzipDistanceCollector:
    """Collect official-KVzip scores, distance features, and answer labels.

    Core design:
    1. Context prefill builds KV cache via SDPA (no collection).
    2. Each context chunk is reconstructed independently with KVzip's repeat
       prompt. The hook reproduces KVzip's scoring attention: it retains only
       the current context chunk plus the current reconstruction input as keys,
       re-normalizes softmax over that key subset, then takes max over grouped
       query heads and input queries.
    3. Distance features use the same re-normalized attention, but only queries
       corresponding to repeated context tokens (not repeat-prompt tokens), so
       their original context positions are well-defined.
    4. Question prefill updates the cache (no collection).
    5. Answer teacher-forced forward collects answer attention to context keys.
    """

    def __init__(
        self,
        model,
        bucket_upper_bounds: Iterable[int],
        gqa_reduce: str = "max",
        feature_reduce: str = "sum",
        target_reduce: str = "max",
    ) -> None:
        if getattr(model.config, "model_type", None) != "qwen3":
            raise ValueError("this collector currently supports Qwen3 models only")
        if gqa_reduce not in {"max", "mean"}:
            raise ValueError("gqa_reduce must be 'max' or 'mean'")
        if feature_reduce not in {"sum", "max"}:
            raise ValueError("feature_reduce must be 'sum' or 'max'")
        if target_reduce not in {"sum", "mean", "max"}:
            raise ValueError("target_reduce must be one of: sum, mean, max")

        self.model = model
        self.layers = model.model.layers
        self.bounds = validate_upper_bounds(bucket_upper_bounds)
        self.num_buckets = len(self.bounds) + 1
        self.gqa_reduce = gqa_reduce
        self.feature_reduce = feature_reduce
        self.target_reduce = target_reduce
        self.num_layers = int(model.config.num_hidden_layers)
        self.num_kv_heads = int(model.config.num_key_value_heads)
        self.device = next(model.parameters()).device

        self._x: torch.Tensor | None = None
        self._kvzip_total: torch.Tensor | None = None
        self._kvzip_max: torch.Tensor | None = None
        self._y_answer: torch.Tensor | None = None
        self._streaming = False
        self._stream_token_indices: torch.Tensor | None = None
        self._stream_token_indices_device: torch.Tensor | None = None
        self._stream_x: torch.Tensor | None = None
        self._stream_y: torch.Tensor | None = None
        self._stream_kvzip_total: torch.Tensor | None = None
        self._stream_kvzip_max: torch.Tensor | None = None
        self._stream_predictions: dict[str, torch.Tensor] = {}
        self._stream_prediction_specs: dict[
            str, tuple[torch.Tensor, str]
        ] = {}
        self._stream_chunk_slice = (0, 0)
        self._stream_chunk_keys: torch.Tensor | None = None
        self._phase: str | None = None
        self._q_start = 0
        self._expected_key_len = 0
        self._context_len = 0
        self._score_start = 0
        self._score_end = 0
        self._scoring_sink_size = 0
        self._repeat_content_start = 0
        self._answer_query_count = 0
        self._handles: list = []

    def close(self) -> None:
        self._remove_hooks()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _install_hooks(self, hook_factory) -> None:
        """Install a forward hook on every layer's self_attn module."""
        self._remove_hooks()
        self._handles = [
            self.layers[layer_idx].self_attn.register_forward_hook(
                hook_factory(layer_idx), with_kwargs=True,
            )
            for layer_idx in range(self.num_layers)
        ]

    def _clear_streaming_state(self) -> None:
        self._streaming = False
        self._stream_token_indices = None
        self._stream_token_indices_device = None
        self._stream_x = None
        self._stream_y = None
        self._stream_kvzip_total = None
        self._stream_kvzip_max = None
        self._stream_predictions = {}
        self._stream_prediction_specs = {}
        self._stream_chunk_slice = (0, 0)
        self._stream_chunk_keys = None

    def reset(self, context_len: int, scoring_sink_size: int = 0) -> None:
        if context_len <= 0:
            raise ValueError("context_len must be positive")
        if not 0 <= scoring_sink_size <= context_len:
            raise ValueError("scoring_sink_size must lie inside the context")
        self._clear_streaming_state()
        self._context_len = context_len
        self._scoring_sink_size = scoring_sink_size
        shape = (self.num_layers, self.num_kv_heads, context_len)
        self._x = torch.zeros(
            (*shape, self.num_buckets), dtype=torch.float32, device=self.device
        )
        self._kvzip_total = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self._kvzip_max = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self._y_answer = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self._phase = None
        self._answer_query_count = 0

    def reset_streaming(
        self,
        context_len: int,
        token_indices: torch.Tensor | Iterable[int],
        *,
        scoring_sink_size: int = 0,
        x_output: torch.Tensor | None = None,
        y_output: torch.Tensor | None = None,
        prediction_methods: Mapping[str, tuple[Any, str]] | None = None,
        collect_baselines: bool = True,
    ) -> None:
        """Collect selected features or final scores without full sample x."""

        if context_len <= 0:
            raise ValueError("context_len must be positive")
        if not 0 <= scoring_sink_size <= context_len:
            raise ValueError("scoring_sink_size must lie inside the context")
        indices = torch.as_tensor(
            token_indices, dtype=torch.long, device="cpu"
        ).reshape(-1).contiguous()
        if indices.numel():
            if int(indices[0]) < 0 or int(indices[-1]) >= context_len:
                raise ValueError("stream token indices must lie inside the context")
            if not bool((indices[1:] > indices[:-1]).all()):
                raise ValueError(
                    "stream token indices must be strictly increasing and unique"
                )

        selected = int(indices.numel())
        feature_shape = (
            self.num_layers,
            self.num_kv_heads,
            selected,
            self.num_buckets,
        )
        score_shape = feature_shape[:3]
        if x_output is not None:
            if (
                tuple(x_output.shape) != feature_shape
                or x_output.dtype != torch.float32
                or x_output.device.type != "cpu"
            ):
                raise ValueError(
                    "stream x_output must be float32 CPU "
                    f"with shape {feature_shape}"
                )
            x_output.zero_()
        if y_output is None:
            y_output = torch.zeros(score_shape, dtype=torch.float32)
        elif (
            tuple(y_output.shape) != score_shape
            or y_output.dtype != torch.float32
            or y_output.device.type != "cpu"
        ):
            raise ValueError(
                "stream y_output must be float32 CPU "
                f"with shape {score_shape}"
            )
        else:
            y_output.zero_()

        specs: dict[str, tuple[torch.Tensor, str]] = {}
        for name, (coefficient, reduction) in (prediction_methods or {}).items():
            if reduction not in {"max", "sum"}:
                raise ValueError("stream prediction reduction must be max or sum")
            value = torch.as_tensor(
                coefficient, dtype=torch.float32, device=self.device
            )
            expected = (
                self.num_layers,
                self.num_kv_heads,
                self.num_buckets,
            )
            if tuple(value.shape) != expected:
                raise ValueError(
                    f"stream coefficient {name} must have shape {expected}"
                )
            if not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
                raise ValueError(
                    f"stream coefficient {name} must be finite and nonnegative"
                )
            specs[str(name)] = (value, reduction)
        if x_output is None and not specs and not collect_baselines:
            raise ValueError("streaming must collect features or predictions")

        self._x = None
        self._kvzip_total = None
        self._kvzip_max = None
        self._y_answer = None
        self._clear_streaming_state()
        self._streaming = True
        self._stream_token_indices = indices
        self._stream_token_indices_device = indices.to(self.device)
        self._stream_x = x_output
        self._stream_y = y_output
        self._stream_prediction_specs = specs
        self._stream_predictions = {
            name: torch.empty(score_shape, dtype=torch.float32)
            for name in specs
        }
        if collect_baselines:
            self._stream_kvzip_total = torch.empty(score_shape, dtype=torch.float32)
            self._stream_kvzip_max = torch.empty(score_shape, dtype=torch.float32)
        self._context_len = context_len
        self._scoring_sink_size = scoring_sink_size
        self._phase = None
        self._answer_query_count = 0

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
        """Set the collection phase for the next model forward call.

        Phases:
        - "repeat": collect one official-KVzip reconstruction chunk
        - "skip":   forward only, no collection
        - "answer": collect answer attention → context keys as labels
        """
        if phase not in {"repeat", "skip", "answer"}:
            raise ValueError("phase must be one of: repeat, skip, answer")
        self._phase = phase
        self._q_start = q_start
        self._expected_key_len = key_len
        self._score_start = score_start
        self._score_end = score_end
        self._repeat_content_start = repeat_content_start
        if phase == "repeat":
            if not (0 <= score_start < score_end <= self._context_len):
                raise ValueError("repeat score range must be a non-empty context slice")
            if score_start < self._scoring_sink_size:
                raise ValueError("repeat score range must not overlap the sink region")
            if not (0 <= repeat_content_start < q_len):
                raise ValueError("repeat_content_start must point inside the scoring input")
            if q_len - repeat_content_start != score_end - score_start:
                raise ValueError(
                    "the repeated-context suffix must have exactly the current chunk length"
                )
            if self._streaming:
                assert self._stream_token_indices is not None
                left = int(torch.searchsorted(
                    self._stream_token_indices,
                    torch.tensor(score_start, dtype=torch.long),
                    right=False,
                ))
                right = int(torch.searchsorted(
                    self._stream_token_indices,
                    torch.tensor(score_end, dtype=torch.long),
                    right=False,
                ))
                self._stream_chunk_slice = (left, right)
                self._stream_chunk_keys = (
                    self._stream_token_indices[left:right] - score_start
                ).to(self.device)
        if phase == "answer":
            self._answer_query_count += q_len

    # ── attention recomputation ─────────────────────────────────────────

    @torch.no_grad()
    def _recompute_reduced_attention(
        self, module, args: tuple, kwargs: dict[str, Any]
    ) -> torch.Tensor:
        """Recompute attention probs for the current layer, GQA-reduced.

        Returns (num_kv_heads, query_len, total_key_len) float32.
        """
        if "hidden_states" in kwargs:
            hidden_states = kwargs["hidden_states"]
        elif args:
            hidden_states = args[0]
        else:
            raise RuntimeError(
                "Cannot find hidden_states in attention hook args/kwargs"
            )
        batch_size, query_len, _ = hidden_states.shape
        query_states = module.q_norm(
            module.q_proj(hidden_states).view(
                batch_size, query_len, -1, module.head_dim
            )
        ).transpose(1, 2)

        if "position_embeddings" not in kwargs:
            raise RuntimeError(
                "Qwen3 attention hook did not receive position_embeddings"
            )
        cos, sin = kwargs["position_embeddings"]
        query_states, _ = apply_rotary_pos_emb(query_states, query_states, cos, sin)

        cache = kwargs.get("past_key_values")
        if cache is None:
            raise RuntimeError("collector requires a KV cache")
        key_states = self._get_layer_keys(cache, module.layer_idx)
        key_len = key_states.shape[-2]
        if key_len != self._expected_key_len:
            raise RuntimeError(
                f"layer {module.layer_idx}: expected {self._expected_key_len} "
                f"keys, got {key_len}"
            )

        groups = int(module.num_key_value_groups)
        query_states = query_states.reshape(
            batch_size, self.num_kv_heads, groups, query_len, module.head_dim
        )
        logits = (
            torch.matmul(query_states, key_states.unsqueeze(2).transpose(-2, -1))
            * module.scaling
        )

        # Apply causal mask
        q_positions = torch.arange(
            self._q_start, self._q_start + query_len, device=logits.device
        )
        key_positions = torch.arange(key_len, device=logits.device)
        causal_mask = key_positions[None, :] > q_positions[:, None]
        logits.masked_fill_(
            causal_mask[None, None, None, :, :], torch.finfo(logits.dtype).min
        )
        probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32)
        if self.gqa_reduce == "max":
            return probabilities.amax(dim=2)[0]
        return probabilities.mean(dim=2)[0]

    @torch.no_grad()
    def _recompute_kvzip_chunk_attention(
        self, module, args: tuple, kwargs: dict[str, Any]
    ) -> torch.Tensor:
        """Reproduce KVzip's chunk-local, softmax-normalized attention.

        Returns ``[kv_heads, query_groups, input_len, chunk_len]``. This is
        deliberately separate from ``_recompute_reduced_attention``: official
        KVzip does *not* normalize over all cached context keys. Instead it
        selects the original KV pairs for the chunk currently being reconstructed
        and the keys generated by the current reconstruction input.
        """
        if "hidden_states" in kwargs:
            hidden_states = kwargs["hidden_states"]
        elif args:
            hidden_states = args[0]
        else:
            raise RuntimeError("Cannot find hidden_states in attention hook args/kwargs")

        batch_size, query_len, _ = hidden_states.shape
        query_states = module.q_norm(
            module.q_proj(hidden_states).view(
                batch_size, query_len, -1, module.head_dim
            )
        ).transpose(1, 2)
        if "position_embeddings" not in kwargs:
            raise RuntimeError("Qwen3 attention hook did not receive position_embeddings")
        cos, sin = kwargs["position_embeddings"]
        query_states, _ = apply_rotary_pos_emb(query_states, query_states, cos, sin)

        cache = kwargs.get("past_key_values")
        if cache is None:
            raise RuntimeError("collector requires a KV cache")
        all_key_states = self._get_layer_keys(cache, module.layer_idx)
        if all_key_states.shape[-2] != self._expected_key_len:
            raise RuntimeError(
                f"layer {module.layer_idx}: expected {self._expected_key_len} keys, "
                f"got {all_key_states.shape[-2]}"
            )

        chunk_len = self._score_end - self._score_start
        # Kbar contains unconditional sink keys, the current scored chunk, and
        # reconstruction-input keys. Sink keys affect softmax normalization but
        # are excluded from the returned scores and therefore from eviction.
        key_parts = []
        if self._scoring_sink_size:
            key_parts.append(all_key_states[:, :, :self._scoring_sink_size])
        key_parts.extend(
            (
                all_key_states[:, :, self._score_start:self._score_end],
                all_key_states[:, :, -query_len:],
            )
        )
        key_states = torch.cat(key_parts, dim=-2)
        groups = int(module.num_key_value_groups)
        query_states = query_states.reshape(
            batch_size, self.num_kv_heads, groups, query_len, module.head_dim
        )
        logits = (
            torch.matmul(query_states, key_states.unsqueeze(2).transpose(-2, -1))
            * module.scaling
        )

        # Original chunk keys are all in the past. Only the current scoring
        # input (the final query_len keys) receives a causal mask, exactly as in
        # KVzip's _mask_causal implementation.
        causal_mask = torch.triu(
            torch.ones((query_len, query_len), dtype=torch.bool, device=logits.device),
            diagonal=1,
        )
        logits[..., -query_len:].masked_fill_(
            causal_mask[None, None, None, :, :], torch.finfo(logits.dtype).min
        )
        probabilities = torch.softmax(logits, dim=-1)
        score_key_start = self._scoring_sink_size
        return probabilities[0, :, :, :, score_key_start:score_key_start + chunk_len]

    @staticmethod
    def _get_layer_keys(past_key_values, layer_idx: int) -> torch.Tensor:
        if hasattr(past_key_values, "layers"):
            return past_key_values.layers[layer_idx].keys
        if isinstance(past_key_values, (tuple, list)):
            return past_key_values[layer_idx][0]
        raise TypeError(f"unsupported cache type: {type(past_key_values)}")

    # ── hook factories ──────────────────────────────────────────────────

    def _make_repeat_hook(self, layer_idx: int):
        """Collect one chunk using the same attention used by official KVzip.

        ``kvzip_max`` exactly follows the official reduction: max over every
        query in the repeat input (including prompt tokens) and every query head
        in the KV-head's GQA group. Distance features exclude prompt tokens,
        because only repeated context tokens have a source-context index.
        """

        @torch.no_grad()
        def hook(module, args, kwargs, output):
            if self._phase != "repeat":
                return
            if self._streaming:
                if self._stream_chunk_keys is None:
                    raise RuntimeError("stream chunk selection is not prepared")
                if self._stream_chunk_keys.numel() == 0:
                    return
            elif (
                self._x is None
                or self._kvzip_total is None
                or self._kvzip_max is None
            ):
                return

            attention = self._recompute_kvzip_chunk_attention(module, args, kwargs)
            # attention: (num_kv_heads, groups, input_len, chunk_len)
            chunk_start = self._score_start
            chunk_end = self._score_end
            chunk_len = chunk_end - chunk_start

            if self._streaming:
                left, right = self._stream_chunk_slice
                local_keys = self._stream_chunk_keys
                assert local_keys is not None

                content_attention = attention[
                    :, :, self._repeat_content_start:, :
                ]
                if self.gqa_reduce == "max":
                    content_attention = content_attention.amax(dim=1)
                else:
                    content_attention = content_attention.mean(dim=1)
                selected_attention = content_attention.index_select(
                    2, local_keys
                ).float()
                query_positions = torch.arange(
                    chunk_start, chunk_end, device=attention.device
                )
                key_positions = local_keys + chunk_start
                features = _reduce_selected_distance_features(
                    selected_attention,
                    query_positions,
                    key_positions,
                    self.bounds,
                    self.feature_reduce,
                )

                if self._stream_x is not None:
                    self._stream_x[layer_idx, :, left:right].copy_(features.cpu())
                for name, (coefficient, reduction) in (
                    self._stream_prediction_specs.items()
                ):
                    prediction = (
                        (
                            features * coefficient[layer_idx].unsqueeze(1)
                        ).amax(dim=-1)
                        if reduction == "max"
                        else torch.einsum(
                            "hsf,hf->hs", features, coefficient[layer_idx]
                        )
                    )
                    self._stream_predictions[name][
                        layer_idx, :, left:right
                    ].copy_(prediction.cpu())

                if self._stream_kvzip_max is not None:
                    group_max_attention = attention.amax(dim=1).float()
                    official_score = group_max_attention.amax(dim=1)
                    self._stream_kvzip_max[
                        layer_idx, :, left:right
                    ].copy_(official_score.index_select(1, local_keys).cpu())
                    assert self._stream_kvzip_total is not None
                    self._stream_kvzip_total[
                        layer_idx, :, left:right
                    ].copy_(
                        group_max_attention.sum(dim=1)
                        .index_select(1, local_keys)
                        .cpu()
                    )
                return

            # This is Equation (2) / official KVScore._get_score: first reduce
            # query groups, then input queries. The two maxima commute, but this
            # order makes the intended correspondence explicit.
            group_max_attention = attention.amax(dim=1).float()
            official_score = group_max_attention.amax(dim=1)
            self._kvzip_max[layer_idx, :, chunk_start:chunk_end].copy_(official_score)

            # A sum baseline is not part of KVzip itself, but it must use the
            # same official attention and include every reconstruction query,
            # including repeat-prompt queries. It is intentionally collected
            # separately from x because prompt queries have no source position.
            self._kvzip_total[layer_idx, :, chunk_start:chunk_end].copy_(
                group_max_attention.sum(dim=1)
            )

            # The distance experiment is defined only for repeated context
            # tokens. Prompt and previous-chunk prefix tokens therefore do not
            # enter x, while they still correctly contribute to KVzip's max.
            content_attention = attention[:, :, self._repeat_content_start:, :]
            if self.gqa_reduce == "max":
                content_attention = content_attention.amax(dim=1)
            else:
                content_attention = content_attention.mean(dim=1)
            # KVzip preserves the model dtype for its score; x is a float32
            # experiment accumulator, so convert only at this storage boundary.
            content_attention = content_attention.float()

            q_orig = torch.arange(chunk_start, chunk_end, device=attention.device)
            k_orig = torch.arange(chunk_start, chunk_end, device=attention.device)
            distances = (q_orig[:, None] - k_orig[None, :]).abs()
            bucket_ids = bucketize_torch(distances, self.bounds)
            flat_bucket = bucket_ids.reshape(-1)
            k_local = torch.arange(chunk_len, device=attention.device)

            for kv_h in range(self.num_kv_heads):
                flat_attn = content_attention[kv_h].reshape(-1)
                scatter_idx = k_local.repeat(chunk_len) * self.num_buckets + flat_bucket
                destination = self._x[layer_idx, kv_h, chunk_start:chunk_end].view(-1)
                if self.feature_reduce == "max":
                    destination.scatter_reduce_(
                        0, scatter_idx, flat_attn,
                        reduce="amax", include_self=True,
                    )
                else:
                    destination.scatter_add_(0, scatter_idx, flat_attn)

        return hook

    def _make_answer_hook(self, layer_idx: int):
        """Hook that collects answer attention → context keys as labels."""

        @torch.no_grad()
        def hook(module, args, kwargs, output):
            if self._phase != "answer":
                return
            if self._streaming:
                if (
                    self._stream_y is None
                    or self._stream_token_indices_device is None
                ):
                    raise RuntimeError("stream answer outputs are not initialized")
                if self._stream_token_indices_device.numel() == 0:
                    return
            elif self._y_answer is None:
                return

            attention = self._recompute_reduced_attention(module, args, kwargs)
            # Only attention to original context keys
            future_attention = attention[:, :, :self._context_len]
            if self._streaming:
                assert self._stream_token_indices_device is not None
                selected_attention = future_attention.index_select(
                    2, self._stream_token_indices_device
                )
                if self.target_reduce == "max":
                    target = selected_attention.amax(dim=1).cpu()
                    torch.maximum(
                        self._stream_y[layer_idx],
                        target,
                        out=self._stream_y[layer_idx],
                    )
                else:
                    target = selected_attention.sum(dim=1).cpu()
                    self._stream_y[layer_idx].add_(target)
                return

            assert self._y_answer is not None
            if self.target_reduce == "max":
                target = future_attention.amax(dim=1)
                torch.maximum(
                    self._y_answer[layer_idx], target,
                    out=self._y_answer[layer_idx],
                )
            else:
                target = future_attention.sum(dim=1)
                self._y_answer[layer_idx].add_(target)

        return hook

    def _make_skip_hook(self, layer_idx: int):
        """Hook that simply passes through (no collection)."""

        @torch.no_grad()
        def hook(module, args, kwargs, output):
            return

        return hook

    def finish(self) -> CollectedKvzipAttention:
        if (
            self._x is None
            or self._kvzip_total is None
            or self._y_answer is None
            or self._kvzip_max is None
        ):
            raise RuntimeError("collector has no active sample")
        if self.target_reduce == "mean" and self._answer_query_count > 0:
            self._y_answer.div_(float(self._answer_query_count))
        result = CollectedKvzipAttention(
            x=self._x,
            kvzip_total=self._kvzip_total,
            kvzip_max=self._kvzip_max,
            y_answer=self._y_answer,
            answer_query_count=self._answer_query_count,
        )
        self._x = None
        self._kvzip_total = None
        self._kvzip_max = None
        self._y_answer = None
        self._phase = None
        return result

    def finish_streaming(self) -> CollectedKvzipStream:
        if (
            not self._streaming
            or self._stream_token_indices is None
            or self._stream_y is None
        ):
            raise RuntimeError("collector has no active streaming sample")
        if self.target_reduce == "mean" and self._answer_query_count > 0:
            self._stream_y.div_(float(self._answer_query_count))
        if (self._stream_kvzip_max is None) != (
            self._stream_kvzip_total is None
        ):
            raise RuntimeError("stream baselines are only partially initialized")
        result = CollectedKvzipStream(
            token_indices=self._stream_token_indices,
            x=self._stream_x,
            kvzip_total=self._stream_kvzip_total,
            kvzip_max=self._stream_kvzip_max,
            y_answer=self._stream_y,
            predictions=self._stream_predictions,
            answer_query_count=self._answer_query_count,
        )
        self._clear_streaming_state()
        self._phase = None
        return result

    def finish_scores(self) -> CollectedKvzipScores:
        """Finish after reconstruction scoring, before question/answer forward."""
        if self._x is None or self._kvzip_total is None or self._kvzip_max is None:
            raise RuntimeError("collector has no active sample")
        result = CollectedKvzipScores(
            x=self._x,
            kvzip_total=self._kvzip_total,
            kvzip_max=self._kvzip_max,
        )
        self._x = None
        self._kvzip_total = None
        self._kvzip_max = None
        self._y_answer = None
        self._phase = None
        self._answer_query_count = 0
        return result


# ═══════════════════════════════════════════════════════════════════════════
# Top-level orchestration
# ═══════════════════════════════════════════════════════════════════════════


# Exact Qwen3 postfix from KVzip ``model/template.py`` (main, 2026-07-13):
# the normal Qwen assistant prefix plus four extra newlines. The base prefix
# already ends in one newline, so the final string has five after assistant.
QWEN3_REPEAT_POSTFIX = "<|im_end|>\n<|im_start|>assistant\n\n\n\n\n"


def _official_qwen3_repeat_input(
    tokenizer, current_chunk: list[int], previous_chunk: list[int] | None,
) -> tuple[list[int], int]:
    """Build the exact Qwen3 scoring input used by KVzip's public wrapper."""
    if previous_chunk is None:
        prompt = "\n\nRepeat the previous context exactly."
        prefix_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    else:
        prompt = "\n\nRepeat the part of the previous context exactly, starting with "
        prefix_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
        prefix_ids.extend(previous_chunk[-8:])
    postfix_ids = list(tokenizer.encode(QWEN3_REPEAT_POSTFIX, add_special_tokens=False))
    content_start = len(prefix_ids) + len(postfix_ids)
    return prefix_ids + postfix_ids + current_chunk, content_start


def _crop_cache(cache, context_len: int) -> None:
    """Discard a scoring input so every KVzip chunk starts from the same KVc."""
    if hasattr(cache, "crop"):
        cache.crop(context_len)
        return
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            layer.keys = layer.keys[:, :, :context_len, :]
            layer.values = layer.values[:, :, :context_len, :]
        return
    raise TypeError(f"cannot crop unsupported cache type: {type(cache)}")


def scoring_chunk_ranges(
    score_start: int, score_end: int, chunk_size: int
) -> tuple[tuple[int, int], ...]:
    """Partition only the scored candidate interval into reconstruction chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= score_start < score_end:
        raise ValueError("score range must be non-empty and non-negative")
    return tuple(
        (start, min(start + chunk_size, score_end))
        for start in range(score_start, score_end, chunk_size)
    )


@torch.no_grad()
def collect_kvzip_attention(
    model,
    tokenizer,
    collector: KvzipDistanceCollector,
    context_ids: list[int],
    question_prompt_ids: list[int],
    answer_ids: list[int],
    prefill_chunk_size: int,
    kvzip_chunk_size: int = 2000,
    *,
    score_start: int = 0,
    score_end: int | None = None,
    scoring_sink_size: int = 0,
    stream_token_indices: torch.Tensor | Iterable[int] | None = None,
    stream_x_output: torch.Tensor | None = None,
    stream_y_output: torch.Tensor | None = None,
    stream_prediction_methods: Mapping[str, tuple[Any, str]] | None = None,
    stream_collect_baselines: bool = True,
) -> CollectedKvzipAttention | CollectedKvzipStream:
    """Collect features using KVzip's official context-reconstruction scoring.

    The scoring phase follows the repository's ``ModelKVzip.scoring`` method:
    prefill ``KVc`` once; for every context chunk, forward a fresh repeat-prompt
    input against ``KVc``; score only that original KV chunk with a separately
    normalized softmax; then crop the cache back to ``KVc`` before the next
    chunk. Question/answer passes occur only after all scores are collected.
    """
    if prefill_chunk_size <= 0:
        raise ValueError("prefill_chunk_size must be positive")
    if kvzip_chunk_size <= 0:
        raise ValueError("kvzip_chunk_size must be positive")
    if not context_ids or not question_prompt_ids or not answer_ids:
        raise ValueError(
            "context_ids, question_prompt_ids, and answer_ids must be non-empty"
        )

    ctx_len = len(context_ids)
    if score_end is None:
        score_end = ctx_len
    if not 0 <= scoring_sink_size <= score_start < score_end <= ctx_len:
        raise ValueError(
            "expected 0 <= scoring_sink_size <= score_start < score_end <= context_len"
        )
    streaming = stream_token_indices is not None
    if streaming:
        selected = torch.as_tensor(
            stream_token_indices, dtype=torch.long, device="cpu"
        ).reshape(-1)
        if selected.numel() and (
            int(selected[0]) < score_start or int(selected[-1]) >= score_end
        ):
            raise ValueError(
                "stream token indices must lie inside the scored candidate interval"
            )
        collector.reset_streaming(
            ctx_len,
            selected,
            scoring_sink_size=scoring_sink_size,
            x_output=stream_x_output,
            y_output=stream_y_output,
            prediction_methods=stream_prediction_methods,
            collect_baselines=stream_collect_baselines,
        )
    else:
        if (
            stream_x_output is not None
            or stream_y_output is not None
            or stream_prediction_methods is not None
        ):
            raise ValueError("stream outputs require stream_token_indices")
        collector.reset(ctx_len, scoring_sink_size=scoring_sink_size)
    cache = None
    base_model = model.model

    supports_pid = _supports_forward_arg(model, "position_ids")
    supports_ltk = _supports_forward_arg(model, "logits_to_keep")

    def _forward_chunk(ids_chunk: list[int], position_start: int, past_cache):
        input_ids = torch.tensor([ids_chunk], dtype=torch.long, device=collector.device)
        kwargs = dict(input_ids=input_ids, past_key_values=past_cache, use_cache=True)
        if supports_pid:
            kwargs["position_ids"] = torch.arange(
                position_start, position_start + len(ids_chunk),
                dtype=torch.long, device=collector.device,
            ).unsqueeze(0)
        if supports_ltk:
            kwargs["logits_to_keep"] = 1
        outputs = base_model(**kwargs)
        return outputs.past_key_values

    # Step 1: prefill KVc.
    for start in range(0, ctx_len, prefill_chunk_size):
        cache = _forward_chunk(context_ids[start:start + prefill_chunk_size], start, cache)

    # Step 2: independent KVzip reconstruction/scoring chunks. Unlike a normal
    # sequential repeat pass, cache is restored to KVc after every chunk.
    collector._install_hooks(collector._make_repeat_hook)
    try:
        previous_chunk: list[int] | None = None
        for start, chunk_end in scoring_chunk_ranges(
            score_start, score_end, kvzip_chunk_size
        ):
            current_chunk = context_ids[start:chunk_end]
            scoring_ids, content_start = _official_qwen3_repeat_input(
                tokenizer, current_chunk, previous_chunk,
            )
            collector.prepare_chunk(
                "repeat",
                ctx_len,
                len(scoring_ids),
                ctx_len + len(scoring_ids),
                score_start=start,
                score_end=chunk_end,
                repeat_content_start=content_start,
            )
            try:
                cache = _forward_chunk(scoring_ids, ctx_len, cache)
            finally:
                if cache is not None:
                    _crop_cache(cache, ctx_len)
            previous_chunk = current_chunk
    finally:
        collector._remove_hooks()

    # Step 3: actual question prefill starts immediately after KVc; scoring
    # inputs are intentionally absent from the cache.
    collector._install_hooks(collector._make_skip_hook)
    try:
        for offset in range(0, len(question_prompt_ids), prefill_chunk_size):
            chunk = question_prompt_ids[offset:offset + prefill_chunk_size]
            q_start = ctx_len + offset
            collector.prepare_chunk("skip", q_start, len(chunk), q_start + len(chunk))
            cache = _forward_chunk(chunk, q_start, cache)
    finally:
        collector._remove_hooks()

    # Step 4: answer teacher forcing for the downstream-attention label.
    answer_start = ctx_len + len(question_prompt_ids)
    collector._install_hooks(collector._make_answer_hook)
    try:
        for offset in range(0, len(answer_ids), prefill_chunk_size):
            chunk = answer_ids[offset:offset + prefill_chunk_size]
            q_start = answer_start + offset
            collector.prepare_chunk("answer", q_start, len(chunk), q_start + len(chunk))
            cache = _forward_chunk(chunk, q_start, cache)
    finally:
        collector._remove_hooks()

    del cache
    if collector.device.type == "cuda":
        torch.cuda.empty_cache()
    return collector.finish_streaming() if streaming else collector.finish()

# ═══════════════════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════════════════


def _supports_forward_arg(model, arg_name: str) -> bool:
    try:
        return arg_name in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


def load_qwen3(
    model_path: str, device: str = "cuda:0", dtype: str = "bfloat16"
):
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype not in dtype_map:
        raise ValueError(f"unsupported dtype: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype_map[dtype],
        device_map={"": device},
        trust_remote_code=True,
        local_files_only=True,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer


def model_signature(model) -> dict[str, Any]:
    config = model.config
    stable = {
        "model_type": config.model_type,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "hidden_size": config.hidden_size,
        "head_dim": getattr(config, "head_dim", None),
        "rope_theta": getattr(config, "rope_theta", None),
    }
    payload = json.dumps(stable, sort_keys=True).encode("utf-8")
    stable["config_sha256"] = hashlib.sha256(payload).hexdigest()[:16]
    return stable


def release_collected(
    collected: CollectedKvzipAttention | CollectedKvzipStream,
) -> None:
    del collected.x, collected.kvzip_total, collected.kvzip_max, collected.y_answer
    if isinstance(collected, CollectedKvzipStream):
        del collected.token_indices, collected.predictions
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_output_dir(path: str | Path) -> Path:
    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    return output
