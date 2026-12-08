"""Physically ragged non-uniform KV cache with varlen FlashAttention.

The representation follows the official KVzip ``EvictCache`` design: each
layer stores all retained KV heads in one flattened tensor and describes the
head sequences with cumulative lengths.  Unlike a padded Transformers cache,
physical storage is proportional to the exact global non-uniform allocation.

For the efficiency benchmark we reserve the known question/answer tail in each
head segment.  ``seqused_k`` tells PyTorch's varlen FlashAttention how much of
each segment is live, allowing in-place cache updates without moving the
retained context on every decoded token.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from .ppl import keep_mask_metadata


@dataclass
class RaggedLayerStorage:
    keys: torch.Tensor
    values: torch.Tensor
    context_lengths: torch.Tensor
    used_lengths: torch.Tensor
    capacities: torch.Tensor
    cumulative_capacities: torch.Tensor
    append_destinations: torch.Tensor
    used_lengths_by_future: torch.Tensor
    max_capacity: int


class RaggedHeadCache:
    """Flattened per-layer/head cache for batch size one."""

    def __init__(
        self,
        layers: list[RaggedLayerStorage],
        logical_context_length: int,
        future_capacity: int,
        num_query_heads: int,
    ) -> None:
        if not layers:
            raise ValueError("ragged cache requires at least one layer")
        if logical_context_length <= 0 or future_capacity < 0:
            raise ValueError("invalid ragged cache lengths")
        self.ragged_layers = layers
        self.logical_context_length = int(logical_context_length)
        self.future_capacity = int(future_capacity)
        self.num_kv_heads = int(layers[0].context_lengths.numel())
        self.num_query_heads = int(num_query_heads)
        if self.num_query_heads % self.num_kv_heads:
            raise ValueError("query heads must be divisible by KV heads")
        self.num_key_value_groups = self.num_query_heads // self.num_kv_heads
        self._future_lengths = [0 for _ in layers]
        self._cumulative_queries: dict[int, torch.Tensor] = {}

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Logical sequence length used by Transformers position bookkeeping."""

        return self.logical_context_length + self._future_lengths[layer_idx]

    def get_max_cache_shape(self) -> int:
        return self.logical_context_length + self.future_capacity

    @property
    def physical_kv_pairs_capacity(self) -> int:
        return int(
            sum(layer.capacities.sum().item() for layer in self.ragged_layers)
        )

    @property
    def physical_kv_pairs_used(self) -> int:
        return int(
            sum(layer.used_lengths.sum().item() for layer in self.ragged_layers)
        )

    def max_head_length(self, layer_idx: int | None = None) -> int:
        if layer_idx is not None:
            return int(self.ragged_layers[layer_idx].used_lengths.max().item())
        return max(
            int(layer.used_lengths.max().item()) for layer in self.ragged_layers
        )

    @torch.no_grad()
    def append(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> None:
        if key_states.shape != value_states.shape or key_states.ndim != 4:
            raise ValueError("new KV states must share shape [1, heads, tokens, dim]")
        batch, heads, query_len, dim = map(int, key_states.shape)
        if batch != 1 or heads != self.num_kv_heads or query_len <= 0:
            raise ValueError("ragged cache supports batch=1 and configured KV heads")
        layer = self.ragged_layers[layer_idx]
        if int(layer.keys.shape[-1]) != dim:
            raise ValueError("new KV head dimension does not match cache")
        future_start = self._future_lengths[layer_idx]
        future_end = future_start + query_len
        if future_end > self.future_capacity:
            raise RuntimeError(
                f"ragged cache future capacity {self.future_capacity} exceeded"
            )

        destinations = layer.append_destinations[
            :, future_start:future_end
        ].reshape(-1)
        new_keys = key_states[0].reshape(heads * query_len, dim)
        new_values = value_states[0].reshape(heads * query_len, dim)
        layer.keys[:, 0].index_copy_(0, destinations, new_keys)
        layer.values[:, 0].index_copy_(0, destinations, new_values)
        layer.used_lengths = layer.used_lengths_by_future[future_end]
        self._future_lengths[layer_idx] = future_end

    @torch.no_grad()
    def prepare_varlen(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        self.append(layer_idx, key_states, value_states)
        batch, query_heads, query_len, dim = map(int, query_states.shape)
        if batch != 1 or query_heads != self.num_query_heads:
            raise ValueError("ragged varlen attention requires batch=1 configured heads")

        query = query_states.view(
            batch,
            self.num_kv_heads,
            self.num_key_value_groups,
            query_len,
            dim,
        )
        query = query.transpose(2, 3).contiguous().view(
            self.num_kv_heads * query_len,
            self.num_key_value_groups,
            dim,
        )
        layer = self.ragged_layers[layer_idx]
        cumulative_query = self._cumulative_queries.get(query_len)
        if cumulative_query is None:
            cumulative_query = (
                torch.arange(
                    self.num_kv_heads + 1,
                    dtype=torch.int32,
                    device=query_states.device,
                )
                * query_len
            )
            self._cumulative_queries[query_len] = cumulative_query
        info = {
            "cumulative_query": cumulative_query,
            "cumulative_key_capacity": layer.cumulative_capacities,
            "used_key_lengths": layer.used_lengths,
            "max_query_length": query_len,
            # Avoid a CPU/GPU synchronization per layer and decode token.
            # The maximum capacity is constant after physical packing.
            "max_key_capacity": layer.max_capacity,
        }
        return query, layer.keys, layer.values, info


def _build_flat_layer(
    keys: torch.Tensor,
    values: torch.Tensor,
    keep_mask: torch.Tensor,
    future_capacity: int,
) -> RaggedLayerStorage:
    if keys.shape != values.shape or keys.ndim != 4 or int(keys.shape[0]) != 1:
        raise ValueError("source cache must have matching [1, heads, tokens, dim] KV")
    _batch, heads, tokens, dim = map(int, keys.shape)
    if tuple(keep_mask.shape) != (heads, tokens) or keep_mask.dtype != torch.bool:
        raise ValueError("keep mask does not match source cache")
    keep_mask = keep_mask.to(device=keys.device)
    context_lengths = keep_mask.sum(dim=-1, dtype=torch.int32)
    capacities = context_lengths + int(future_capacity)
    cumulative = torch.cat(
        (
            torch.zeros(1, dtype=torch.int32, device=keys.device),
            capacities.cumsum(dim=0, dtype=torch.int32),
        )
    )
    future_offsets = torch.arange(
        future_capacity, dtype=torch.long, device=keys.device
    )
    append_destinations = (
        cumulative[:-1].long()[:, None]
        + context_lengths.long()[:, None]
        + future_offsets[None, :]
    )
    used_lengths_by_future = context_lengths[None, :] + torch.arange(
        future_capacity + 1, dtype=torch.int32, device=keys.device
    )[:, None]
    flat_keys = torch.empty(
        (int(cumulative[-1].item()), 1, dim), dtype=keys.dtype, device=keys.device
    )
    flat_values = torch.empty_like(flat_keys)

    source_keys = keys[0].reshape(heads * tokens, dim)[keep_mask.reshape(-1)]
    source_values = values[0].reshape(heads * tokens, dim)[keep_mask.reshape(-1)]
    destinations = torch.cat(
        [
            torch.arange(
                int(cumulative[head].item()),
                int(cumulative[head].item() + context_lengths[head].item()),
                device=keys.device,
                dtype=torch.long,
            )
            for head in range(heads)
        ]
    )
    flat_keys[:, 0].index_copy_(0, destinations, source_keys)
    flat_values[:, 0].index_copy_(0, destinations, source_values)
    return RaggedLayerStorage(
        keys=flat_keys,
        values=flat_values,
        context_lengths=context_lengths,
        used_lengths=context_lengths.clone(),
        capacities=capacities,
        cumulative_capacities=cumulative,
        append_destinations=append_destinations,
        used_lengths_by_future=used_lengths_by_future,
        max_capacity=int(capacities.max().item()),
    )


@torch.no_grad()
def pack_cache_to_ragged(
    past_key_values,
    keep_masks: torch.Tensor,
    future_capacity: int,
    num_query_heads: int,
) -> tuple[RaggedHeadCache, dict[str, Any]]:
    """Physically pack exact selected pairs without dense head padding."""

    if not hasattr(past_key_values, "layers"):
        raise TypeError("ragged packing currently requires a DynamicCache")
    if keep_masks.ndim != 3 or keep_masks.dtype != torch.bool:
        raise ValueError("keep_masks must be boolean [layers, heads, tokens]")
    if len(past_key_values.layers) != int(keep_masks.shape[0]):
        raise ValueError("cache layer count does not match keep masks")
    if future_capacity < 0:
        raise ValueError("future_capacity must be non-negative")

    context_len = int(keep_masks.shape[-1])
    layers = []
    for layer_idx, layer in enumerate(past_key_values.layers):
        if not getattr(layer, "is_initialized", False):
            raise RuntimeError(f"cache layer {layer_idx} is not initialized")
        layers.append(
            _build_flat_layer(
                layer.keys,
                layer.values,
                keep_masks[layer_idx],
                future_capacity,
            )
        )
    cache = RaggedHeadCache(
        layers,
        logical_context_length=context_len,
        future_capacity=future_capacity,
        num_query_heads=num_query_heads,
    )
    metadata = keep_mask_metadata(keep_masks)
    selected = int(metadata["selected_kv_pairs_total"])
    capacity = cache.physical_kv_pairs_capacity
    element_size = int(layers[0].keys.element_size())
    head_dim = int(layers[0].keys.shape[-1])
    metadata.update(
        {
            "eviction_mode": "global_non_uniform_flat_ragged_varlen_flash",
            "packed_context_cache_tokens": float(
                metadata["effective_kv_tokens_per_layer_head_mean"]
            ),
            "packed_kv_pair_slots_total": selected,
            "ragged_padding_kv_pairs_total": 0,
            "ragged_context_kv_pairs_total": selected,
            "ragged_future_capacity_tokens_per_head": int(future_capacity),
            "ragged_storage_kv_pairs_capacity_total": capacity,
            "ragged_storage_bytes_capacity": capacity * head_dim * element_size * 2,
        }
    )
    return cache, metadata


def ragged_flash_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    info: dict[str, Any],
    scale: float,
) -> torch.Tensor:
    """Call PyTorch's CUDA varlen FlashAttention primitive."""

    if query.device.type != "cuda" or query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("ragged FlashAttention requires CUDA float16/bfloat16 tensors")
    return torch.ops.aten._flash_attention_forward(
        query,
        keys,
        values,
        info["cumulative_query"],
        info["cumulative_key_capacity"],
        info["max_query_length"],
        info["max_key_capacity"],
        0.0,
        True,
        False,
        scale=float(scale),
        seqused_k=info["used_key_lengths"],
    )[0]


class RaggedQwen3Attention:
    """Temporarily route Qwen3 attention through flattened varlen FlashAttention."""

    def __init__(self, model) -> None:
        self.model = model
        self.original_forwards: list[tuple[Any, Any]] = []

    def __enter__(self):
        for attention in (layer.self_attn for layer in self.model.model.layers):
            original_forward = attention.forward

            def wrapped_forward(
                hidden_states,
                position_embeddings,
                attention_mask=None,
                past_key_values=None,
                cache_position=None,
                *,
                _attention=attention,
                **kwargs,
            ):
                if not isinstance(past_key_values, RaggedHeadCache):
                    raise TypeError("ragged attention requires RaggedHeadCache")
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, _attention.head_dim)
                query_states = _attention.q_norm(
                    _attention.q_proj(hidden_states).view(hidden_shape)
                ).transpose(1, 2)
                key_states = _attention.k_norm(
                    _attention.k_proj(hidden_states).view(hidden_shape)
                ).transpose(1, 2)
                value_states = _attention.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                cos, sin = position_embeddings
                query_states, key_states = apply_rotary_pos_emb(
                    query_states, key_states, cos, sin
                )
                query, keys, values, info = past_key_values.prepare_varlen(
                    query_states,
                    key_states,
                    value_states,
                    _attention.layer_idx,
                )
                output = ragged_flash_attention(
                    query, keys, values, info, _attention.scaling
                )
                batch, query_len = map(int, input_shape)
                output = output.view(
                    batch,
                    past_key_values.num_kv_heads,
                    query_len,
                    past_key_values.num_key_value_groups,
                    _attention.head_dim,
                ).transpose(1, 2)
                output = output.reshape(*input_shape, -1).contiguous()
                return _attention.o_proj(output), None

            attention.forward = wrapped_forward
            self.original_forwards.append((attention, original_forward))
        return self

    def __exit__(self, exc_type, exc, traceback):
        for attention, original_forward in self.original_forwards:
            attention.forward = original_forward
        self.original_forwards.clear()
        return False


def ragged_attention_mask_mapping(model) -> dict[str, None]:
    """Bypass Transformers dense causal-mask construction for ragged attention."""

    layer_types: Iterable[str] = getattr(
        model.config, "layer_types", ("full_attention",)
    )
    return {str(layer_type): None for layer_type in set(layer_types)}
