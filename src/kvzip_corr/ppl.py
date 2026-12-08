from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import torch

from .max_fitting import (
    MAX_WEIGHTED_ALTERNATING,
    MAX_WEIGHTED_ISOTONIC,
    MAX_WEIGHTED_LOG_MSE,
    MAX_WEIGHTED_METHODS,
    MAX_WEIGHTED_MSE,
)


FULLCACHE = "fullcache"
KVZIP_MAX = "kvzip_max"
KVZIP_TOTAL = "kvzip_total"
NNLS_DISTANCE = "nnls_distance"
DEFAULT_METHODS = (FULLCACHE, KVZIP_MAX, KVZIP_TOTAL, NNLS_DISTANCE)
METHODS = DEFAULT_METHODS
PPL_METHODS = (*DEFAULT_METHODS, *MAX_WEIGHTED_METHODS)

PPL = "ppl"
LONGPPL = "longppl"
PPL_STRATEGIES = (PPL, LONGPPL)


def cache_seq_len(past_key_values) -> int:
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    if hasattr(past_key_values, "layers") and past_key_values.layers:
        layer = past_key_values.layers[0]
        if getattr(layer, "is_initialized", False):
            return int(layer.keys.shape[-2])
        return 0
    if isinstance(past_key_values, (tuple, list)) and past_key_values:
        return int(past_key_values[0][0].shape[-2])
    raise TypeError(f"unsupported cache type: {type(past_key_values)}")


def _reserved_mask(
    num_layers: int,
    num_heads: int,
    context_len: int,
    sink_size: int,
    recent_size: int,
    device: torch.device,
) -> torch.Tensor:
    reserved = torch.zeros(
        (num_layers, num_heads, context_len), dtype=torch.bool, device=device
    )
    if sink_size > 0:
        reserved[..., : min(sink_size, context_len)] = True
    if recent_size > 0:
        reserved[..., max(0, context_len - recent_size) :] = True
    return reserved


@torch.no_grad()
def global_keep_masks(
    scores: torch.Tensor,
    budget: int,
    sink_size: int,
    recent_size: int,
) -> torch.Tensor:
    """Select an exact global/non-uniform KV-pair budget.

    Sink and recent tokens are mandatory in every layer/head. All remaining
    slots are assigned by one global top-k over layer, KV head, and position.
    """
    if scores.ndim != 3:
        raise ValueError("scores must have shape [layers, kv_heads, context_tokens]")
    if budget <= 0:
        raise ValueError("budget must be positive")
    if sink_size < 0 or recent_size < 0:
        raise ValueError("sink_size and recent_size must be non-negative")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("scores contain non-finite values")

    num_layers, num_heads, context_len = map(int, scores.shape)
    keep_len = min(int(budget), context_len)
    if keep_len == context_len:
        return torch.ones_like(scores, dtype=torch.bool)

    selected = _reserved_mask(
        num_layers,
        num_heads,
        context_len,
        sink_size,
        recent_size,
        scores.device,
    )
    mandatory = int(selected.sum().item())
    target = num_layers * num_heads * keep_len
    if mandatory > target:
        raise ValueError(
            f"budget {budget} is smaller than the mandatory sink/recent allocation"
        )

    slots = target - mandatory
    candidate_indices = torch.where((~selected).reshape(-1))[0]
    if slots > int(candidate_indices.numel()):
        raise ValueError("not enough candidates to satisfy the global budget")
    if slots:
        candidate_scores = scores.reshape(-1)[candidate_indices]
        top_local = torch.topk(candidate_scores, k=slots, sorted=False).indices
        selected.reshape(-1)[candidate_indices[top_local]] = True

    if int(selected.sum().item()) != target:
        raise RuntimeError("global selection did not produce the exact requested budget")
    return selected


def keep_mask_metadata(keep_masks: torch.Tensor) -> dict[str, Any]:
    if keep_masks.ndim != 3 or keep_masks.dtype != torch.bool:
        raise ValueError("keep_masks must be boolean [layers, heads, tokens]")
    counts = keep_masks.sum(dim=-1)
    return {
        "selected_kv_pairs_total": int(counts.sum().item()),
        "effective_kv_tokens_per_layer_head_mean": float(counts.float().mean().item()),
        "effective_kv_tokens_per_layer_head_min": int(counts.min().item()),
        "effective_kv_tokens_per_layer_head_max": int(counts.max().item()),
    }


@torch.no_grad()
def pack_cache_by_keep_masks(
    past_key_values,
    keep_masks: torch.Tensor,
) -> tuple[Any, list[torch.Tensor], dict[str, Any]]:
    """Physically compact selected KV pairs and mask only ragged padding.

    Hugging Face caches are dense, so every layer/head is padded to the largest
    selected head. Dropped context pairs are absent from the new tensors; only
    padding slots needed to represent the ragged allocation remain and are
    masked by :class:`PackedCacheAttentionMask`.
    """
    if not hasattr(past_key_values, "layers"):
        raise TypeError("packed global eviction currently requires a DynamicCache")
    if keep_masks.ndim != 3 or keep_masks.dtype != torch.bool:
        raise ValueError("keep_masks must be boolean [layers, heads, tokens]")
    if len(past_key_values.layers) != int(keep_masks.shape[0]):
        raise ValueError("cache layer count does not match keep masks")

    metadata = keep_mask_metadata(keep_masks)
    packed_len = metadata["effective_kv_tokens_per_layer_head_max"]
    if packed_len <= 0:
        raise ValueError("at least one cached KV pair must be retained")

    packed_valid_masks: list[torch.Tensor] = []
    for layer_idx, layer in enumerate(past_key_values.layers):
        if not getattr(layer, "is_initialized", False):
            raise RuntimeError(f"cache layer {layer_idx} is not initialized")
        keys = layer.keys
        values = layer.values
        layer_mask = keep_masks[layer_idx].to(device=keys.device)
        batch, num_heads, context_len, head_dim = keys.shape
        if tuple(layer_mask.shape) != (num_heads, context_len):
            raise ValueError(f"cache shape mismatch at layer {layer_idx}")

        gather_indices = torch.zeros(
            (num_heads, packed_len), dtype=torch.long, device=keys.device
        )
        valid = torch.zeros(
            (num_heads, packed_len), dtype=torch.bool, device=keys.device
        )
        for head_idx in range(num_heads):
            selected = torch.where(layer_mask[head_idx])[0]
            count = int(selected.numel())
            gather_indices[head_idx, :count] = selected
            valid[head_idx, :count] = True

        gather = gather_indices.unsqueeze(0).unsqueeze(-1).expand(
            batch, num_heads, packed_len, head_dim
        )
        packed_keys = keys.gather(2, gather)
        packed_values = values.gather(2, gather)
        invalid = (~valid).unsqueeze(0).unsqueeze(-1)
        layer.keys = packed_keys.masked_fill(invalid, 0)
        layer.values = packed_values.masked_fill(invalid, 0)
        packed_valid_masks.append(valid)

    metadata.update(
        {
            "eviction_mode": "global_ragged_packed_cache",
            "packed_context_cache_tokens": int(packed_len),
            "packed_kv_pair_slots_total": int(
                keep_masks.shape[0] * keep_masks.shape[1] * packed_len
            ),
            "ragged_padding_kv_pairs_total": int(
                keep_masks.shape[0] * keep_masks.shape[1] * packed_len
                - metadata["selected_kv_pairs_total"]
            ),
        }
    )
    return past_key_values, packed_valid_masks, metadata


def _extend_valid_mask(
    base_valid: torch.Tensor,
    key_len: int,
    device: torch.device,
) -> torch.Tensor:
    base_valid = base_valid.to(device=device, dtype=torch.bool)
    num_heads, base_len = base_valid.shape
    if key_len <= base_len:
        return base_valid[:, :key_len]
    extended = torch.ones((num_heads, key_len), dtype=torch.bool, device=device)
    extended[:, :base_len] = base_valid
    return extended


class PackedCacheAttentionMask:
    """Apply per-layer/head padding masks while a packed cache is consumed."""

    def __init__(self, model, packed_valid_masks: Iterable[torch.Tensor]):
        self.model = model
        self.packed_valid_masks = list(packed_valid_masks)
        self.original_forwards: list[tuple[Any, Any]] = []

    def __enter__(self):
        num_q_heads = int(self.model.config.num_attention_heads)
        layers = self.model.model.layers
        if len(self.packed_valid_masks) != len(layers):
            raise ValueError("one packed validity mask is required per model layer")

        for layer_idx, base_valid in enumerate(self.packed_valid_masks):
            attention = layers[layer_idx].self_attn
            original_forward = attention.forward
            num_kv_heads = int(base_valid.shape[0])
            if num_q_heads % num_kv_heads:
                raise ValueError("query heads must be divisible by KV heads")
            group_size = num_q_heads // num_kv_heads

            def wrapped_forward(
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values=None,
                cache_position=None,
                *,
                _original_forward=original_forward,
                _base_valid=base_valid,
                _group_size=group_size,
                _num_q_heads=num_q_heads,
                **kwargs,
            ):
                if attention_mask is not None:
                    key_len = int(attention_mask.shape[-1])
                elif cache_position is not None and cache_position.numel() > 0:
                    key_len = int(cache_position.max().item()) + 1
                elif past_key_values is not None:
                    key_len = cache_seq_len(past_key_values) + int(hidden_states.shape[1])
                else:
                    key_len = int(_base_valid.shape[-1])
                visible_kv = _extend_valid_mask(
                    _base_valid, key_len, hidden_states.device
                )
                visible_q = visible_kv.repeat_interleave(_group_size, dim=0)
                if int(visible_q.shape[0]) != _num_q_heads:
                    raise RuntimeError("expanded packed mask does not match query heads")

                if attention_mask is not None and attention_mask.dtype == torch.bool:
                    attention_mask = attention_mask & visible_q.view(
                        1, _num_q_heads, 1, key_len
                    )
                else:
                    mask_dtype = (
                        attention_mask.dtype
                        if attention_mask is not None
                        and attention_mask.dtype.is_floating_point
                        else hidden_states.dtype
                    )
                    additive = torch.zeros(
                        (1, _num_q_heads, 1, key_len),
                        dtype=mask_dtype,
                        device=hidden_states.device,
                    )
                    additive.masked_fill_(
                        ~visible_q.view(1, _num_q_heads, 1, key_len),
                        torch.finfo(mask_dtype).min,
                    )
                    attention_mask = (
                        additive
                        if attention_mask is None
                        else attention_mask + additive
                    )

                return _original_forward(
                    hidden_states,
                    position_embeddings,
                    attention_mask,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    **kwargs,
                )

            attention.forward = wrapped_forward
            self.original_forwards.append((attention, original_forward))
        return self

    def __exit__(self, exc_type, exc, traceback):
        for attention, original_forward in self.original_forwards:
            attention.forward = original_forward
        self.original_forwards.clear()
        return False


def safe_exp(value: float) -> float:
    return float(math.exp(min(float(value), 80.0)))


def nll_stats(token_nlls: Iterable[float]) -> dict[str, Any]:
    values = [float(value) for value in token_nlls]
    total = float(sum(values))
    count = len(values)
    mean = total / count if count else 0.0
    return {
        "total_nll": total,
        "num_tokens": count,
        "nll": mean,
        "ppl": safe_exp(mean) if count else 1.0,
    }


def longppl_selection_from_losses(
    full_token_nlls: Iterable[float],
    short_token_nlls: Iterable[float],
    alpha: float,
    beta: float,
    short_context: int,
    sliding_window: int,
) -> dict[str, Any]:
    """Select LongPPL key tokens using the reference implementation's rule."""
    full = np.asarray(list(full_token_nlls), dtype=np.float64)
    short = np.asarray(list(short_token_nlls), dtype=np.float64)
    if full.shape != short.shape:
        raise ValueError("full and short LongPPL losses must have identical shapes")
    delta = short - full
    key_mask = (delta > float(alpha)) & (full < -float(beta))
    indices = np.flatnonzero(key_mask).astype(int).tolist()
    selected_delta = delta[key_mask]
    return {
        "longppl_key_token_indices": indices,
        "longppl_key_tokens": len(indices),
        "longppl_total_answer_tokens": int(full.size),
        "longppl_key_token_fraction": float(len(indices) / full.size) if full.size else 0.0,
        "longppl_loss_delta_mean": float(delta.mean()) if delta.size else 0.0,
        "longppl_loss_delta_max": float(delta.max()) if delta.size else 0.0,
        "longppl_selected_loss_delta_mean": (
            float(selected_delta.mean()) if selected_delta.size else 0.0
        ),
        "longppl_full_nll_mean": float(full.mean()) if full.size else 0.0,
        "longppl_short_nll_mean": float(short.mean()) if short.size else 0.0,
        "longppl_alpha": float(alpha),
        "longppl_beta": float(beta),
        "longppl_short_context": int(short_context),
        "longppl_sliding_window": int(sliding_window),
    }
