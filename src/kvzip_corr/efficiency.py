"""Method-specific score reductions used by the efficiency benchmark.

These helpers deliberately avoid materializing the full
``[layer, head, token, distance_bucket]`` feature tensor.  The weighted
distance score is algebraically identical to the feature-based inference used
by the accuracy evaluators when coefficients are non-negative.
"""

from __future__ import annotations

from typing import Iterable

import torch

from .buckets import bucketize_torch, validate_upper_bounds


@torch.no_grad()
def kvzip_max_score(attention: torch.Tensor) -> torch.Tensor:
    """Reduce official KVzip attention ``[H, G, Q, K]`` to ``[H, K]``."""

    if attention.ndim != 4:
        raise ValueError("attention must have shape [kv_heads, groups, queries, keys]")
    return attention.amax(dim=1).amax(dim=1).float()


@torch.no_grad()
def weighted_distance_score(
    attention: torch.Tensor,
    repeat_content_start: int,
    bucket_upper_bounds: Iterable[int],
    coefficients: torch.Tensor,
) -> torch.Tensor:
    """Compute the exact weighted-before-max distance score.

    ``attention`` is KVzip's chunk-local normalized attention with shape
    ``[H, G, Q, K]``.  Prompt queries precede ``repeat_content_start`` and are
    excluded because they have no original-context position.  The remaining
    query suffix and the key axis both correspond, in order, to the same
    context chunk.
    """

    if attention.ndim != 4:
        raise ValueError("attention must have shape [kv_heads, groups, queries, keys]")
    heads, _groups, queries, keys = map(int, attention.shape)
    if not 0 <= repeat_content_start < queries:
        raise ValueError("repeat_content_start must point inside the query axis")
    if queries - repeat_content_start != keys:
        raise ValueError("repeated-context query suffix must match the key chunk")

    bounds = validate_upper_bounds(bucket_upper_bounds)
    if tuple(coefficients.shape) != (heads, len(bounds) + 1):
        raise ValueError(
            "coefficients must have shape [kv_heads, num_distance_buckets]"
        )
    if not bool(torch.isfinite(coefficients).all()) or bool((coefficients < 0).any()):
        raise ValueError("coefficients must be finite and non-negative")

    # GQA reduction follows the fitted feature definition.  Original positions
    # differ by the same chunk offset, so local |i-j| is the exact distance.
    content_attention = attention[:, :, repeat_content_start:, :].amax(dim=1)
    positions = torch.arange(keys, device=attention.device)
    bucket_ids = bucketize_torch(
        (positions[:, None] - positions[None, :]).abs(), bounds
    )

    # Process heads separately.  This preserves the exact hard-max expression
    # while limiting the temporary weight lookup to one [Q, K] matrix, which is
    # important for uniform-1/5 bucket bundles.
    scores = torch.empty((heads, keys), dtype=torch.float32, device=attention.device)
    for head in range(heads):
        distance_weights = coefficients[head].index_select(0, bucket_ids.reshape(-1))
        distance_weights = distance_weights.view(keys, keys)
        scores[head] = (
            content_attention[head].float() * distance_weights
        ).amax(dim=0)
    return scores
