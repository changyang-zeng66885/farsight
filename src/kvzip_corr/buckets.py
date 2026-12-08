from __future__ import annotations

from typing import Iterable

import numpy as np
import torch

DEFAULT_DISTANCE_BUCKET_UPPER_BOUNDS = (
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096,
)


def validate_upper_bounds(bounds: Iterable[int]) -> tuple[int, ...]:
    values = tuple(int(value) for value in bounds)
    if not values:
        raise ValueError("bucket upper bounds must be non-empty")
    if values[0] <= 0:
        raise ValueError("bucket upper bounds must start with a positive integer")
    if any(left >= right for left, right in zip(values, values[1:])):
        raise ValueError("bucket upper bounds must be strictly increasing")
    return values


def distance_bucket_upper_bounds_for_max_context(max_context_tokens: int) -> tuple[int, ...]:
    """Return internal power-of-two boundaries for the context's distances.

    Boundaries are strictly below ``N`` so the final bucket contains real
    distances instead of being a guaranteed-empty tail.
    """
    if max_context_tokens <= 1:
        raise ValueError("max_context_tokens must be greater than one")
    bounds = [
        bound for bound in DEFAULT_DISTANCE_BUCKET_UPPER_BOUNDS
        if bound < max_context_tokens
    ]
    return validate_upper_bounds(bounds)


def uniform_distance_bucket_upper_bounds(
    max_distance_exclusive: int,
    bucket_width: int,
) -> tuple[int, ...]:
    """Return equal-width internal boundaries over ``[0, max_distance_exclusive)``.

    A width of one represents exact integer distances. The final bucket may be
    shorter when the distance range is not divisible by ``bucket_width``.
    """
    max_distance_exclusive = int(max_distance_exclusive)
    bucket_width = int(bucket_width)
    if max_distance_exclusive <= 1:
        raise ValueError("max_distance_exclusive must be greater than one")
    if bucket_width <= 0:
        raise ValueError("bucket_width must be positive")
    if bucket_width >= max_distance_exclusive:
        raise ValueError("bucket_width must be smaller than the distance range")
    return validate_upper_bounds(
        range(bucket_width, max_distance_exclusive, bucket_width)
    )


def bucketize_torch(distances: torch.Tensor, upper_bounds: Iterable[int]) -> torch.Tensor:
    """Map non-negative distances to bucket ids in [0, len(upper_bounds)]."""
    bounds = torch.as_tensor(
        validate_upper_bounds(upper_bounds),
        device=distances.device,
        dtype=distances.dtype,
    )
    return torch.bucketize(distances, bounds, right=True)


def bucketize_numpy(distances: np.ndarray, upper_bounds: Iterable[int]) -> np.ndarray:
    bounds = np.asarray(validate_upper_bounds(upper_bounds), dtype=distances.dtype)
    return np.searchsorted(bounds, distances, side="right")


def bucket_labels(
    upper_bounds: Iterable[int], final_upper_bound: int | None = None,
) -> list[str]:
    bounds = validate_upper_bounds(upper_bounds)
    if final_upper_bound is not None and final_upper_bound <= bounds[-1]:
        raise ValueError("final_upper_bound must exceed the last internal boundary")
    labels: list[str] = []
    lower = 0
    for upper in bounds:
        labels.append(f"[{lower},{upper})")
        lower = upper
    if final_upper_bound is None:
        labels.append(f"[{lower},inf)")
    else:
        labels.append(f"[{lower},{int(final_upper_bound)})")
    return labels


def parse_upper_bounds(text: str) -> tuple[int, ...]:
    values = [part.strip() for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError("empty bucket bound string")
    return validate_upper_bounds(int(value) for value in values)
