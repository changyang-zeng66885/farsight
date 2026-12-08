from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch


MAX_WEIGHTED_MSE = "max_weighted_mse"
MAX_WEIGHTED_LOG_MSE = "max_weighted_log_mse"
MAX_WEIGHTED_ALTERNATING = "max_weighted_alternating"
MAX_WEIGHTED_ISOTONIC = "max_weighted_isotonic"

MAX_WEIGHTED_METHODS = (
    MAX_WEIGHTED_MSE,
    MAX_WEIGHTED_LOG_MSE,
    MAX_WEIGHTED_ALTERNATING,
    MAX_WEIGHTED_ISOTONIC,
)


@dataclass(frozen=True)
class FittedWeightedMax:
    """Per-layer/KV-head coefficients for ``max_b(c_b * x_b)``."""

    coefficients: dict[str, np.ndarray]
    train_rows_seen: int
    retained_rows: int
    fit_metrics: dict[str, dict[str, float]]
    loss_history: dict[str, list[float]]
    winning_fraction: dict[str, np.ndarray]
    kvzip_max_winning_fraction: np.ndarray


@dataclass
class TokenReservoirUpdate:
    """A lossless, preplanned reservoir update awaiting streamed values.

    New indices are token-row indices in the incoming sample. The x and y
    tensors already contain retained old rows in their final stable order; a
    streaming collector fills only the new_x/new_y suffix before commit.
    """

    rows: int
    priorities: np.ndarray
    new_indices: np.ndarray
    x: torch.Tensor
    y: torch.Tensor
    rng_state_before: dict

    @property
    def new_start(self) -> int:
        return int(self.x.shape[2] - self.new_indices.size)

    @property
    def new_x(self) -> torch.Tensor:
        return self.x[:, :, self.new_start :, :]

    @property
    def new_y(self) -> torch.Tensor:
        return self.y[:, :, self.new_start :]


class TokenReservoir:
    """Uniformly retain token rows while keeping all layer/head observations.

    A row is one context-token position.  Sampling the token axis jointly keeps
    the layer/head tensors aligned and bounds host memory independently of the
    number and length of training contexts.
    """

    def __init__(self, capacity: int, seed: int = 42) -> None:
        if capacity <= 0:
            raise ValueError("reservoir capacity must be positive")
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(seed)
        self.priorities = np.empty(0, dtype=np.float64)
        self.x: torch.Tensor | None = None
        self.y: torch.Tensor | None = None
        self.rows_seen = 0
        self._pending_update: TokenReservoirUpdate | None = None

    @property
    def retained_rows(self) -> int:
        return int(self.priorities.size)

    @torch.no_grad()
    def add(self, x: torch.Tensor, y: torch.Tensor) -> int:
        _validate_xy(x, y)
        rows = int(x.shape[2])
        if rows == 0:
            return 0
        if self.x is not None and (
            x.shape[:2] != self.x.shape[:2] or x.shape[3] != self.x.shape[3]
        ):
            raise ValueError("reservoir tensor dimensions changed between samples")

        new_priorities = self.rng.random(rows)
        combined_priorities = np.concatenate((self.priorities, new_priorities))
        keep_count = min(self.capacity, combined_priorities.size)
        if keep_count == combined_priorities.size:
            selected = np.arange(keep_count, dtype=np.int64)
        else:
            selected = np.argpartition(
                combined_priorities, combined_priorities.size - keep_count
            )[-keep_count:]
            # Stable storage order makes saved bundles reproducible even though
            # priority order is irrelevant to the fit.
            selected.sort()

        old_count = self.retained_rows
        old_selected = selected[selected < old_count]
        new_selected = selected[selected >= old_count] - old_count

        x_parts: list[torch.Tensor] = []
        y_parts: list[torch.Tensor] = []
        if old_selected.size:
            assert self.x is not None and self.y is not None
            old_index = torch.from_numpy(old_selected)
            x_parts.append(self.x.index_select(2, old_index))
            y_parts.append(self.y.index_select(2, old_index))
        if new_selected.size:
            new_index = torch.as_tensor(
                new_selected, dtype=torch.long, device=x.device
            )
            x_parts.append(x.index_select(2, new_index).detach().float().cpu())
            y_parts.append(y.index_select(2, new_index).detach().float().cpu())

        self.x = torch.cat(x_parts, dim=2).contiguous()
        self.y = torch.cat(y_parts, dim=2).contiguous()
        self.priorities = combined_priorities[selected]
        self.rows_seen += rows
        return rows

    @torch.no_grad()
    def begin_update(
        self,
        rows: int,
        *,
        layers: int,
        heads: int,
        features: int,
    ) -> TokenReservoirUpdate:
        """Plan an exact update before streamed features are collected.

        Priorities and stable row order match add(). If collection fails,
        abort_update() restores the RNG state so skipped samples do not perturb
        later reservoir membership.
        """

        if self._pending_update is not None:
            raise RuntimeError("a reservoir update is already pending")
        if rows <= 0:
            raise ValueError("reservoir update rows must be positive")
        if min(layers, heads, features) <= 0:
            raise ValueError("reservoir tensor dimensions must be positive")
        if self.x is not None and (
            self.x.shape[:2] != (layers, heads) or self.x.shape[3] != features
        ):
            raise ValueError("reservoir tensor dimensions changed between samples")

        rng_state_before = copy.deepcopy(self.rng.bit_generator.state)
        try:
            new_priorities = self.rng.random(rows)
            combined_priorities = np.concatenate((self.priorities, new_priorities))
            keep_count = min(self.capacity, combined_priorities.size)
            if keep_count == combined_priorities.size:
                selected = np.arange(keep_count, dtype=np.int64)
            else:
                selected = np.argpartition(
                    combined_priorities, combined_priorities.size - keep_count
                )[-keep_count:]
                selected.sort()

            old_count = self.retained_rows
            old_selected = selected[selected < old_count]
            new_selected = selected[selected >= old_count] - old_count
            next_x = torch.empty(
                (layers, heads, keep_count, features), dtype=torch.float32
            )
            next_y = torch.empty((layers, heads, keep_count), dtype=torch.float32)

            if old_selected.size:
                assert self.x is not None and self.y is not None
                old_index = torch.from_numpy(old_selected)
                old_keep = int(old_selected.size)
                # Limit temporary copies to one layer/head instead of one full
                # reservoir-sized index_select.
                for layer in range(layers):
                    for head in range(heads):
                        next_x[layer, head, :old_keep].copy_(
                            self.x[layer, head].index_select(0, old_index)
                        )
                        next_y[layer, head, :old_keep].copy_(
                            self.y[layer, head].index_select(0, old_index)
                        )

            update = TokenReservoirUpdate(
                rows=int(rows),
                priorities=combined_priorities[selected],
                new_indices=new_selected.astype(np.int64, copy=False),
                x=next_x,
                y=next_y,
                rng_state_before=rng_state_before,
            )
            self._pending_update = update
            return update
        except Exception:
            self.rng.bit_generator.state = rng_state_before
            raise

    def commit_update(self, update: TokenReservoirUpdate) -> None:
        if self._pending_update is not update:
            raise ValueError("reservoir update is not the active pending update")
        self.x = update.x
        self.y = update.y
        self.priorities = update.priorities
        self.rows_seen += update.rows
        self._pending_update = None

    def abort_update(self, update: TokenReservoirUpdate) -> None:
        if self._pending_update is not update:
            return
        self.rng.bit_generator.state = update.rng_state_before
        self._pending_update = None

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.x is None or self.y is None or self.retained_rows == 0:
            raise ValueError("training reservoir is empty")
        return self.x, self.y


def fit_weighted_max_models(
    reservoir: TokenReservoir,
    *,
    methods: Sequence[str] = MAX_WEIGHTED_METHODS,
    steps: int = 300,
    learning_rate: float = 0.03,
    batch_size: int = 1024,
    alternating_iterations: int = 20,
    fit_device: str | torch.device = "cpu",
    seed: int = 42,
    log_epsilon: float = 1e-12,
    log_coefficient_bound: float = 13.815510557964274,
) -> FittedWeightedMax:
    """Fit several nonnegative weighted-max regressions on one reservoir.

    ``max_weighted_mse`` directly minimizes per-head scale-normalized MSE.
    ``max_weighted_log_mse`` uses the exact max-plus identity in log space.
    ``max_weighted_alternating`` alternates hard winner assignment with a
    closed-form nonnegative scalar least-squares update for every bucket.
    ``max_weighted_isotonic`` uses the same alternating objective, but replaces
    the independent update with weighted isotonic regression so coefficients
    are nonnegative and nondecreasing with distance. Every method uses the
    exact hard max at inference.
    """

    requested = tuple(dict.fromkeys(methods))
    unknown = sorted(set(requested) - set(MAX_WEIGHTED_METHODS))
    if unknown:
        raise ValueError(f"unknown weighted-max methods: {unknown}")
    if not requested:
        raise ValueError("at least one weighted-max method is required")
    if steps <= 0 or batch_size <= 0:
        raise ValueError("steps and batch_size must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if alternating_iterations <= 0:
        raise ValueError("alternating_iterations must be positive")
    if log_epsilon <= 0 or log_coefficient_bound <= 0:
        raise ValueError("log epsilon and coefficient bound must be positive")

    device = torch.device(fit_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"fit device {device} requested but CUDA is unavailable")

    x, y = reservoir.tensors()
    initial = _initial_coefficients(x, y, batch_size=max(batch_size, 256))
    coefficients: dict[str, np.ndarray] = {}
    histories: dict[str, list[float]] = {}

    for offset, method in enumerate(requested):
        if method in {MAX_WEIGHTED_ALTERNATING, MAX_WEIGHTED_ISOTONIC}:
            coefficient, history = _fit_alternating(
                x,
                y,
                initial,
                iterations=alternating_iterations,
                batch_size=batch_size,
                device=device,
                epsilon=log_epsilon,
                isotonic=method == MAX_WEIGHTED_ISOTONIC,
            )
        else:
            objective = "mse" if method == MAX_WEIGHTED_MSE else "log_mse"
            coefficient, history = _fit_adam(
                x,
                y,
                initial,
                objective=objective,
                steps=steps,
                learning_rate=learning_rate,
                batch_size=batch_size,
                device=device,
                seed=seed + offset,
                epsilon=log_epsilon,
                log_coefficient_bound=log_coefficient_bound,
            )
        coefficients[method] = coefficient.numpy()
        histories[method] = history

    metrics, winning_fraction, kvzip_max_winning_fraction = _fit_diagnostics(
        x,
        y,
        coefficients,
        batch_size=batch_size,
        epsilon=log_epsilon,
    )
    return FittedWeightedMax(
        coefficients=coefficients,
        train_rows_seen=reservoir.rows_seen,
        retained_rows=reservoir.retained_rows,
        fit_metrics=metrics,
        loss_history=histories,
        winning_fraction=winning_fraction,
        kvzip_max_winning_fraction=kvzip_max_winning_fraction,
    )


@torch.no_grad()
def predict_weighted_max(
    x: torch.Tensor, coefficient: np.ndarray | torch.Tensor
) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError("x must have shape [layers, heads, tokens, features]")
    coef = torch.as_tensor(coefficient, dtype=torch.float32, device=x.device)
    if coef.shape != x.shape[:2] + x.shape[3:]:
        raise ValueError(
            f"coefficient shape {tuple(coef.shape)} does not match "
            f"x shape {tuple(x.shape)}"
        )
    if not bool(torch.isfinite(coef).all()) or bool((coef < 0).any()):
        raise ValueError("weighted-max coefficients must be finite and nonnegative")
    return (x.float() * coef.unsqueeze(2)).amax(dim=-1)


@torch.no_grad()
def predict_weighted_max_methods(
    x: torch.Tensor, fitted: FittedWeightedMax
) -> dict[str, torch.Tensor]:
    return {
        method: predict_weighted_max(x, coefficient)
        for method, coefficient in fitted.coefficients.items()
    }


def _validate_xy(x: torch.Tensor, y: torch.Tensor) -> None:
    if x.ndim != 4 or y.ndim != 3:
        raise ValueError("expected x=[L,H,T,F] and y=[L,H,T]")
    if x.shape[:3] != y.shape:
        raise ValueError(f"x/y shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}")
    if x.shape[3] <= 0:
        raise ValueError("x must contain at least one feature")
    if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
        raise ValueError("training tensors contain non-finite values")
    if bool((x < 0).any()) or bool((y < 0).any()):
        raise ValueError("attention features and targets must be nonnegative")


@torch.no_grad()
def _initial_coefficients(
    x: torch.Tensor, y: torch.Tensor, *, batch_size: int
) -> torch.Tensor:
    """Univariate slopes followed by one global scale fit per layer/head."""

    layers, heads, rows, features = x.shape
    numerator = torch.zeros((layers, heads, features), dtype=torch.float64)
    denominator = torch.zeros_like(numerator)
    for start in range(0, rows, batch_size):
        xb = x[:, :, start : start + batch_size].double()
        yb = y[:, :, start : start + batch_size].double()
        numerator.add_(torch.einsum("lhtf,lht->lhf", xb, yb))
        denominator.add_(torch.einsum("lhtf,lhtf->lhf", xb, xb))
    active = denominator > torch.finfo(torch.float64).eps
    coefficient = torch.zeros_like(numerator)
    coefficient[active] = numerator[active] / denominator[active]

    scale_numerator = torch.zeros((layers, heads), dtype=torch.float64)
    scale_denominator = torch.zeros_like(scale_numerator)
    for start in range(0, rows, batch_size):
        xb = x[:, :, start : start + batch_size].double()
        yb = y[:, :, start : start + batch_size].double()
        prediction = (xb * coefficient.unsqueeze(2)).amax(dim=-1)
        scale_numerator.add_((prediction * yb).sum(dim=2))
        scale_denominator.add_(prediction.square().sum(dim=2))
    scale = torch.ones_like(scale_numerator)
    valid_scale = scale_denominator > torch.finfo(torch.float64).eps
    scale[valid_scale] = scale_numerator[valid_scale] / scale_denominator[valid_scale]
    coefficient.mul_(scale.unsqueeze(-1)).clamp_(min=0.0)
    return coefficient.float()


def _fit_adam(
    x: torch.Tensor,
    y: torch.Tensor,
    initial: torch.Tensor,
    *,
    objective: str,
    steps: int,
    learning_rate: float,
    batch_size: int,
    device: torch.device,
    seed: int,
    epsilon: float,
    log_coefficient_bound: float,
) -> tuple[torch.Tensor, list[float]]:
    rows = int(x.shape[2])
    safe_initial = initial.clamp(
        min=float(np.exp(-log_coefficient_bound)),
        max=float(np.exp(log_coefficient_bound)),
    )
    log_coefficient = safe_initial.log().to(device).requires_grad_(True)
    optimizer = torch.optim.Adam([log_coefficient], lr=learning_rate)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    target_rms = y.square().mean(dim=2).sqrt().clamp_min(epsilon).to(device)
    history: list[float] = []

    for _ in range(steps):
        take = min(batch_size, rows)
        index = torch.randint(rows, (take,), generator=generator)
        xb = x.index_select(2, index).to(device, non_blocking=True)
        yb = y.index_select(2, index).to(device, non_blocking=True)
        coefficient = log_coefficient.exp()
        prediction = (xb * coefficient.unsqueeze(2)).amax(dim=-1)
        if objective == "mse":
            residual = (prediction - yb) / target_rms.unsqueeze(2)
        elif objective == "log_mse":
            residual = torch.log(prediction.clamp_min(epsilon)) - torch.log(
                yb.clamp_min(epsilon)
            )
        else:
            raise ValueError(f"unsupported Adam objective: {objective}")
        loss = residual.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            log_coefficient.clamp_(
                min=-log_coefficient_bound, max=log_coefficient_bound
            )
        history.append(float(loss.detach().cpu()))

    return log_coefficient.detach().exp().float().cpu(), history


@torch.no_grad()
def _fit_alternating(
    x: torch.Tensor,
    y: torch.Tensor,
    initial: torch.Tensor,
    *,
    iterations: int,
    batch_size: int,
    device: torch.device,
    epsilon: float,
    isotonic: bool = False,
) -> tuple[torch.Tensor, list[float]]:
    coefficient = initial.to(device)
    if isotonic:
        coefficient = weighted_isotonic_non_decreasing(
            coefficient,
            torch.ones_like(coefficient),
            epsilon=epsilon,
        )
    target_rms = y.square().mean(dim=2).sqrt().clamp_min(epsilon).to(device)
    best = coefficient.clone()
    best_loss = float("inf")
    history: list[float] = []

    for _ in range(iterations):
        numerator = torch.zeros_like(coefficient)
        denominator = torch.zeros_like(coefficient)
        for start in range(0, x.shape[2], batch_size):
            xb = x[:, :, start : start + batch_size].to(device, non_blocking=True)
            yb = y[:, :, start : start + batch_size].to(device, non_blocking=True)
            winner = (xb * coefficient.unsqueeze(2)).argmax(dim=-1)
            winner_x = xb.gather(3, winner.unsqueeze(-1)).squeeze(-1)
            numerator.scatter_add_(2, winner, winner_x * yb)
            denominator.scatter_add_(2, winner, winner_x.square())
        updated = coefficient.clone()
        active = denominator > epsilon
        updated[active] = numerator[active] / denominator[active]
        updated.clamp_min_(0.0)
        coefficient = (
            weighted_isotonic_non_decreasing(
                updated,
                denominator,
                epsilon=epsilon,
            )
            if isotonic
            else updated
        )

        loss = _normalized_mse(
            x, y, coefficient, target_rms, batch_size=batch_size, device=device
        )
        history.append(loss)
        if loss < best_loss:
            best_loss = loss
            best = coefficient.clone()

    return best.float().cpu(), history


@torch.no_grad()
def weighted_isotonic_non_decreasing(
    values: torch.Tensor,
    weights: torch.Tensor,
    *,
    epsilon: float = 1e-12,
) -> torch.Tensor:
    """Project the last axis onto nonnegative, nondecreasing sequences.

    Positive-weight entries are solved exactly with the weighted
    pool-adjacent-violators algorithm. Zero-weight entries do not affect the
    objective; they are filled by monotone linear interpolation between the
    nearest fitted active entries (and by constant extrapolation at the ends).
    """
    if values.shape != weights.shape or values.ndim < 1:
        raise ValueError("values and weights must have the same non-empty shape")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if not bool(torch.isfinite(values).all()) or not bool(torch.isfinite(weights).all()):
        raise ValueError("isotonic values and weights must be finite")
    if bool((values < 0).any()) or bool((weights < 0).any()):
        raise ValueError("isotonic values and weights must be nonnegative")

    original_device = values.device
    original_dtype = values.dtype
    feature_count = int(values.shape[-1])
    flat_values = values.detach().double().cpu().reshape(-1, feature_count)
    flat_weights = weights.detach().double().cpu().reshape(-1, feature_count)
    output = torch.empty_like(flat_values)

    for row in range(flat_values.shape[0]):
        active = torch.where(flat_weights[row] > epsilon)[0].numpy()
        if active.size == 0:
            # There is no data term for this curve. An equal-weight projection
            # of the supplied values gives a deterministic feasible fallback.
            active = np.arange(feature_count, dtype=np.int64)
            active_weights = np.ones(feature_count, dtype=np.float64)
        else:
            active_weights = flat_weights[row, active].numpy()
        active_values = flat_values[row, active].numpy()
        fitted_active = _weighted_pava(active_values, active_weights)

        fitted = np.interp(
            np.arange(feature_count, dtype=np.float64),
            active.astype(np.float64),
            fitted_active,
        )
        output[row] = torch.from_numpy(fitted)

    return output.reshape(values.shape).to(
        device=original_device,
        dtype=original_dtype,
    )


def _weighted_pava(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted PAVA for one finite sequence with strictly positive weights."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or weights.shape != values.shape or values.size == 0:
        raise ValueError("PAVA expects equally sized, non-empty vectors")
    if not np.isfinite(values).all() or not np.isfinite(weights).all():
        raise ValueError("PAVA inputs must be finite")
    if (values < 0).any() or (weights <= 0).any():
        raise ValueError("PAVA values must be nonnegative and weights positive")

    starts: list[int] = []
    ends: list[int] = []
    block_weights: list[float] = []
    weighted_sums: list[float] = []
    for index, (value, weight) in enumerate(zip(values, weights)):
        starts.append(index)
        ends.append(index + 1)
        block_weights.append(float(weight))
        weighted_sums.append(float(value * weight))
        while len(starts) >= 2:
            left_mean = weighted_sums[-2] / block_weights[-2]
            right_mean = weighted_sums[-1] / block_weights[-1]
            if left_mean <= right_mean:
                break
            ends[-2] = ends[-1]
            block_weights[-2] += block_weights[-1]
            weighted_sums[-2] += weighted_sums[-1]
            starts.pop()
            ends.pop()
            block_weights.pop()
            weighted_sums.pop()

    fitted = np.empty_like(values)
    for start, end, weight, weighted_sum in zip(
        starts, ends, block_weights, weighted_sums
    ):
        fitted[start:end] = weighted_sum / weight
    return fitted


@torch.no_grad()
def _normalized_mse(
    x: torch.Tensor,
    y: torch.Tensor,
    coefficient: torch.Tensor,
    target_rms: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> float:
    squared_sum = 0.0
    count = 0
    for start in range(0, x.shape[2], batch_size):
        xb = x[:, :, start : start + batch_size].to(device, non_blocking=True)
        yb = y[:, :, start : start + batch_size].to(device, non_blocking=True)
        prediction = (xb * coefficient.unsqueeze(2)).amax(dim=-1)
        residual = (prediction - yb) / target_rms.unsqueeze(2)
        squared_sum += float(residual.square().sum().cpu())
        count += residual.numel()
    return squared_sum / count


@torch.no_grad()
def _fit_diagnostics(
    x: torch.Tensor,
    y: torch.Tensor,
    coefficients: dict[str, np.ndarray],
    *,
    batch_size: int,
    epsilon: float,
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, np.ndarray],
    np.ndarray,
]:
    target_rms = y.square().mean(dim=2).sqrt().clamp_min(epsilon)
    metrics: dict[str, dict[str, float]] = {}
    winning_fraction: dict[str, np.ndarray] = {}
    kvzip_max_wins = torch.zeros(
        x.shape[:2] + x.shape[3:], dtype=torch.int64
    )
    for start in range(0, x.shape[2], batch_size):
        winner = x[:, :, start : start + batch_size].argmax(dim=-1)
        kvzip_max_wins.scatter_add_(
            2, winner, torch.ones_like(winner, dtype=torch.int64)
        )
    kvzip_max_winning_fraction = (
        kvzip_max_wins.float() / x.shape[2]
    ).numpy()
    for method, coefficient_array in coefficients.items():
        coefficient = torch.from_numpy(coefficient_array).float()
        raw_squared = 0.0
        normalized_squared = 0.0
        log_squared = 0.0
        absolute = 0.0
        count = 0
        wins = torch.zeros_like(coefficient, dtype=torch.int64)
        for start in range(0, x.shape[2], batch_size):
            xb = x[:, :, start : start + batch_size]
            yb = y[:, :, start : start + batch_size]
            scores = xb * coefficient.unsqueeze(2)
            prediction, winner = scores.max(dim=-1)
            residual = prediction - yb
            raw_squared += float(residual.square().sum())
            normalized_squared += float(
                (residual / target_rms.unsqueeze(2)).square().sum()
            )
            log_squared += float(
                (
                    torch.log(prediction.clamp_min(epsilon))
                    - torch.log(yb.clamp_min(epsilon))
                )
                .square()
                .sum()
            )
            absolute += float(residual.abs().sum())
            count += residual.numel()
            wins.scatter_add_(2, winner, torch.ones_like(winner, dtype=torch.int64))
        metrics[method] = {
            "mse": raw_squared / count,
            "normalized_mse": normalized_squared / count,
            "log_mse": log_squared / count,
            "mae": absolute / count,
        }
        winning_fraction[method] = (wins.float() / x.shape[2]).numpy()
    return metrics, winning_fraction, kvzip_max_winning_fraction
