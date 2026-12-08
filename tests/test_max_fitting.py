from __future__ import annotations

import numpy as np
import torch

from kvzip_corr.max_fitting import (
    MAX_WEIGHTED_ALTERNATING,
    MAX_WEIGHTED_ISOTONIC,
    MAX_WEIGHTED_LOG_MSE,
    MAX_WEIGHTED_MSE,
    TokenReservoir,
    fit_weighted_max_models,
    predict_weighted_max,
    weighted_isotonic_non_decreasing,
)


def test_weighted_max_prediction_matches_formula():
    x = torch.tensor(
        [[[[0.2, 0.8, 0.4], [0.7, 0.1, 0.5]]]], dtype=torch.float32
    )
    coefficient = np.asarray([[[2.0, 0.5, 3.0]]], dtype=np.float32)
    prediction = predict_weighted_max(x, coefficient)
    expected = torch.tensor([[[1.2, 1.5]]], dtype=torch.float32)
    torch.testing.assert_close(prediction, expected)


def test_token_reservoir_is_bounded_and_deterministic():
    def build(seed: int) -> TokenReservoir:
        reservoir = TokenReservoir(7, seed=seed)
        for start in (0, 6):
            values = torch.arange(start, start + 6, dtype=torch.float32)
            x = values.reshape(1, 1, 6, 1)
            y = values.reshape(1, 1, 6)
            reservoir.add(x, y)
        return reservoir

    first = build(9)
    second = build(9)
    assert first.rows_seen == 12
    assert first.retained_rows == 7
    torch.testing.assert_close(first.tensors()[0], second.tensors()[0])
    torch.testing.assert_close(first.tensors()[1], second.tensors()[1])


def test_streamed_reservoir_update_matches_dense_add_exactly():
    dense = TokenReservoir(7, seed=9)
    streamed = TokenReservoir(7, seed=9)
    for start in (0, 6, 12):
        values = torch.arange(start, start + 6, dtype=torch.float32)
        x = torch.stack((values, values + 0.25), dim=-1).reshape(1, 1, 6, 2)
        y = (values + 0.5).reshape(1, 1, 6)
        dense.add(x, y)

        update = streamed.begin_update(6, layers=1, heads=1, features=2)
        index = torch.from_numpy(update.new_indices)
        update.new_x.copy_(x.index_select(2, index))
        update.new_y.copy_(y.index_select(2, index))
        streamed.commit_update(update)

    np.testing.assert_array_equal(streamed.priorities, dense.priorities)
    torch.testing.assert_close(streamed.tensors()[0], dense.tensors()[0])
    torch.testing.assert_close(streamed.tensors()[1], dense.tensors()[1])
    assert streamed.rows_seen == dense.rows_seen


def test_aborted_streamed_reservoir_update_restores_rng():
    reference = TokenReservoir(4, seed=11)
    streamed = TokenReservoir(4, seed=11)
    abandoned = streamed.begin_update(5, layers=1, heads=1, features=1)
    streamed.abort_update(abandoned)

    x = torch.arange(5, dtype=torch.float32).reshape(1, 1, 5, 1)
    y = x[..., 0]
    reference.add(x, y)
    update = streamed.begin_update(5, layers=1, heads=1, features=1)
    index = torch.from_numpy(update.new_indices)
    update.new_x.copy_(x.index_select(2, index))
    update.new_y.copy_(y.index_select(2, index))
    streamed.commit_update(update)

    np.testing.assert_array_equal(streamed.priorities, reference.priorities)
    torch.testing.assert_close(streamed.tensors()[0], reference.tensors()[0])
    torch.testing.assert_close(streamed.tensors()[1], reference.tensors()[1])


def test_all_weighted_max_fits_recover_synthetic_coefficients():
    generator = torch.Generator().manual_seed(7)
    x = torch.rand((1, 1, 800, 3), generator=generator)
    expected = torch.tensor([0.4, 1.7, 0.8])
    y = (x * expected).amax(dim=-1)
    reservoir = TokenReservoir(800, seed=3)
    reservoir.add(x, y)

    unconstrained_methods = (
        MAX_WEIGHTED_MSE,
        MAX_WEIGHTED_LOG_MSE,
        MAX_WEIGHTED_ALTERNATING,
    )
    fitted = fit_weighted_max_models(
        reservoir,
        methods=unconstrained_methods,
        steps=160,
        learning_rate=0.05,
        batch_size=256,
        alternating_iterations=12,
        seed=5,
    )
    assert tuple(fitted.coefficients) == unconstrained_methods
    for method, coefficient in fitted.coefficients.items():
        np.testing.assert_allclose(
            coefficient.reshape(-1), expected.numpy(), rtol=2e-2, atol=2e-2,
            err_msg=method,
        )
        assert fitted.fit_metrics[method]["normalized_mse"] < 1e-3
        np.testing.assert_allclose(
            fitted.winning_fraction[method].sum(axis=-1), 1.0, atol=1e-6
        )
    expected_kvzip_winning = (
        torch.nn.functional.one_hot(x.argmax(dim=-1), num_classes=x.shape[-1])
        .float()
        .mean(dim=2)
        .numpy()
    )
    np.testing.assert_allclose(
        fitted.kvzip_max_winning_fraction,
        expected_kvzip_winning,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        fitted.kvzip_max_winning_fraction.sum(axis=-1), 1.0, atol=1e-6
    )


def test_weighted_isotonic_projection_pools_violations_and_fills_gaps():
    values = torch.tensor(
        [[1.0, 3.0, 2.0, 5.0], [3.0, 9.0, 2.0, 4.0]],
        dtype=torch.float32,
    )
    weights = torch.tensor(
        [[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0]],
        dtype=torch.float32,
    )
    fitted = weighted_isotonic_non_decreasing(values, weights)
    expected = torch.tensor(
        [[1.0, 2.5, 2.5, 5.0], [2.5, 2.5, 2.5, 4.0]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(fitted, expected)
    assert bool((fitted[..., 1:] >= fitted[..., :-1]).all())


def test_isotonic_weighted_max_fit_is_monotone():
    generator = torch.Generator().manual_seed(17)
    x = torch.rand((1, 2, 1000, 4), generator=generator)
    expected = torch.tensor([0.3, 0.8, 1.2, 2.0])
    y = (x * expected).amax(dim=-1)
    reservoir = TokenReservoir(1000, seed=4)
    reservoir.add(x, y)

    fitted = fit_weighted_max_models(
        reservoir,
        methods=(MAX_WEIGHTED_ISOTONIC,),
        batch_size=256,
        alternating_iterations=20,
    )
    coefficient = fitted.coefficients[MAX_WEIGHTED_ISOTONIC]
    assert np.all(np.diff(coefficient, axis=-1) >= -1e-7)
    assert fitted.fit_metrics[MAX_WEIGHTED_ISOTONIC]["normalized_mse"] < 1e-3
