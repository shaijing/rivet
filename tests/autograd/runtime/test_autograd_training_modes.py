"""Precision, recomputation, scaling and scheduling share a training graph."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    LossScaler,
    MixedPrecision,
    autocast,
    backward_many,
    checkpoint,
    current_autocast,
    grad,
    gradients,
    parallel_backward,
)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_parallel_checkpointed_scaled_update_matches_serial(dtype):
    rng = np.random.default_rng(812)
    policy = MixedPrecision(dtype)
    weights = policy.master_parameter(
        Tensor.from_numpy(rng.normal(size=(5, 2)).astype("float32"))
    )
    batch = Tensor.from_numpy(rng.normal(size=(6, 5)).astype("float32"))
    scaler = LossScaler.dynamic(initial_scale=128.0, growth_interval=1)
    with autocast(dtype):
        plain = (batch @ weights).square().sum()
        reference = gradients(plain, weights)[0]
        losses = tuple(
            scaler.scale(checkpoint(lambda w, x=x: (x @ w).square().sum(), weights))
            for x in (batch[:3], batch[3:])
        )
    assert current_autocast() is None
    steps = []
    with parallel_backward(2):
        backward_many(losses)
        assert scaler.step(weights.grad, lambda gs: steps.append(gs[0]))
        assert scaler.get_scale() == 256.0
        assert (steps[0].shape, steps[0].dtype) == (weights.shape, "float32")
        np.testing.assert_allclose(
            steps[0].numpy(), reference.numpy(), rtol=2e-6, atol=1e-6
        )
        snapshot = weights.grad
        weights.zero_grad()
        assert not scaler.step(
            Tensor(float("inf"), dtype="float32"), lambda _: steps.append(None)
        )
        assert len(steps) == 1 and scaler.get_scale() == 128.0
        np.testing.assert_array_equal(snapshot.numpy(), steps[0].numpy() * 128.0)
    assert weights.grad is None


def test_higher_order_parallelism_bypasses_autocast_on_reverse():
    a = Tensor([[1.25, 0.25], [-0.375, 2.0]], dtype="float32")
    b = Tensor([[0.5, 0.75], [1.0, 1.0]], dtype="float32")

    def loss(t):
        with autocast("float16"):
            return (t @ b).square().sum() + (b @ t).square().sum()

    direction = Tensor([[0.073, 1.031], [0.07, -1.307]], dtype="float32")

    def curvature(t):
        return (grad(loss)(t) * direction).sum()

    with parallel_backward(3):
        actual = grad(curvature)(a)
    expected = 2 * ((direction @ b) @ b.t() + b.t() @ (b @ direction))
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=2e-6, atol=1e-6)
