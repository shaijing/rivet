"""Differentiate through a training step with a captured target."""

import numpy as np
import pytest

from rivet import Tensor, autograd


def state(tensor):
    return (tensor([2.0, -1.0]), tensor(0.5)), tensor(0.25), tensor([-1.0, 0.5])


def derivatives(ad, inputs):
    def prediction(args):
        initial, rate, target = args

        def training_loss(params):
            w, b = params
            residual = w + b - target
            return 0.5 * (residual * residual).sum()

        dw, db = ad.grad(training_loss)(initial)
        w, b = initial
        return (w - rate * dw) + (b - rate * db)

    def objective(args):
        z = prediction(args)
        return 0.5 * (z * z).sum()

    return (
        prediction(inputs),
        ad.jacfwd(prediction)(inputs),
        ad.jacrev(prediction)(inputs),
        ad.grad(objective)(inputs),
        ad.hessian(objective)(inputs),
    )


def compare(actual, expected):
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        for a, e in zip(actual, expected, strict=True):
            compare(a, e)
    else:
        value = actual.numpy()
        reference = np.asarray(expected)
        assert value.shape == reference.shape
        assert value.dtype == reference.dtype == np.float64
        np.testing.assert_array_equal(value, reference)


def test_update_blocks_including_mixed_rate_derivatives():
    (w, b), rate, target = state(np.asarray)
    # Updating a shared bias adds the sum of both residuals to each
    # coordinate of the weight gradient in prediction space.
    k = np.eye(2) + np.ones((2, 2))
    residual = w + b - target
    z = w + b - rate * k @ residual
    dw = np.eye(2) - rate * k
    jac = np.column_stack((dw, dw.sum(1), -k @ residual, rate * k))
    gradient = jac.T @ z
    hess = jac.T @ jac
    # The prediction is affine in either rate or the remaining arguments
    # separately. Its only nonzero second derivatives are mixed blocks.
    mixed = z @ np.column_stack((-k, -k.sum(1), np.zeros(2), k))
    hess[3, :] += mixed
    hess[:, 3] += mixed

    def blocks(a):
        return (a[..., :2], a[..., 2]), a[..., 3], a[..., 4:]

    def rows(a):
        return (blocks(a[:2]), blocks(a[2])), blocks(a[3]), blocks(a[4:])

    expected = z, blocks(jac), blocks(jac), blocks(gradient), rows(hess)
    compare(derivatives(autograd, state(Tensor)), expected)


def test_update_matches_jax_x64_leaf_by_leaf():
    jax = pytest.importorskip("jax")
    with jax.enable_x64():
        reference = derivatives(jax, state(jax.numpy.asarray))
        compare(derivatives(autograd, state(Tensor)), reference)
