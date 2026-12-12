"""Nested native traces with rectangular blocks, captured data and auxiliaries."""

import numpy as np
import pytest

from rivet import Tensor
from rivet import autograd as ad

TRANSFORMS = ["jacfwd", "jacrev", "hessian"]
COEFF = np.array([[1.0, -2.0, 3.0], [2.0, 0.5, -1.0]])
POINT = np.array([1.0, -2.0])


def model(matrix):
    def evaluate(tree, scale):
        x, bias = tree["pair"]
        h = x @ matrix + bias
        y = h * h * h * scale
        return {"y": y, "tail": (y.sum(), h)}, {"aux": h + bias}

    return evaluate


def compare(actual, expected):
    if isinstance(expected, (list, tuple, dict)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        if isinstance(expected, dict):
            assert actual.keys() == expected.keys()
        for key in expected if isinstance(expected, dict) else range(len(expected)):
            compare(actual[key], expected[key])
    else:
        np.testing.assert_allclose(
            actual.numpy(), np.asarray(expected), rtol=2e-12, atol=1e-12, strict=True
        )


@pytest.mark.parametrize("name", TRANSFORMS)
@pytest.mark.parametrize("selection", [0, (1, 0)])
def test_jit_parameter_blocks_and_aux_against_jax(name, selection):
    jax = pytest.importorskip("jax")
    with jax.enable_x64():
        jnp = jax.numpy
        transform = getattr(ad, name)(
            model(Tensor.from_numpy(COEFF)),
            argnums=selection,
            has_aux=True,
            chunk_size=2,
        )
        compiled = ad.jit(transform)
        ref = jax.jit(
            getattr(jax, name)(
                model(jnp.asarray(COEFF)), argnums=selection, has_aux=True
            )
        )
        for point in [POINT, -POINT]:
            args = {"pair": [Tensor.from_numpy(point), Tensor(0.75)]}, Tensor(1.5)
            expected = ref(
                {"pair": [jnp.asarray(point), jnp.asarray(0.75)]}, jnp.asarray(1.5)
            )
            compare(transform(*args), expected)
            compare(compiled(*args), expected)
        assert compiled.cache_size == 1


@pytest.mark.parametrize("name", TRANSFORMS)
@pytest.mark.parametrize("chunk", [1, 4])
def test_jit_grad_of_captured_jacobian_or_hessian(name, chunk):
    matrix = Tensor.from_numpy(COEFF)
    calls = []

    def penalty(scale, x):
        def field(z):
            calls.append(1)
            h = z @ matrix
            return h * h * h * scale, (h, scale * x)

        block, _ = getattr(ad, name)(field, has_aux=True, chunk_size=chunk)(x)
        return block.sum()

    transformed = ad.jit(ad.grad(penalty))
    for x in [POINT, -POINT]:
        # The mixed derivative with respect to scale removes the scale factor.
        h = x @ COEFF
        sums = COEFF.sum(axis=0)
        expected = (6 * h * sums**2 if name == "hessian" else 3 * h**2 * sums).sum()
        assert transformed(Tensor(1.5), Tensor.from_numpy(x)).item() == expected
    assert calls == [1]


@pytest.mark.parametrize("inner, outer", [("jacrev", "jacfwd"), ("jacfwd", "jacrev")])
def test_mixed_three_level_jacobians_keep_output_axis_first(inner, outer):
    matrix = Tensor.from_numpy(COEFF)

    def field(x):
        y = x @ matrix
        return y * y * y

    staged = ad.jit(
        getattr(ad, outer)(getattr(ad, inner)(field, chunk_size=2), chunk_size=1)
    )
    actual = staged(Tensor.from_numpy(POINT))
    expected = 6 * np.einsum("i,ji,ki->ijk", POINT @ COEFF, COEFF, COEFF)
    compare(actual, expected)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_selected_tensor_captured_from_outside_the_jit(name):
    point = Tensor.from_numpy(POINT)
    coeff = Tensor.from_numpy(COEFF)

    def penalty(s):
        def field(t):
            h = t @ coeff
            return h * h * h * s

        return getattr(ad, name)(field)(point).sum()

    h = POINT @ COEFF
    columns = COEFF.sum(axis=0)
    expected = (6 * h * columns**2 if name == "hessian" else 3 * h**2 * columns).sum()
    assert ad.jit(ad.grad(penalty))(Tensor(1.5)).item() == expected


@pytest.mark.parametrize("name", TRANSFORMS)
def test_mixed_constant_and_dynamic_selected_positions(name):
    x = Tensor.from_numpy(POINT)
    s = Tensor(1.5)
    op = getattr(ad, name)(lambda t, u: t * u, argnums=(0, 1))
    result = ad.jit(lambda v: op(v, x))(s)
    if name == "hessian":
        expected = (
            (np.zeros(2), np.eye(2)),
            (np.eye(2), np.zeros((2, 2, 2))),
        )
    else:
        expected = POINT, 1.5 * np.eye(2)
    compare(result, expected)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_empty_selected_tree_preserves_output_and_aux_structure(name):
    x = Tensor.from_numpy(POINT)

    def f(empty, z):
        assert empty == {}
        return {"leaves": (z, [z.sum()])}, {"aux": z * z}

    op = getattr(ad, name)(f, argnums=0, has_aux=True)
    for run in (op, ad.jit(op)):
        blocks, aux = run({}, x)
        assert blocks == {"leaves": ({}, [{}])}
        compare(aux, {"aux": POINT**2})
