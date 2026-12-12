"""Outer cotangents must survive the inner unary pullback."""

import math

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, vjp

# Exact formulas at b = 1/2. The two controls use distinct reverse rules.
SIGMOID = 1 / (1 + math.exp(-0.5))
CASES = [
    (Tensor.sin, math.cos(0.5)),
    (Tensor.sigmoid, SIGMOID * (1 - SIGMOID)),
    (Tensor.sqrt, math.sqrt(0.5)),
    (Tensor.tanh, 1 / math.cosh(0.5) ** 2),
    (Tensor.softplus, SIGMOID),
    (lambda t: t.powf(3.0), 0.75),
    (Tensor.exp, math.exp(0.5)),
    (Tensor.square, 1.0),
]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(("op", "slope"), CASES)
def test_captured_multiplier(op, slope, dtype):
    z = Tensor(0.5, dtype=dtype).require_grad()
    a = Tensor(2.0, dtype=dtype).require_grad()
    mixed = grad(lambda t: grad(lambda b: op(b) * t)(z))
    result = mixed(a)
    assert not result.requires_grad
    assert result.item() == pytest.approx(
        slope, rel=2e-7 if dtype == "float32" else 1e-14, abs=0
    )
    assert a.grad is None and z.grad is None


@pytest.mark.parametrize(("op", "slope"), CASES)
def test_positional_aliases_and_finite_difference(op, slope):
    x = Tensor(0.5, dtype="float64")

    def energy(a, b):
        return a * op(b)

    db = grad(energy, argnums=1)
    da = grad(energy, argnums=0)
    dab = grad(db, argnums=0)(x, x)
    dba = grad(da, argnums=1)(x, x)
    dbb, dab_joint = grad(db, argnums=(1, 0))(x, x)
    for result in (dab, dba, dab_joint):
        assert result.item() == pytest.approx(slope, rel=1e-14, abs=0)
    for h in (1e-5, 1e-6):
        numeric = (db(x + h, x) - db(x - h, x)) / (2 * h)
        assert numeric.item() == pytest.approx(dab.item(), rel=1e-9, abs=0)
        numeric = (db(x, x + h) - db(x, x - h)) / (2 * h)
        assert numeric.item() == pytest.approx(dbb.item(), rel=1e-8, abs=0)
    # Here both argument positions project onto the same outer leaf.
    total = grad(lambda t: db(t, t))(x)
    assert total.item() == pytest.approx(slope + dbb.item(), rel=1e-14, abs=0)


@pytest.mark.parametrize(("op", "_"), CASES)
def test_strided_vjp_seed_only(op, _):
    raw = np.array([[0.125, 0.25, 0.5], [0.625, 1.0, 1.25]])
    x = Tensor.from_numpy(raw).transpose(0, 1)
    g = Tensor.from_numpy(raw - 1).transpose(0, 1)
    v = Tensor.from_numpy(2 * raw - 0.5).transpose(0, 1)

    def projected(seed):
        _, pb = vjp(op, x)
        return (pb(seed) * v).sum()

    expected = vjp(op, x)[1](v)
    np.testing.assert_allclose(
        grad(projected)(g).numpy(), expected.numpy(), rtol=1e-14, atol=0
    )


def captured_results():
    a, z = Tensor(2.0, dtype="float64"), Tensor(0.5, dtype="float64")
    return [
        grad(lambda t, op=op: grad(lambda b: op(b) * t)(z))(a).item() for op, _ in CASES
    ]


def test_mixed_torch_reference():
    torch = pytest.importorskip("torch")
    a, b = (
        torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (2.0, 0.5)
    )
    expected = []
    for op in (
        torch.sin,
        torch.sigmoid,
        torch.sqrt,
        torch.tanh,
        torch.nn.functional.softplus,
        lambda t: t**3,
        torch.exp,
        torch.square,
    ):
        (db,) = torch.autograd.grad(op(b) * a, b, create_graph=True)
        (dab,) = torch.autograd.grad(db, a)
        expected.append(dab.item())
    np.testing.assert_allclose(captured_results(), expected, rtol=1e-14, atol=0)


def test_mixed_jax_reference():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        expected = [
            jax.grad(lambda a, op=op: jax.grad(lambda b: op(b) * a)(0.5))(2.0)
            for op in (
                jnp.sin,
                jax.nn.sigmoid,
                jnp.sqrt,
                jnp.tanh,
                jax.nn.softplus,
                lambda t: t**3,
                jnp.exp,
                jnp.square,
            )
        ]
        np.testing.assert_allclose(captured_results(), expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_contiguous_views_with_nonzero_offsets(dtype):
    raw = np.arange(25, dtype=dtype) * 0.125
    data = Tensor.from_numpy(raw)
    x, g, h = data[2:7], data[9:14], data[18:23]
    result = grad(lambda t: (vjp(Tensor.sin, t)[1](g) * h).sum())(x)
    expected = -np.sin(raw[2:7].astype("float64")) * raw[9:14] * raw[18:23]
    np.testing.assert_allclose(
        result.numpy(), expected, rtol=1e-7 if dtype == "float32" else 1e-15, atol=0
    )
