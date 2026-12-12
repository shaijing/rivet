"""Directional and framework checks with identical F64 inputs and cotangents."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, no_grad, vjp


def check_vjp(f, x, direction, seed):
    """Check the adjoint of a smooth map without materializing its Jacobian."""
    y, pullback = vjp(f, x)
    assert x.dtype == direction.dtype == y.dtype == seed.dtype == "float64"
    assert x.shape == direction.shape and y.shape == seed.shape
    adjoint = (direction * pullback(seed)).sum().item()
    assert np.isfinite(adjoint)
    for h in (1e-5, 1e-6):
        tangent = (f(x + h * direction) - f(x - h * direction)) / (2 * h)
        numeric = (seed * tangent).sum().item()
        assert np.isfinite(numeric)
        np.testing.assert_allclose(adjoint, numeric, rtol=1e-5, atol=1e-7)


def data():
    rng = np.random.default_rng(314)
    return [rng.uniform(0.16, 0.75, (3, 4)).T for _ in range(3)]


def view(a):
    return Tensor.from_numpy(a.T.copy()).transpose(0, 1)


SMOOTH = {
    name: (lambda x, name=name: getattr(x, name)())
    for name in [
        "abs",
        "log1p",
        "expm1",
        "sqrt",
        "recip",
        "rsqrt",
        "sigmoid",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "atanh",
        "erf",
        "erfc",
        "erfinv",
        "gamma",
        "lgamma",
        "digamma",
        "log_ndtr",
        "deg2rad",
        "rad2deg",
        "silu",
        "gelu",
        "gelu_erf",
        "softplus",
    ]
}
SMOOTH.update(
    {
        "beta": lambda t: t.beta(t[0]),
        "betainc": lambda t: t.betainc(2.5, 3.0),
        "bessel_jn": lambda t: t.bessel_jn(1),
        "bessel_yn": lambda t: t.bessel_yn(1),
        "zeta": lambda t: t.zeta(2.5),
        "polygamma": lambda t: t.polygamma(2),
        "affine": lambda t: t.affine(1.25, -2.0),
        "acosh": lambda t: (t + 1.2).acosh(),
        "atan2": lambda t: t.atan2(t + 1.0),
        "hypot": lambda t: t.hypot(t + 1.0),
        "elu": lambda t: (-t).elu(0.7),
        "leaky_relu": lambda t: (-t).leaky_relu(0.2),
        "powf": lambda t: t**2.7,
        "powi_scalar": lambda t: t.powi_scalar(3),
        "powi": lambda t: t.powi(-2),
        "pow": lambda t: t ** (t + 1.0),
        "log_softmax": lambda t: t.log_softmax(-1),
        "log_sum_exp": lambda t: t.log_sum_exp(-1, keepdim=True).broadcast_to(t.shape),
        "masked_softmax": lambda t: t.masked_softmax(Tensor([1, 0, 1], dtype="uint8")),
        "cumsum": lambda t: t.cumsum(0),
        "flip": lambda t: t.flip([0, 1]),
    }
)


@pytest.mark.parametrize("op", sorted(SMOOTH))
def test_unary_gradcheck(op):
    x, u, v = map(view, data())
    assert x.supports_backward(op)
    f = SMOOTH[op]
    check_vjp(f, x, u, v)
    check_vjp(grad(lambda t: (f(t) * v).sum()), x, u, v)
    leaf = x.require_grad()
    with no_grad():
        assert not f(leaf).requires_grad
    f(leaf).backward(v)
    np.testing.assert_allclose(leaf.grad.numpy(), vjp(f, x)[1](v).numpy(), rtol=1e-12)


def test_piecewise_and_power_boundaries():
    x = Tensor([-2.0, 0.0, 3.0])
    for f, expected in [
        (lambda t: t.abs(), [-1, 0, 1]),
        (lambda t: t.leaky_relu(0.2), [0.2, 0.2, 1.0]),
        (lambda t: t.elu(0.5), [0.5 * np.exp(-2), 0.5, 1.0]),
        (lambda t: t**0, [0, 0, 0]),
        (lambda t: t.powi_scalar(0), [0, 0, 0]),
        (lambda t: t**3, [12, 0, 27]),
        (lambda t: t.powi(Tensor([3, 0, -2], dtype="int64")), [12, 0, -2 / 27]),
    ]:
        np.testing.assert_allclose(grad(lambda t, f=f: f(t).sum())(x).numpy(), expected)
    assert grad(grad(lambda t: t**3))(Tensor(2.0)).item() == 12
    b = Tensor([[0.0], [2.0]])
    e = Tensor([1.0, 2.0, 3.0])
    db, de = grad(lambda a, p: (a**p).sum(), (0, 1))(b, e)
    np.testing.assert_allclose(db.numpy(), [[1], [17]])
    np.testing.assert_allclose(de.numpy(), np.array([2, 4, 8]) * np.log(2))


def test_masked_probability_boundaries():
    mask = Tensor([[0, 0, 0], [1, 0, 1]], dtype="uint8")
    t = Tensor([[1.0, 2.0, 3.0], [4.0, -2.0, 4.0]]).require_grad()
    t.masked_softmax(mask).backward(Tensor([[np.nan, np.inf, 0.0], [1.0, np.nan, 3.0]]))
    np.testing.assert_array_equal(t.grad.numpy(), [[0.0, 0.0, 0.0], [-0.5, 0.0, 0.5]])
    dx = grad(lambda x: x.log_softmax().sum())(Tensor([1000.0, -1000.0]))
    np.testing.assert_array_equal(dx.numpy(), [-1.0, 1.0])


def test_join_split_repeat_and_embedding():
    x = Tensor([1.0, 2.0, 3.0]).require_grad()
    a, b, c = Tensor.cat([x, x, x], 0).split_with_sizes([3, 0, 6])
    assert b.shape == (0,)
    Tensor.stack([a, c[:3], c[3:]], 1).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [3.0, 3.0, 3.0])
    for f in [
        lambda t: Tensor.cat(t.chunk(2), 0),
        lambda t: Tensor.cat(t.split(2), 0),
        lambda t: Tensor.cat(list(t.iter_dim()), 0),
        lambda t: t.roll_dims([1, 1], [0, 1]).roll(-1, 0),
    ]:
        z = Tensor.ones((3, 2))
        np.testing.assert_array_equal(
            grad(lambda t, f=f: f(t).sum())(z).numpy(), np.ones(z.shape)
        )
    for f in [
        lambda t: t.repeat([2]),
        lambda t: t.repeat_dim(0, 2),
        lambda t: t.repeat_interleave(2),
    ]:
        np.testing.assert_array_equal(
            grad(lambda t, f=f: f(t).sum())(x).numpy(), [2.0, 2.0, 2.0]
        )
    np.testing.assert_array_equal(
        grad(lambda t: t.repeat_interleave([1, 0, 2]).sum())(x).numpy(), [1.0, 0.0, 2.0]
    )
    ids = Tensor([2, 0, 2], dtype="int64")
    for f in [lambda t: t.take(ids), lambda t: t.embedding(ids)]:
        z = Tensor.ones((3, 2))
        np.testing.assert_array_equal(
            grad(lambda t, f=f: f(t).sum())(z).numpy(), [[1, 1], [0, 0], [2, 2]]
        )


def test_diagonal_triangles_and_fill():
    x = Tensor.ones((3, 3))
    for f, expected in [
        (lambda t: t.trace(), np.eye(3)),
        (lambda t: t.diag().sum(), np.eye(3)),
        (lambda t: t.trace(7), np.zeros((3, 3))),
        (lambda t: t.triu().sum(), np.triu(np.ones((3, 3)))),
        (lambda t: t.tril().sum(), np.tril(np.ones((3, 3)))),
    ]:
        np.testing.assert_array_equal(grad(f)(x).numpy(), expected)
    np.testing.assert_array_equal(
        grad(lambda t: t.diag(-1).sum())(Tensor.ones((2,))).numpy(), [1, 1]
    )
    mask = Tensor([1, 0, 0], dtype="uint8")
    np.testing.assert_array_equal(
        grad(lambda t: t.mask_fill(mask, 2.0).sum())(x).numpy(),
        np.tile([0, 1, 1], (3, 1)),
    )


def reference_case():
    a, _, v = data()
    x, seed = view(a), view(v)

    def f(t):
        return (t.sin() * t.sigmoid() + t**3).log_softmax(-1)

    y, pb = vjp(f, x)
    g = pb(seed)
    leaf = x.require_grad()
    f(leaf).backward(seed)
    np.testing.assert_allclose(leaf.grad.numpy(), g.numpy())
    np.testing.assert_allclose(
        grad(lambda t: (f(t) * seed).sum())(x).numpy(), g.numpy()
    )
    return a, v, y.numpy(), g.numpy()


def test_torch_reference():
    torch = pytest.importorskip("torch")
    a, v, y, g = reference_case()
    x = torch.tensor(a, requires_grad=True)
    seed = torch.tensor(v)
    f = lambda t: (t.sin() * t.sigmoid() + t**3).log_softmax(-1)
    out = f(x)
    out.backward(seed)
    np.testing.assert_allclose(y, out.detach().numpy(), rtol=1e-12)
    np.testing.assert_allclose(g, x.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(
        g,
        torch.func.grad(lambda t: (f(t) * seed).sum())(x).detach().numpy(),
        atol=1e-12,
    )


def test_jax_reference():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    a, v, y, g = reference_case()
    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        f = lambda t: jax.nn.log_softmax(jnp.sin(t) * jax.nn.sigmoid(t) + t**3, axis=-1)
        out, pb = jax.vjp(f, jnp.asarray(a))
        np.testing.assert_allclose(y, out, rtol=1e-12)
        np.testing.assert_allclose(g, pb(jnp.asarray(v))[0], atol=1e-12)
        np.testing.assert_allclose(
            g, jax.grad(lambda t: jnp.sum(f(t) * v))(a), atol=1e-12
        )


def test_contractions_broadcast_and_diagonal():
    x = Tensor.from_numpy(
        np.arange(12, dtype="float64").reshape(2, 2, 3)
    ).require_grad()
    y = Tensor.ones((1, 3, 4), dtype="float64").require_grad()
    z = Tensor.einsum("...ij,...jk->...ik", [x, y])
    z.sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), np.full(x.shape, 4.0))
    expected = np.arange(12).reshape(4, 3).sum(0)[None, :, None]
    np.testing.assert_array_equal(y.grad.numpy(), np.broadcast_to(expected, y.shape))
    diag = grad(lambda t: Tensor.einsum("iij->", [t]))(x)
    np.testing.assert_array_equal(diag.numpy(), np.eye(2)[:, :, None].repeat(3, 2))
    product = grad(lambda t: t.tensordot(y.detach(), axes=([-1], [1])).sum())(x)
    np.testing.assert_array_equal(product.numpy(), np.full(x.shape, 4.0))


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_second_power_derivative_at_zero(n):
    x = Tensor(0.0)
    for f in (lambda t: t.powi(n), lambda t: t ** Tensor(float(n)), lambda t: t**n):
        assert grad(grad(f))(x).item() == (2 if n == 2 else 0)


def test_power_mixed_partial_at_zero_exponent():
    dx = grad(lambda x, n: x**n, 0)
    assert grad(dx, 1)(Tensor(2.0), Tensor(0.0)).item() == 0.5


@pytest.mark.parametrize("shape,dim", [((0, 2), 1), ((2, 0), 0), ((0, 3, 4), (1, 2))])
def test_empty_log_sum_exp_keeps_input_shape(shape, dim):
    x = Tensor.zeros(shape).require_grad()
    (x.log_sum_exp(dim).sum() + x.sum()).backward()
    assert x.grad.shape == shape
