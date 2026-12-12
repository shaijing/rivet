"""Product, prefix product, and moment gradients, including singular groups."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, vjp


def tensor(a):
    return Tensor.from_numpy(np.asarray(a, dtype=np.float64))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_products_with_zeros_and_aliases(dtype):
    x = Tensor(
        [[2.0, 3.0, 4.0], [0.0, -2.0, 3.0], [-0.0, 0.0, 5.0]], dtype=dtype
    ).require_grad()
    x.prod(-1, keepdim=True).backward(Tensor([[1.0], [2.0], [3.0]], dtype=dtype))
    np.testing.assert_array_equal(x.grad.numpy(), [[12, 8, 6], [-12, 0, 0], [0, 0, 0]])
    old = x.grad
    dx = grad(lambda t: (t.prod(1) + t.prod(1)).sum())(x)
    np.testing.assert_array_equal(dx.numpy(), [[24, 16, 12], [-12, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(x.grad.numpy(), old.numpy())
    # The first derivative vanishes at two zeros but the mixed partial does not.
    g = grad(lambda z: z.prod())
    np.testing.assert_array_equal(
        grad(lambda z: g(z).sum())(x.detach()[2]).numpy(), [5, 5, 0]
    )


def test_prefix_products_do_not_divide_by_zeros():
    x = tensor([[2.0, 0.0, 3.0, 0.0], [1.0, 2.0, 3.0, 4.0]])
    seed = tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 0.0, -1.0, 2.0]])
    _, pull = vjp(lambda t: t.t().cumprod(0), x)
    np.testing.assert_array_equal(
        pull(seed.t()).numpy(), [[1, 22, 0, 0], [43, 21, 14, 12]]
    )
    np.testing.assert_array_equal(
        pull((-seed).t()).numpy(), [[-1, -22, 0, 0], [-43, -21, -14, -12]]
    )


@pytest.mark.parametrize(
    ("op", "indices", "expected"),
    [
        ("cummax", [0, 0, 2, 2, 4, 4], [3, 0, 7, 0, 11, 0]),
        ("cummin", [0, 0, 0, 3, 4, 4], [6, 0, 0, 4, 11, 0]),
    ],
)
def test_prefix_extrema_follow_first_tie_and_nan(op, indices, expected):
    x = tensor([2.0, 2.0, 3.0, 1.0, np.nan, np.nan]).require_grad()
    values, ids = getattr(x, op)(0)
    assert not ids.requires_grad
    np.testing.assert_array_equal(ids.numpy(), indices)
    seed = tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    values.backward(seed)
    np.testing.assert_array_equal(x.grad.numpy(), expected)

    def projection(s):
        return (vjp(lambda t: getattr(t, op)(0)[0], x.detach())[1](s) * seed).sum()

    np.testing.assert_array_equal(grad(projection)(seed).numpy(), seed.numpy()[indices])


@pytest.mark.parametrize("op", ["var", "std"])
@pytest.mark.parametrize("correction", [0, 1, 2])
def test_joint_statistics(op, correction):
    data = np.arange(24.0).reshape(2, 3, 4)
    x = tensor(data).t().require_grad()
    value, mean = getattr(x, op + "_mean")((0, -1), keepdim=True, correction=correction)
    seed = tensor([[[2.0], [3.0], [4.0], [5.0]]])
    ((value * seed) + (mean * 2.0)).sum().backward()
    a = data.swapaxes(-2, -1)
    centered = a - a.mean(axis=(0, 2), keepdims=True)
    expected = 2 * centered / (6 - correction)
    if op == "std":
        expected /= 2 * a.std(axis=(0, 2), ddof=correction, keepdims=True)
    np.testing.assert_allclose(
        x.grad.numpy(), expected * seed.numpy() + 2 / 6, rtol=1e-14, atol=1e-15
    )
    np.testing.assert_allclose(
        value.detach().numpy(),
        getattr(a, op)(axis=(0, 2), ddof=correction, keepdims=True),
        rtol=1e-14,
    )


def test_statistics_degenerate_and_empty_groups():
    x = tensor([3.0, 3.0, 3.0])
    for op in ("var", "std"):
        first = grad(lambda t, op=op: getattr(t, op)())
        np.testing.assert_array_equal(first(x).numpy(), np.zeros(3))
    v = tensor([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(
        grad(lambda t: grad(Tensor.var)(t).dot(v))(x).numpy(), [-1, 0, 1]
    )
    np.testing.assert_array_equal(
        grad(lambda t: grad(Tensor.std)(t).dot(v))(x).numpy(), np.zeros(3)
    )
    empty = Tensor.zeros((2, 0, 3), dtype="float64").require_grad()
    assert empty.prod(1).sum().detach().item() == 6
    (empty.prod(1).sum() + empty.cumprod(1).sum() + empty.std(2).sum()).backward()
    assert empty.grad.shape == empty.shape
    with pytest.raises(RuntimeError, match="empty reduction"):
        empty.var(1)
    with pytest.raises(RuntimeError, match="requires at least 4 elements"):
        x.require_grad().std(correction=3)
    s = tensor(4.0)
    assert grad(Tensor.prod)(s).item() == 1
    assert grad(lambda t: t.var(correction=0))(s).item() == 0


def problem(op):
    x = np.array([[0.1, -0.4, 0.9, 0.7], [0.3, 0.0, 0.0, -2.1]])
    direction = np.array([[0.4, 0.8, -0.6, 0.3], [-1.0, 1.2, 0.7, -0.4]])
    seed = np.array([1.1, -0.8]) if op != "cumprod" else direction + 0.25
    return x, direction, seed


@pytest.mark.parametrize("op", ["prod", "cumprod", "var", "std"])
def test_joint_outer_history_and_finite_differences(op):
    data, direction, seeds = problem(op)
    x, v, g = map(tensor, (data, direction, seeds))

    def f(t):
        return getattr(t, op)(1)

    def project(t, s):
        return (vjp(f, t)[1](s) * v).sum()

    dx, dg = grad(project, (0, 1))(x, g)
    np.testing.assert_array_equal(dx.numpy(), grad(project, 0)(x, g).numpy())
    np.testing.assert_array_equal(dg.numpy(), grad(project, 1)(x, g).numpy())
    for step in (1e-5, 1e-6):
        a, b = x + v * step, x - v * step
        jv = (f(a) - f(b)) / (2 * step)
        hv = (vjp(f, a)[1](g) - vjp(f, b)[1](g)) / (2 * step)
        np.testing.assert_allclose(dg.numpy(), jv.numpy(), atol=1e-9, rtol=1e-7)
        np.testing.assert_allclose(dx.numpy(), hv.numpy(), atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize("op", ["prod", "cumprod", "var", "std"])
@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_reference_first_and_second(framework, op):
    data, direction, seeds = problem(op)
    x, v, g = map(tensor, (data, direction, seeds))
    first = grad(lambda t: (getattr(t, op)(1) * g).sum())
    second = grad(lambda t: (first(t) * v).sum())
    if framework == "torch":
        torch = pytest.importorskip("torch")
        t = torch.tensor(data, requires_grad=True)
        loss = (getattr(t, op)(1) * torch.tensor(seeds)).sum()
        dx = torch.autograd.grad(loss, t, create_graph=True)[0]
        hv = torch.autograd.grad((dx * torch.tensor(direction)).sum(), t)[0]
        expected = dx.detach().numpy(), hv.numpy()
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            opts = {"ddof": 1} if op in ("var", "std") else {}

            def energy(t):
                return (getattr(jnp, op)(t, axis=1, **opts) * seeds).sum()

            t = jnp.asarray(data)
            d = jax.grad(energy)
            expected = d(t), jax.grad(lambda z: (d(z) * direction).sum())(t)
    for actual, ref in zip((first(x), second(x)), expected, strict=True):
        np.testing.assert_allclose(actual.numpy(), ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("op", ["var", "std"])
def test_statistics_near_large_common_offset(op):
    x = tensor([1e15, 1e15 + 0.125, 1e15 + 0.5])
    shifted = tensor([0.0, 0.125, 0.5])
    derivative = grad(getattr(Tensor, op))
    np.testing.assert_allclose(
        derivative(x).numpy(), derivative(shifted).numpy(), rtol=1e-14
    )


def test_zero_free_exclusive_products_with_nan():
    x = tensor([2.0, np.nan, 3.0])
    np.testing.assert_array_equal(grad(Tensor.prod)(x).numpy(), [np.nan, 6.0, np.nan])
    for op in [Tensor.var, Tensor.std]:
        assert np.isnan(grad(op)(x).numpy()).all()
        assert np.isnan(grad(op)(tensor([1.0, np.inf])).numpy()).all()


def test_product_intermediate_range_and_zero_count():
    x = tensor(
        [
            [1e300, 1e300, 0.0, 0.0],
            [1e300, 1e300, 1e-300, 0.0],
            [1e300, 1e300, 1e-300, 1e-300],
        ]
    )
    expected = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1e300],
        [1e-300, 1e-300, 1e300, 1e300],
    ]
    reverse = grad(lambda t: t.prod(1).sum())(x)
    np.testing.assert_allclose(reverse.numpy(), expected, rtol=2e-15, atol=0)
    # Only the final prefix has a nonzero seed, just like a full reduction.
    seeds = tensor([[0.0, 0.0, 0.0, 1.0]] * 3)
    scan = vjp(lambda t: t.cumprod(1), x)[1](seeds)
    np.testing.assert_allclose(scan.numpy(), expected, rtol=2e-15, atol=0)


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e300])
def test_scaled_moments_and_constant_hessian_direction(scale):
    x = tensor([scale, -scale])
    h = tensor([1e308, 1e308])
    assert x.std(correction=0).item() == scale
    assert x.std_mean(correction=0)[0].item() == scale
    for op in ("var", "std"):
        first = grad(lambda t, op=op: getattr(t, op)(correction=0))
        np.testing.assert_array_equal(
            grad(lambda t, first=first: first(t).dot(h))(x).numpy(), [0.0, 0.0]
        )
    np.testing.assert_array_equal(
        grad(lambda t: t.std(correction=0))(x).numpy(), [0.5, -0.5]
    )
