"""Fused matrix products, batch expansion and symmetric Gram updates."""

import numpy as np
import pytest

from rivet import Tensor, linalg
from rivet.autograd import grad, no_grad, vjp

WEIGHTS = {"alpha": 1.25, "beta": -0.75}
CASES = {
    "outer": (linalg.outer, [(3,), (2,)]),
    "tensor_outer": (Tensor.outer, [(3,), (2,)]),
    "addr": (lambda *a: linalg.addr(*a, **WEIGHTS), [(3, 2), (3,), (2,)]),
    "addmv": (lambda *a: linalg.addmv(*a, **WEIGHTS), [(3,), (3, 2), (2,)]),
    "addmm": (lambda *a: linalg.addmm(*a, **WEIGHTS), [(3, 2), (3, 4), (4, 2)]),
    "batch_mv": (linalg.batch_mv, [(2, 1, 3, 4), (1, 3, 4)]),
    "batch_addmv": (
        lambda *a: linalg.batch_addmv(*a, transpose=True, **WEIGHTS),
        [(2, 3, 3), (2, 1, 4, 3), (1, 3, 4)],
    ),
    "batched_addmm": (
        lambda *a: linalg.batched_addmm(*a, **WEIGHTS),
        [(2, 3, 3, 2), (2, 1, 3, 4), (1, 3, 4, 2)],
    ),
    "addbmm": (
        lambda *a: linalg.addbmm(*a, **WEIGHTS),
        [(3, 2), (2, 1, 3, 4), (1, 3, 4, 2)],
    ),
    "baddbmm": (
        lambda *a: linalg.baddbmm(*a, **WEIGHTS),
        [(2, 3, 2), (2, 3, 4), (4, 2)],
    ),
    "gram": (linalg.gram, [(3, 4)]),
    "gram_transpose": (lambda x: linalg.gram(x, transpose=True), [(3, 4)]),
    "gram_update": (
        lambda *a: linalg.gram_update(*a, **WEIGHTS),
        [(3, 3), (3, 4)],
    ),
    "gram_update_upper": (
        lambda *a: linalg.gram_update(*a, upper=True, transpose=True, **WEIGHTS),
        [(4, 4), (3, 4)],
    ),
}


def view(rng, shape):
    if len(shape) == 1:
        return Tensor.from_numpy(rng.normal(size=2 * shape[0]))[::2]
    return Tensor.from_numpy(rng.normal(size=(*shape[:-2], shape[-1], shape[-2]))).t()


@pytest.mark.parametrize("name", CASES)
def test_bilinear_first_and_second_directional_differences(name):
    op, shapes = CASES[name]
    rng = np.random.default_rng(301)
    inputs = [view(rng, shape) for shape in shapes]
    directions = [view(rng, shape) for shape in shapes]
    seed = view(rng, op(*inputs).shape)

    def loss(*xs):
        return (op(*xs) * seed).sum()

    positions = tuple(range(len(inputs)))
    first = grad(loss, positions)

    def projected(*xs):
        parts = [(dx * v).sum() for dx, v in zip(first(*xs), directions, strict=True)]
        return sum(parts[1:], parts[0])

    d1 = projected(*inputs).item()
    d2 = grad(projected, positions)(*inputs)
    for h in (1e-5, 1e-6):
        xp = [x + h * v for x, v in zip(inputs, directions, strict=True)]
        xm = [x - h * v for x, v in zip(inputs, directions, strict=True)]
        approx = (loss(*xp) - loss(*xm)).item() / (2 * h)
        np.testing.assert_allclose(d1, approx, rtol=1e-7, atol=1e-8)
        for actual, a, b in zip(d2, first(*xp), first(*xm), strict=True):
            np.testing.assert_allclose(
                actual.numpy(), ((a - b) / (2 * h)).numpy(), rtol=1e-7, atol=1e-8
            )


@pytest.mark.parametrize(
    "name",
    [
        "addr",
        "addmv",
        "addmm",
        "batch_addmv",
        "batched_addmm",
        "addbmm",
        "baddbmm",
        "gram_update",
    ],
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_zero_coefficients_exclude_values_and_nonfinite_seed(name, dtype):
    _, shapes = CASES[name]
    vals = [Tensor.full(shape, np.nan, dtype=dtype).require_grad() for shape in shapes]
    options = {"transpose": True} if name == "batch_addmv" else {}
    alpha = 1e-60 if dtype == "float32" else -0.0
    out = getattr(linalg, name)(*vals, alpha=alpha, beta=0, **options)
    assert out.requires_grad
    np.testing.assert_array_equal(out.detach().numpy(), np.zeros(out.shape))
    out.backward(Tensor.full(out.shape, np.inf, dtype=dtype))
    for x in vals:
        np.testing.assert_array_equal(x.grad.numpy(), np.zeros(x.shape))
    with no_grad():
        assert not getattr(linalg, name)(
            *vals, alpha=alpha, beta=0, **options
        ).requires_grad


@pytest.mark.parametrize("upper", [True, False])
def test_gram_update_uses_only_selected_triangle_and_nonsymmetric_seed(upper):
    c = np.array([[1.0, 5.0], [2.0, 3.0]])
    c[int(upper), int(not upper)] = np.nan
    a = np.array([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
    g = np.array([[2.0, -3.0], [5.0, 7.0]])
    x, seed = Tensor.from_numpy(a), Tensor.from_numpy(g)
    add = Tensor.from_numpy(c)
    out, pull = vjp(
        lambda t, b: linalg.gram_update(b, t, upper=upper, **WEIGHTS), x, add
    )
    assert np.all(np.isfinite(out.numpy()))
    dx, dc = pull(seed)
    expected = np.array([[2.0, 2.0], [0.0, 7.0]])
    np.testing.assert_array_equal(
        dc.numpy(), -0.75 * (expected if upper else expected.T)
    )
    np.testing.assert_array_equal(dx.numpy(), 1.25 * ((g + g.T) @ a))


@pytest.mark.parametrize("reduce", [False, True])
def test_batch_aliases_empty_axes_and_mixed_numpy_input(reduce):
    a = Tensor.ones((0, 2, 3), dtype="float64").require_grad()
    b = Tensor.ones((1, 3, 4), dtype=a.dtype).require_grad()
    c = Tensor.ones((2, 4) if reduce else (0, 2, 4), dtype=a.dtype).require_grad()
    fn = linalg.addbmm if reduce else linalg.baddbmm
    y = fn(c, a, b, **WEIGHTS)
    ref = linalg.batched_addmm(c, a, b, reduce=reduce, **WEIGHTS)
    np.testing.assert_array_equal(y.detach().numpy(), ref.detach().numpy())
    y.sum().backward()
    assert a.grad.shape == a.shape
    np.testing.assert_array_equal(b.grad.numpy(), np.zeros(b.shape))
    np.testing.assert_array_equal(c.grad.numpy(), np.full(c.shape, -0.75))
    a = np.arange(12.0).reshape(2, 2, 3)
    c = np.ones((2, 4) if reduce else (2, 2, 4))
    result = fn(c, a, b)
    b.zero_grad()
    result.sum().backward()
    expected = np.broadcast_to(a.sum(axis=(0, 1))[None, :, None], b.shape)
    np.testing.assert_array_equal(b.grad.numpy(), expected)
    pure = fn(c, a, b.detach().numpy())
    assert isinstance(pure, np.ndarray) and not pure.flags.writeable


def test_shared_parameter_and_noncontiguous_seed_projection():
    x = Tensor.from_numpy(np.array([[1.0, -2.0], [3.0, -4.0]])).t()
    g = Tensor.from_numpy(np.array([[0.5, 2.0], [-3.0, 1.5]])).t()

    def f(t):
        return linalg.addmm(t, t, t, **WEIGHTS)

    _, pb = vjp(f, x)
    expected = (
        1.25 * (g.numpy() @ x.numpy().T + x.numpy().T @ g.numpy()) - 0.75 * g.numpy()
    )
    np.testing.assert_array_equal(pb(g).numpy(), expected)
    dg = grad(lambda s: vjp(f, x)[1](s).sum())(g)
    ones = np.ones((2, 2))
    np.testing.assert_array_equal(
        dg.numpy(), 1.25 * (x.numpy() @ ones + ones @ x.numpy()) - 0.75
    )


def reference_case():
    rng = np.random.default_rng(411)
    arrays = [rng.normal(size=s) for s in ((2, 2), (2, 1, 2, 3), (1, 3, 3, 2))]
    args = [Tensor.from_numpy(a) for a in arrays]

    def energy(c, a, b):
        m = linalg.addbmm(c, a, b, **WEIGHTS)
        return linalg.gram(m).sum()

    vals = grad(energy, (0, 1, 2))(*args)
    dx = grad(lambda c, a, b: grad(energy, 1)(c, a, b).sum(), 2)(*args)
    return arrays, [v.numpy() for v in (*vals, dx)]


def test_torch_batch_reference():
    torch = pytest.importorskip("torch")
    arrays, actual = reference_case()
    c, a, b = (torch.tensor(x, requires_grad=True) for x in arrays)
    m = torch.addbmm(
        c,
        a.expand(2, 3, 2, 3).reshape(-1, 2, 3),
        b.expand(2, 3, 3, 2).reshape(-1, 3, 2),
        **WEIGHTS,
    )
    ds = torch.autograd.grad((m @ m.T).sum(), (c, a, b), create_graph=True)
    mixed = torch.autograd.grad(ds[1].sum(), b)[0]
    for value, reference in zip(actual, (*ds, mixed), strict=True):
        np.testing.assert_allclose(
            value, reference.detach().numpy(), rtol=1e-12, atol=1e-12
        )


def test_jax_batch_reference():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def energy(c, a, b):
        m = -0.75 * c + 1.25 * jnp.sum(a @ b, axis=(0, 1))
        return jnp.sum(m @ m.T)

    arrays, actual = reference_case()
    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        ds = jax.grad(energy, (0, 1, 2))(*arrays)
        mixed = jax.grad(lambda c, a, b: jax.grad(energy, 1)(c, a, b).sum(), 2)(*arrays)
        for value, reference in zip(actual, (*ds, mixed), strict=True):
            np.testing.assert_allclose(value, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("dtype", "power"), [("float32", 38), ("float64", 308)])
def test_extreme_coefficients_preserve_representable_gradients(dtype, power):
    small = Tensor([[10.0**-power]], dtype=dtype)
    large = Tensor([[10.0**power]], dtype=dtype)
    zero = small.zeros_like()
    for operand, alpha in ((small, 10.0**power), (large, 10.0**-power)):

        def f(x, operand=operand, alpha=alpha):
            return linalg.addmm(zero, x, operand, alpha=alpha, beta=0)

        _, pb = vjp(f, zero)
        result = pb(operand).numpy()[0, 0]
        expected = operand.numpy()[0, 0]
        assert result > 0.0 and np.isfinite(result)
        np.testing.assert_allclose(
            result, expected, rtol=3e-7 if dtype == "float32" else 1e-14, atol=0
        )

    maximum = float(np.finfo(dtype).max)
    seed = Tensor([[maximum]], dtype=dtype)
    _, pull = vjp(linalg.gram, small)
    result = pull(seed).numpy()[0, 0]
    expected = 2 * (maximum * float(small.numpy()[0, 0]))
    np.testing.assert_allclose(
        result, expected, rtol=3e-7 if dtype == "float32" else 1e-14, atol=0
    )
