"""Global and axis norms, unit-vector projections and cosine losses."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor, linalg
from rivet.autograd import grad, no_grad, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_scalar_global_norm_and_empty_reductions(dtype):
    for op in (Tensor.norm, linalg.norm, Tensor.norm_l1, linalg.norm_l1):
        for value, slope in ((0.0, 0.0), (-0.0, 0.0), (-2.0, -1.0), (1.0, 1.0)):
            x = Tensor(value, dtype=dtype)
            assert grad(op)(x).item() == slope
            assert grad(grad(op))(x).item() == 0
    for shape in ((0, 3), (2, 0)):
        x = Tensor.zeros(shape, dtype=dtype).require_grad()
        y = Tensor.ones((1, shape[-1]), dtype=dtype).require_grad()
        out = x.cosine_similarity(y)
        out.sum().backward()
        assert x.grad.shape == shape
        np.testing.assert_array_equal(y.grad.numpy(), np.zeros(y.shape))
        for op in (
            Tensor.norm,
            Tensor.norm_l1,
            lambda t: t.vector_norm(keepdim=True),
            Tensor.normalize,
        ):
            assert grad(lambda t, op=op: op(t).sum())(x).shape == shape


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize(
    ("p", "expected"),
    [
        (0.0, [0.0, 0.0, 0.0]),
        (0.5, [2.0, -2.0, 0.0]),
        (1.0, [1.0, -1.0, 0.0]),
        (2.0, [2**-0.5, -(2**-0.5), 0.0]),
        (np.inf, [0.5, -0.5, 0.0]),
    ],
)
def test_zero_components_ties_and_count(dtype, keep, p, expected):
    x = Tensor([[2.0, -2.0, -0.0], [0.0, -0.0, 0.0]], dtype=dtype).t()
    g = Tensor([2.0, -3.0], dtype=dtype)
    if keep:
        g = g.unsqueeze(0)
    _, pb = vjp(lambda t: t.vector_norm(-2, p, keep), x)
    np.testing.assert_allclose(
        pb(g).numpy(),
        np.stack([2 * np.array(expected), np.zeros(3)], axis=1),
        rtol=1e-7,
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_normalize_and_cosine_epsilon_at_and_below_threshold(dtype):
    x = Tensor([[0.0, 0.0], [0.25, 0.0], [0.5, 0.0]], dtype=dtype)
    axis = Tensor([1.0, 0.0], dtype=dtype)
    g = Tensor([[1.0, 2.0]] * 3, dtype=dtype)
    _, pb = vjp(lambda t: t.normalize(eps=0.5), x)
    np.testing.assert_array_equal(pb(g).numpy(), [[2, 4], [2, 4], [0, 4]])
    dx = grad(lambda t: t.cosine_similarity(axis, eps=0.5).sum())(x)
    np.testing.assert_array_equal(dx.numpy(), [[2, 0], [2, 0], [0, 0]])
    dx = grad(lambda t: t.normalize(eps=0).sum())(x)
    np.testing.assert_array_equal(dx.numpy(), [[0, 0], [0, 4], [0, 2]])
    with pytest.raises(ValueError):
        grad(lambda t: t.normalize(p=0).sum())(x)
    with pytest.raises(ValueError):
        grad(lambda t: t.vector_norm(p=-1).sum())(x)
    with pytest.raises(ValueError):
        grad(lambda t: t.cosine_similarity(axis, eps=np.inf).sum())(x)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_norm_extreme_scale_and_nonfinite_inputs(dtype):
    maximum = float(np.finfo(dtype).max)
    tiny = float(np.finfo(dtype).smallest_subnormal)
    for v in (maximum, tiny):
        x = Tensor([v, v, -v, -v], dtype=dtype)
        seed = Tensor([v, -v, v, -v], dtype=dtype)
        np.testing.assert_array_equal(
            grad(Tensor.norm)(x).numpy(), [0.5, 0.5, -0.5, -0.5]
        )
        _, pb = vjp(lambda t: t.normalize(eps=0), x)
        np.testing.assert_array_equal(pb(seed).numpy(), [0.5, -0.5, 0.5, -0.5])
    # The ratio first / second rounds to zero before applying the cotangent.
    x = Tensor([tiny, -maximum], dtype=dtype)
    _, pb = vjp(Tensor.norm, x)
    np.testing.assert_array_equal(
        pb(Tensor(maximum, dtype=dtype)).numpy(), [tiny, -maximum]
    )
    x = Tensor([[np.inf, -np.inf, 2.0], [0.0, np.nan, 1.0]], dtype=dtype)
    expected = [[np.nan, np.nan, 0.0], [np.nan] * 3]
    np.testing.assert_array_equal(
        grad(lambda t: t.vector_norm().sum())(x).numpy(), expected
    )
    expected = [[0.5, -0.5, 0.0], [np.nan] * 3]
    np.testing.assert_array_equal(
        grad(lambda t: t.vector_norm(p=np.inf).sum())(x).numpy(), expected
    )


@pytest.mark.parametrize("p", [0.5, 1.0, 1.5, 2.0, 3.5, np.inf])
@pytest.mark.parametrize("normalize", [True, False])
def test_mixed_partials_and_hessian_vector_on_strided_views(p, normalize):
    rng = np.random.default_rng(812)
    x = Tensor.from_numpy(rng.uniform(0.25, 1.5, (4, 2, 3))).transpose(0, 2)
    u = Tensor.from_numpy(rng.normal(size=(4, 2, 3))).transpose(0, 2)
    if normalize:
        op = lambda t: t.normalize(-2, p)
        s = Tensor.from_numpy(rng.normal(size=(4, 2, 3))).transpose(0, 2)
    else:
        op = lambda t: t.vector_norm(-2, p, keepdim=True)
        s = Tensor.from_numpy(rng.normal(size=(4, 1, 3))).transpose(0, 2)

    def pull(t, g):
        return vjp(op, t)[1](g)

    dg, dx = grad(lambda t, g: (pull(t, g) * u).sum(), argnums=(1, 0))(x, s)
    for h in (1e-5, 1e-6):
        xp, xm = x + h * u, x - h * u
        hv = (pull(xp, s) - pull(xm, s)) / (2 * h)
        jv = (op(xp) - op(xm)) / (2 * h)
        np.testing.assert_allclose(dx.numpy(), hv.numpy(), rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(dg.numpy(), jv.numpy(), rtol=1e-6, atol=1e-8)


def data():
    x = np.array([[0.1, -0.5, 0.8], [2.0, -3.0, -0.4]])
    y = np.array([0.2, -0.8, 0.7])
    return x, y


def loss(x, y):
    return (1 - x.cosine_similarity(y)).sum() + 0.25 * x.vector_norm(p=1.5).sum()


def response():
    x, y = (Tensor.from_numpy(a) for a in data())
    dx, dy = grad(loss, argnums=(0, 1))(x, y)
    mixed = grad(lambda a, b: grad(loss, 0)(a, b).sum(), 1)(x, y)
    return dx.numpy(), dy.numpy(), mixed.numpy()


def test_broadcast_loss_torch():
    torch = pytest.importorskip("torch")
    x, y = (torch.tensor(a, requires_grad=True) for a in data())
    energy = (1 - torch.cosine_similarity(x, y, dim=-1)).sum()
    energy = energy + 0.25 * torch.linalg.vector_norm(x, ord=1.5, dim=-1).sum()
    dx, dy = torch.autograd.grad(energy, (x, y), create_graph=True)
    (mixed,) = torch.autograd.grad(dx.sum(), y)
    for actual, reference in zip(response(), (dx, dy, mixed), strict=True):
        np.testing.assert_allclose(
            actual, reference.detach().numpy(), rtol=1e-13, atol=1e-14
        )


def test_broadcast_loss_jax():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def energy(x, y):
        a = x / jnp.linalg.norm(x, axis=-1, keepdims=True)
        b = y / jnp.linalg.norm(y)
        return jnp.sum(1 - a @ b) + 0.25 * jnp.linalg.norm(x, ord=1.5, axis=-1).sum()

    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        x, y = data()
        dx, dy = jax.grad(energy, (0, 1))(x, y)
        mixed = jax.grad(lambda a, b: jax.grad(energy)(a, b).sum(), 1)(x, y)
        for actual, reference in zip(response(), (dx, dy, mixed), strict=True):
            np.testing.assert_allclose(actual, reference, rtol=1e-13, atol=1e-14)


def test_shared_inputs_lifecycle_and_concurrent_pullbacks():
    x = Tensor([[3.0, 4.0]], dtype="float64").require_grad()
    x.cosine_similarity(x).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [[0, 0]])
    old = x.grad
    with no_grad():
        assert not x.normalize().requires_grad
        assert not x.vector_norm().requires_grad
    _, pb = vjp(lambda t: t.normalize().square() + t.normalize(), x)
    g = Tensor([[4.0, -3.0]], dtype=x.dtype)
    expected = pb(g).numpy()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(pb, [g] * 16):
            np.testing.assert_array_equal(result.numpy(), expected)
    np.testing.assert_array_equal(old.numpy(), x.grad.numpy())


def test_finite_large_p_and_extreme_component_ratios():
    dtype = "float64"
    maxval = float(np.finfo(dtype).max)
    tiny = float(np.finfo(dtype).smallest_subnormal)
    tied = Tensor([1.0, -1.0], dtype=dtype)
    np.testing.assert_array_equal(
        grad(lambda t: t.vector_norm(p=1e20))(tied).numpy(), [0.5, -0.5]
    )
    x = Tensor([maxval, 1.0], dtype=dtype)
    _, pb = vjp(lambda t: t.vector_norm(p=3.0), x)
    np.testing.assert_array_equal(
        pb(Tensor(maxval, dtype=dtype)).numpy(), [maxval, 1 / maxval]
    )
    x = Tensor([maxval, tiny], dtype=dtype)
    _, pb = vjp(lambda t: t.vector_norm(p=0.5), x)
    expected = np.sqrt(maxval) * np.sqrt(tiny)
    np.testing.assert_allclose(
        pb(Tensor(tiny, dtype=dtype)).numpy(), [tiny, expected], rtol=3e-15, atol=0
    )

    x = Tensor([0.0, 1.0], dtype=dtype)
    y = Tensor([tiny, maxval], dtype=dtype)
    _, pb = vjp(lambda t: t.cosine_similarity(y), x)
    np.testing.assert_array_equal(pb(Tensor(maxval, dtype=dtype)).numpy(), [tiny, 0.0])


def test_threshold_mixed_gradient_and_contrastive_update():
    x = Tensor([0.0, 0.2], dtype="float64")
    y = Tensor([0.1, 0.0], dtype="float64")
    dx = grad(lambda a, b: a.cosine_similarity(b, eps=0.5), 0)
    dxx, dxy = grad(lambda a, b: dx(a, b).sum(), (0, 1))(x, y)
    np.testing.assert_array_equal(dxx.numpy(), [0.0, 0.0])
    np.testing.assert_array_equal(dxy.numpy(), [4.0, 4.0])
    _, pb = vjp(lambda t: t.cosine_similarity(y, eps=0.5), x)
    np.testing.assert_allclose(pb(Tensor(1.0, dtype=x.dtype)).numpy(), [0.4, 0.0])

    features = Tensor([[1.0, 2.0], [-1.0, 1.0]], dtype="float64")
    positives = Tensor([[1.0, 0.0], [0.0, 1.0]], dtype=features.dtype)

    def contrastive(t):
        z = t.normalize()
        return (1 - z.cosine_similarity(positives)).mean()

    update = features - 0.1 * grad(contrastive)(features)
    assert contrastive(update).item() < contrastive(features).item()
