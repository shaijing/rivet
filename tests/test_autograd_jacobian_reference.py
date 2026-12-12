"""Block Jacobian axis order, directional curvature, and framework comparisons."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, hessian, hvp, jacfwd, jacrev


def tensor(x):
    return Tensor.from_numpy(np.asarray(x, dtype=np.float64))


def values():
    rng = np.random.default_rng(1470)
    x = rng.uniform(-0.8, 0.8, (2, 3))
    y = rng.uniform(-0.7, 0.7, (3,))
    return x, y, rng.normal(size=x.shape), rng.normal(size=y.shape)


def mapping(x, y):
    return (x * y).sin().t(), x + y


def energy(x, y):
    return ((x * y).sin() + (x + y).square()).sum()


@pytest.mark.parametrize("chunk", [1, 2, 5, 32])
def test_block_shapes_and_differences(chunk):
    a, b, u, v = values()
    x, y = tensor(a.T).t(), tensor(b)
    for transform in (jacrev, jacfwd):
        blocks = transform(mapping, (0, 1), chunk_size=chunk)(x, y)
        for output_index, shape in enumerate(((3, 2), (2, 3))):
            dx, dy = blocks[output_index]
            assert dx.shape == shape + a.shape
            assert dy.shape == shape + b.shape
            actual = np.einsum("ijkl,kl->ij", dx.numpy(), u) + dy.numpy() @ v
            for step in (1e-5, 1e-6):
                positive = mapping(tensor(a + step * u), tensor(b + step * v))[
                    output_index
                ]
                negative = mapping(tensor(a - step * u), tensor(b - step * v))[
                    output_index
                ]
                expected = (positive.numpy() - negative.numpy()) / (2 * step)
                np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-9)


def test_hessian_blocks_are_symmetric_and_match_hvp_without_direction_grad():
    a, b, u, v = values()
    x, y = tensor(a), tensor(b)
    du, dv = tensor(u).require_grad(), tensor(v).require_grad()
    h = hessian(energy, (0, 1), chunk_size=2, max_bytes=648)(x, y)
    assert h[0][0].shape == (2, 3, 2, 3) and h[0][1].shape == (2, 3, 3)
    assert h[1][0].shape == (3, 2, 3) and h[1][1].shape == (3, 3)
    dense = np.block(
        [
            [
                q.numpy().reshape(first.size, second.size)
                for q, second in zip(row, (a, b), strict=True)
            ]
            for row, first in zip(h, (a, b), strict=True)
        ]
    )
    np.testing.assert_allclose(dense, dense.T, rtol=1e-13, atol=1e-14)
    action = hvp(energy, (x, y), (du, dv))
    assert du.grad is None and dv.grad is None
    flat = np.concatenate([d.numpy().ravel() for d in action])
    np.testing.assert_allclose(
        flat, dense @ np.concatenate([u.ravel(), v]), rtol=1e-13, atol=1e-14
    )
    df = grad(energy, (0, 1))
    for step in (1e-5, 1e-6):
        plus = df(tensor(a + step * u), tensor(b + step * v))
        minus = df(tensor(a - step * u), tensor(b - step * v))
        for a0, p, m in zip(action, plus, minus, strict=True):
            np.testing.assert_allclose(
                a0.numpy(), (p.numpy() - m.numpy()) / (2 * step), rtol=1e-7, atol=1e-9
            )


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_jacobian_and_hessian_frameworks(framework):
    a, b, u, v = values()
    x, y = tensor(a), tensor(b)
    if framework == "torch":
        torch = pytest.importorskip("torch")
        args = torch.tensor(a), torch.tensor(b)
        parameters = (0, 1)
        reference = torch.func.jacrev(mapping, argnums=parameters)(*args)
        second = torch.func.hessian(energy, argnums=parameters)(*args)
        _, action = torch.func.jvp(
            torch.func.grad(energy, argnums=parameters),
            args,
            (torch.tensor(u), torch.tensor(v)),
        )
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            args = jnp.asarray(a), jnp.asarray(b)

            def f(t, s):
                return jnp.sin(t * s).T, t + s

            def objective(t, s):
                return jnp.sum(jnp.sin(t * s) + (t + s) ** 2)

            reference = jax.jacfwd(f, argnums=(0, 1))(*args)
            second = jax.hessian(objective, argnums=(0, 1))(*args)
            _, action = jax.jvp(
                jax.grad(objective, argnums=(0, 1)),
                args,
                (jnp.asarray(u), jnp.asarray(v)),
            )
    for actual, expected in (
        (jacrev(mapping, (0, 1))(x, y), reference),
        (jacfwd(mapping, (0, 1))(x, y), reference),
        (hessian(energy, (0, 1))(x, y), second),
    ):
        for row, want in zip(actual, expected, strict=True):
            for block, ref in zip(row, want, strict=True):
                np.testing.assert_allclose(
                    block.numpy(), np.asarray(ref), rtol=1e-13, atol=1e-14
                )
    for actual, expected in zip(
        hvp(energy, (x, y), (tensor(u), tensor(v))), action, strict=True
    ):
        np.testing.assert_allclose(
            actual.numpy(), np.asarray(expected), rtol=1e-13, atol=1e-14
        )


@pytest.mark.parametrize(
    "fn",
    [
        lambda t: t.prod(),
        lambda t: t.std(),
        lambda t: t.norm(),
        lambda t: t.softmax(-1).square().sum(),
        lambda t: t[[0, 0, 1]].square().sum(),
        lambda t: (t**3.5).sum(),
    ],
)
def test_hessian_composition_and_hvp(fn):
    x = tensor([1.25, 2.75, 3.75])
    v = tensor([-0.5, 1.5, 2.0])
    h = hessian(fn)(x).numpy()
    for transform in (jacrev, jacfwd):
        np.testing.assert_allclose(
            transform(grad(fn))(x).numpy(), h, rtol=1e-12, atol=1e-14
        )
    np.testing.assert_allclose(
        hvp(fn, x, v).numpy(), h @ v.numpy(), rtol=1e-12, atol=1e-14
    )


@pytest.mark.parametrize(
    "objective",
    [Tensor.prod, Tensor.var, Tensor.std, Tensor.norm, lambda x: x.cumprod(0).sum()],
)
@pytest.mark.parametrize("outer", [jacrev, jacfwd])
def test_nested_forward_jacobian_keeps_outer_dependencies(objective, outer):
    x = tensor([1.25, 2.75, 3.75])
    actual = outer(jacfwd(objective, chunk_size=2), chunk_size=2)(x)
    reference = jacrev(grad(objective))(x)
    np.testing.assert_allclose(
        actual.numpy(), reference.numpy(), rtol=1e-12, atol=1e-14
    )
