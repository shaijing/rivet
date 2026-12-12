"""Use independent reference graphs to check first and mixed second derivatives."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad

SHAPES = {
    "selection": [(3, 4)],
    "layer_norm": [(2, 2, 3), (1, 3), (2, 1)],
    "rms_norm": [(2, 2, 3), (1, 3)],
    "conv2d": [(1, 2, 4, 6), (2, 2, 2, 2), (2,)],
    "conv_transpose2d": [(1, 2, 4, 6), (2, 2, 2, 2), (2,)],
    "pool": [(1, 2, 4, 6)],
}
ROWS = [2, 0, 2]
COLS = [[2, 2, 0], [1, 1, 0]]


def rivet_map(op, x, *params):
    if op == "selection":
        return (
            x[::-1, ::2],
            x.narrow(1, 1, 2),
            x.index_select(Tensor(ROWS, dtype="int64"), 0),
            x.gather(Tensor(COLS, dtype="int64"), 1),
        )
    if op in ("layer_norm", "rms_norm"):
        return (getattr(x, op)((2, 3), *params, eps=0.25),)
    if op == "pool":
        return x.avg_pool2d(2, 1), x.max_pool2d(2, 1)
    return (getattr(x, op)(*params, stride=2),)


def norm_reference(x, weight, *bias):
    axes = (-2, -1)
    if bias:
        x = x - x.mean(axis=axes, keepdims=True)
    y = x * ((x**2).mean(axis=axes, keepdims=True) + 0.25) ** -0.5
    return (y * weight + (bias[0] if bias else 0.0),)


def torch_map(op, x, *params):
    import torch

    if op == "selection":
        return (
            x.flip(0)[:, ::2],
            x[:, 1:3],
            x[ROWS],
            torch.gather(x, 1, torch.tensor(COLS)),
        )
    if op in ("layer_norm", "rms_norm"):
        return norm_reference(x, *params)
    f = torch.nn.functional
    if op == "pool":
        return f.avg_pool2d(x, 2, 1), f.max_pool2d(x, 2, 1)
    return (getattr(f, op)(x, *params, stride=2),)


def jax_map(op, x, *params):
    import jax.numpy as jnp
    from jax import lax

    if op == "selection":
        return (
            x[::-1, ::2],
            x[:, 1:3],
            x[jnp.asarray(ROWS)],
            jnp.take_along_axis(x[:2], jnp.asarray(COLS), axis=1),
        )
    if op in ("layer_norm", "rms_norm"):
        return norm_reference(x, *params)
    if op == "pool":
        # No ties in these inputs. The test checks overlapping windows.
        windows = jnp.stack(
            [x[..., i : i + 3, j : j + 5] for i in range(2) for j in range(2)]
        )
        return windows.mean(axis=0), windows.max(axis=0)
    w, b = params
    axes = ("NCHW", "OIHW", "NCHW")
    if op == "conv2d":
        y = lax.conv_general_dilated(x, w, (2, 2), "VALID", dimension_numbers=axes)
    else:
        y = lax.conv_transpose(
            x, w, (2, 2), "VALID", dimension_numbers=axes, transpose_kernel=True
        )
    return (y + b[None, :, None, None],)


def energy(transform, op, args):
    values = transform(op, *args)
    loss = (values[0] * values[0]).sum()
    for y in values[1:]:
        loss = loss + (y * y).sum()
    return loss


@pytest.mark.parametrize("op", sorted(SHAPES))
@pytest.mark.parametrize("framework", ["jax", "torch"])
def test_joint_gradient_and_hessian_vector(op, framework):
    rng = np.random.default_rng(149)
    args = tuple(rng.normal(size=s) for s in SHAPES[op])
    directions = tuple(rng.normal(size=s) for s in SHAPES[op])
    order = tuple(range(len(args)))
    xs = tuple(map(Tensor.from_numpy, args))
    ds = tuple(map(Tensor.from_numpy, directions))
    df = grad(lambda *p: energy(rivet_map, op, p), order)

    def projection(*p):
        terms = [(g * d).sum() for g, d in zip(df(*p), ds, strict=True)]
        return sum(terms[1:], terms[0])

    actual = df(*xs), grad(projection, order)(*xs)
    if framework == "torch":
        torch = pytest.importorskip("torch")
        tensors = tuple(torch.tensor(a, requires_grad=True) for a in args)
        loss = energy(torch_map, op, tensors)
        first = torch.autograd.grad(loss, tensors, create_graph=True)
        second = torch.autograd.grad(
            first, tensors, tuple(map(torch.tensor, directions))
        )
        expected = tuple(
            tuple(t.detach().numpy() for t in row) for row in (first, second)
        )
    else:
        jax = pytest.importorskip("jax")
        enable_x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with enable_x64():
            derivative = jax.grad(lambda *p: energy(jax_map, op, p), order)
            expected = jax.jvp(derivative, args, directions)
    for row, ref in zip(actual, expected, strict=True):
        for value, target in zip(row, ref, strict=True):
            np.testing.assert_allclose(value.numpy(), target, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("op", ["layer_norm", "rms_norm"])
@pytest.mark.parametrize(
    "dtype, eps, scale", [("float32", 1e-40, 1.0), ("float64", 1e-300, 1e100)]
)
def test_tiny_epsilon_at_origin(op, dtype, eps, scale):
    x = Tensor.zeros((2,), dtype=dtype)
    h = Tensor([1.0, -1.0], dtype=dtype)
    g = h * scale
    df = grad(lambda t: (getattr(t, op)(2, eps=eps) * g).sum())
    hv = grad(lambda t: (df(t) * h).sum())(x)
    np.testing.assert_array_equal(hv.numpy(), np.zeros(2))


@pytest.mark.parametrize("op", ["layer_norm", "rms_norm"])
def test_representable_mixed_gradient_with_inverse_above_float32_range(op):
    # eps is F64 in the Rust and Python APIs. Its inverse square root is
    # 1e50, while the derivative in the chosen direction still fits F32.
    x = Tensor.zeros((2,), dtype="float32")
    h = Tensor([1e-20, -1e-20], dtype="float32")
    df = grad(lambda t, g: (getattr(t, op)(2, eps=1e-100) * g).sum(), 0)
    first = df(x, h)
    hv, mixed = grad(lambda t, g: (df(t, g) * h).sum(), (0, 1))(x, h)
    np.testing.assert_allclose(first.numpy(), [1e30, -1e30], atol=0, rtol=2e-7)
    np.testing.assert_allclose(mixed.numpy(), [1e30, -1e30], atol=0, rtol=2e-7)
    np.testing.assert_array_equal(hv.numpy(), np.zeros(2))
