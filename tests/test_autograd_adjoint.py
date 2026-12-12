"""An outer derivative through a linear pullback must recover the forward map."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x[::-1, 1::2],
        lambda x: x.narrow(1, 1, 2),
        lambda x: x[:, :0],
        lambda x: x.index_select(Tensor([1, 0, 1], dtype="int64"), 0),
        lambda x: x.gather(Tensor([[1, 1], [0, 2]], dtype="int64"), 1),
        lambda x: x.diagonal(),
        lambda x: x.unfold(1, 2, 1),
    ],
)
def test_index_double_transpose(dtype, fn):
    x = Tensor.ones((3, 4), dtype=dtype)
    h = Tensor.from_numpy(np.arange(12, dtype=dtype).reshape(4, 3)).transpose(0, 1)
    seed = Tensor.ones(fn(x).shape[::-1], dtype=dtype).permute(
        tuple(reversed(range(len(fn(x).shape))))
    )

    def projected(g):
        _, pull = vjp(fn, x)
        return (pull(g) * h).sum()

    np.testing.assert_array_equal(grad(projected)(seed).numpy(), fn(h).numpy())
    df = grad(lambda z: fn(z).square().sum())
    result = grad(lambda z: (df(z) * h).sum())(x)
    np.testing.assert_array_equal(result.numpy(), df(h).numpy())


@pytest.mark.parametrize("center", [True, False])
def test_feature_hessian_all_arguments(center):
    rng = np.random.default_rng(114)
    args = [Tensor.from_numpy(rng.normal(size=s)) for s in [(2, 3, 4), (1, 3), (4, 1)]]
    args[0] = args[0].transpose(1, 2)
    if not center:
        args.pop()
    directions = [Tensor.from_numpy(rng.normal(size=t.shape)) for t in args]
    order = tuple(reversed(range(len(args))))

    def loss(x, w, *b):
        y = (
            x.layer_norm((4, 3), w, b[0], eps=0.2)
            if center
            else x.rms_norm((4, 3), w, eps=0.2)
        )
        return y.square().sum()

    df = grad(loss, order)

    def projected(*xs):
        terms = [(g * directions[i]).sum() for i, g in zip(order, df(*xs), strict=True)]
        return sum(terms[1:], terms[0])

    hv = grad(projected, order)(*args)
    for h in (1e-5, 1e-6):

        def shifted(step):
            return df(*(x + step * d for x, d in zip(args, directions, strict=True)))

        for actual, plus, minus in zip(hv, shifted(h), shifted(-h), strict=True):
            np.testing.assert_allclose(
                actual.numpy(), ((plus - minus) / (2 * h)).numpy(), rtol=1e-5, atol=1e-7
            )


@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("last", [True, False])
def test_convolution_cross_terms(transpose, last):
    rng = np.random.default_rng(98)
    x, w, b = (
        Tensor.from_numpy(rng.normal(size=s))
        for s in [(1, 2, 4, 5), (2, 1, 2, 2), (2,)]
    )
    if last:
        x = x.movedim(1, -1)
    opts = {
        "groups": 2,
        "stride": 2,
        "padding": 1,
        "layout": "nhwc" if last else "nchw",
    }

    def loss(a, k, offset):
        if transpose:
            z = a.conv_transpose2d(k, offset, output_padding=1, **opts)
        else:
            z = a.conv2d(k, offset, **opts)
        return z.square().sum()

    df = grad(loss, (0, 1, 2))
    args = (x, w, b)
    for i in range(3):
        h = Tensor.from_numpy(rng.normal(size=args[i].shape))
        hv = grad(lambda *xs, i=i, h=h: (df(*xs)[i] * h).sum(), (0, 1, 2))(*args)

        def shifted(step, i=i, h=h):
            values = list(args)
            values[i] = values[i] + step * h
            return df(*values)

        for actual, plus, minus in zip(hv, shifted(1e-5), shifted(-1e-5), strict=True):
            np.testing.assert_allclose(
                actual.numpy(), ((plus - minus) / 2e-5).numpy(), rtol=1e-5, atol=1e-7
            )


@pytest.mark.parametrize("adaptive", [True, False])
@pytest.mark.parametrize("average", [True, False])
def test_pool_double_transpose_with_ties(adaptive, average):
    x = Tensor.ones((1, 3, 3, 1), dtype="float64")
    h = Tensor.from_numpy(np.arange(9, dtype="float64").reshape(x.shape))
    name = ("adaptive_" if adaptive else "") + ("avg" if average else "max") + "_pool2d"
    params = {"output_size": (2, 2)} if adaptive else {"kernel_size": 2, "stride": 1}

    def pool(t):
        return getattr(t, name)(layout="nhwc", **params)

    def projected(g):
        return (vjp(pool, x)[1](g) * h).sum()

    expected = pool(h) if average else h[:, :2, :2, :]
    np.testing.assert_array_equal(grad(projected)(pool(x)).numpy(), expected.numpy())


@pytest.mark.parametrize("op", ["layer_norm", "rms_norm"])
@pytest.mark.parametrize(
    "dtype,eps,scale", [("float32", 1e-40, 1.0), ("float64", 1e-300, 1e100)]
)
def test_odd_feature_curvature_at_zero(op, dtype, eps, scale):
    x = Tensor.zeros((2,), dtype=dtype)
    h = Tensor([1.0, -1.0], dtype=dtype)
    g = scale * h
    df = grad(lambda z: (getattr(z, op)(2, eps=eps) * g).sum())
    np.testing.assert_array_equal(
        grad(lambda z: (df(z) * h).sum())(x).numpy(), [0.0, 0.0]
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_layer_norm_maximal_constant_seed(dtype):
    x = Tensor([1.0, -1.0, 1.0, -1.0], dtype=dtype)
    g = Tensor([float(np.finfo(dtype).max)] * 4, dtype=dtype)

    def loss(t):
        return (t.layer_norm(4) * g).sum()

    np.testing.assert_array_equal(grad(loss)(x).numpy(), np.zeros(4))
    np.testing.assert_array_equal(
        grad(lambda t: grad(loss)(t).sum())(x).numpy(), np.zeros(4)
    )
