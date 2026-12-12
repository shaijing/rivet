"""First-order convolution and pooling gradients on canonical and strided inputs."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, value_and_grad


@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("last", [True, False])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_grouped_strided_convolution_pullback(ndim, transpose, last, dtype):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(239 + ndim)
    shape = (7,) if ndim == 1 else (5, 6)
    kernel = (3,) if ndim == 1 else (3, 2)
    op = f"conv{'_transpose' if transpose else ''}{ndim}d"
    opts = {
        "stride": 2 if ndim == 1 else (2, 1),
        "padding": 1 if ndim == 1 else (1, 0),
        "dilation": 2 if ndim == 1 else (1, 2),
        "groups": 2,
    }
    if transpose:
        opts["output_padding"] = 1 if ndim == 1 else (1, 1)
    layout = (
        ("nwc" if ndim == 1 else "nhwc") if last else ("ncw" if ndim == 1 else "nchw")
    )

    def strided(shape):
        array = rng.normal(size=(*shape, 2)).astype(dtype)
        return Tensor.from_numpy(array)[..., 0], torch.from_numpy(array[..., 0])

    x, tx = strided((2, 4, *shape))
    w, tw = strided((4, 3, *kernel) if transpose else (6, 2, *kernel))
    b, tb = strided((6,))
    expected = getattr(torch.nn.functional, op)(
        tx.requires_grad_(), tw.requires_grad_(), tb.requires_grad_(), **opts
    )
    seed, tseed = strided(tuple(expected.shape))
    expected.backward(tseed)
    if last:
        x = x.movedim(1, -1)
        seed = seed.movedim(1, -1)
    x, w, b = (t.require_grad() for t in (x, w, b))
    actual = getattr(x, op)(w, b, layout=layout, **opts)
    actual.backward(seed)
    tol = 2e-5 if dtype == "float32" else 1e-10
    for value, reference in [
        (
            actual.detach().movedim(-1, 1) if last else actual.detach(),
            expected.detach(),
        ),
        (x.grad.movedim(-1, 1) if last else x.grad, tx.grad),
        (w.grad, tw.grad),
        (b.grad, tb.grad),
    ]:
        np.testing.assert_allclose(value.numpy(), reference.numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "op,params",
    [
        (
            "avg_pool2d",
            {
                "kernel_size": (3, 2),
                "stride": 1,
                "padding": 1,
                "count_include_pad": False,
            },
        ),
        (
            "avg_pool2d",
            {
                "kernel_size": (3, 2),
                "stride": 1,
                "padding": 1,
                "count_include_pad": True,
            },
        ),
        ("max_pool2d", {"kernel_size": (2, 2), "stride": 1, "padding": 1}),
        ("adaptive_avg_pool2d", {"output_size": (5, 3)}),
        ("adaptive_max_pool2d", {"output_size": (5, 3)}),
    ],
)
def test_unbatched_channels_last_pooling(op, params):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(6)
    data = rng.normal(size=(2, 4, 6))
    tx = torch.tensor(data, requires_grad=True)
    expected = getattr(torch.nn.functional, op)(tx, **params)
    seed = rng.normal(size=tuple(expected.shape))
    expected.backward(torch.from_numpy(seed))
    x = Tensor.from_numpy(data).movedim(0, -1).require_grad()
    output = getattr(x, op)(layout="hwc", **params)
    output.backward(Tensor.from_numpy(seed).movedim(0, -1))
    np.testing.assert_allclose(
        output.detach().movedim(-1, 0).numpy(),
        expected.detach().numpy(),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        x.grad.movedim(-1, 0).numpy(), tx.grad.numpy(), rtol=1e-10, atol=1e-10
    )


def test_conv_training_and_tied_maxima():
    x = Tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype="float64")
    w = Tensor.ones((1, 1, 2, 2), dtype="float64")
    b = Tensor.zeros((1,), dtype="float64")

    def loss(weight, bias):
        return x.conv2d(weight, bias).square().sum()

    y, (dw, db) = value_and_grad(loss, argnums=(0, 1))(w, b)
    assert y.item() == 100
    np.testing.assert_array_equal(dw.numpy(), 20 * x.numpy()[None])
    assert db.numpy().tolist() == [20.0]
    x = Tensor.ones((1, 2, 3), dtype="float64")
    expected = np.array([[[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
    np.testing.assert_array_equal(
        grad(lambda t: t.max_pool2d(2, 1).sum())(x).numpy(), expected
    )
    np.testing.assert_array_equal(
        grad(lambda t: t.adaptive_max_pool2d((1, 2)).sum())(x).numpy(), expected
    )
