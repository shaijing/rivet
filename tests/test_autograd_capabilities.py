"""Executable counterparts of the P1 support matrix in docs/autograd-support.md."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, no_grad


def cases():
    ids = Tensor([1, 1, 0], dtype="int64")
    grid = Tensor([[0, 0], [1, 0], [0, 1]], dtype="int64")
    return {
        "get": lambda x: x[0],
        "get_on_dim": lambda x: x.get_on_dim(1, 1),
        "narrow": lambda x: x.narrow(0, 1, 2),
        "slice": lambda x: x[::-1, 1:],
        "diagonal": lambda x: x.diagonal(),
        "index_select": lambda x: x.index_select(ids, 0),
        "gather": lambda x: x.gather(grid, 1),
        "unfold": lambda x: x.unfold(0, 2, 1),
        "where_cond": lambda x: (x > 2).where_cond(x, x.zeros_like()),
        "exp": lambda x: x.exp(),
        "log": lambda x: x.log(),
        "relu": lambda x: x.relu(),
        "softmax": lambda x: x.softmax(0),
        "layer_norm": lambda x: x.layer_norm(2),
        "rms_norm": lambda x: x.rms_norm(2),
    }


OPS = cases()


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("contiguous", [True, False])
def test_p1_recording_matrix(op, dtype, contiguous):
    x = Tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype).transpose(0, 1)
    if contiguous:
        x = x.contiguous()
    assert x.is_contiguous() == contiguous
    assert x.supports(op) and x.supports_backward(op)
    for unsupported in ("float16", "bfloat16", "int32", "uint8"):
        assert not x.supports_backward(op, unsupported)
    x = x.require_grad()
    y = OPS[op](x)
    assert y.requires_grad
    with no_grad():
        z = OPS[op](x)
        assert not z.requires_grad
        np.testing.assert_array_equal(z.numpy(), y.detach().numpy())
        with pytest.raises(AutogradError) as caught:
            z.backward(z.ones_like())
        assert caught.value.kind == "NoGraph"
    with pytest.raises(AutogradError) as caught:
        y.backward(Tensor.ones((), dtype=dtype))
    assert caught.value.kind == "SeedMismatch"
    assert x.grad is None
    y.backward(y.ones_like())
    assert x.grad.dtype == dtype and x.grad.shape == x.shape
    assert np.isfinite(x.grad.numpy()).all()


@pytest.mark.parametrize(
    "op", ["sin", "log_softmax", "max", "cumsum", "flip", "diag", "trace"]
)
def test_guarded_neighbors(op):
    x = Tensor.ones((2, 2)).require_grad()
    args = {"flip": ([0],), "cumsum": (0,)}.get(op, ())
    with pytest.raises(AutogradError) as caught:
        getattr(x, op)(*args)
    assert caught.value.kind == "BackwardUnsupported"
    assert not x.supports_backward(op)
