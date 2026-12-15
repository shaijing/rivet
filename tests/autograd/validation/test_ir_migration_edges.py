"""Nontrivial signatures for the eager-to-IR operator migration."""

import numpy as np
import pytest

import rivet.linalg as la
from rivet import Tensor
from rivet.autograd import Primitive, TensorSpec, make_ir


def _values(result):
    return [result] if isinstance(result, Tensor) else list(result)


def _check(f, *xs, reference=None):
    p = make_ir(f, *xs)
    expected = _values((reference or f)(*xs))
    for run in (p, p.freeze(cse=True)):
        for got, want in zip(_values(run(*xs)), expected, strict=True):
            np.testing.assert_allclose(
                got.numpy(), want.numpy(), atol=1e-10, rtol=1e-10
            )
    rng = np.random.default_rng(43)
    dx = [Tensor(rng.standard_normal(x.shape)) for x in xs]
    seeds = [
        Tensor(rng.standard_normal(t.shape)) for t in expected if t.dtype == "float64"
    ]
    jvp = p.jvp_compact()(*xs, *dx)[len(expected) :]
    vjp = p.vjp_compact()(*xs, *seeds)

    def dot(a, b):
        return sum(np.vdot(x.numpy(), y.numpy()) for x, y in zip(a, b, strict=True))

    np.testing.assert_allclose(dot(jvp, seeds), dot(vjp, dx), atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("length", [1, 3, 6, 8])
def test_spectra(length):
    rng = np.random.default_rng(length)
    _check(lambda a: a.fft(0, norm="ortho"), Tensor(rng.normal(size=(length, 2))))
    _check(
        lambda a: a.irfft(-1, length), Tensor(rng.normal(size=(3, length // 2 + 1, 2)))
    )
    _check(lambda a: a.stft(length), Tensor(rng.normal(size=9)))


@pytest.mark.parametrize("shape", [(3, 2), (2, 3), (2, 3, 2)])
@pytest.mark.parametrize("op", ["qr", "lu", "svd", "pinv"])
def test_rectangular_factorization(op, shape):
    x = Tensor(np.random.default_rng(73).normal(size=shape))
    _check(lambda a: getattr(a, op)(), x, reference=getattr(la, op))


def test_stable_positions_and_partial_windows():
    x = Tensor([2.0, -1.0, 2.0, 0.0, -1.0, 3.0, 2.0])
    _check(lambda a: a.sort_with_indices(descending=True), x)
    _check(lambda a: a.topk_with_indices(5, sorted=False), x)
    _check(lambda a: a.cummax(0), x)
    _check(lambda a: a.cumprod(0), x)
    _check(lambda a: a[None, ::-2], x)
    _check(lambda a: a.split_with_sizes([2, 0, 5]), x)
    i = Tensor([1, 1, 2], dtype="int64")
    _check(lambda a, b: a.scatter(i, b, 0), x, Tensor([1.0, 2.0, 3.0]))


def test_spatial_boundaries():
    rng = np.random.default_rng(84)
    x = Tensor(rng.standard_normal((2, 3, 5)))
    _check(lambda a: a.max_pool2d(3, 2, 1), x)
    _check(lambda a: a.avg_pool2d(3, 2, 1, count_include_pad=False), x)
    _check(lambda a: a.adaptive_max_pool2d((5, 4)), x)
    _check(lambda a: a.interpolate2d((4, 3), mode="bilinear", antialias=True), x)
    grid = Tensor(rng.normal(size=(3, 2, 2)))
    _check(lambda a, b: a.grid_sample_2d(b, padding_mode="reflection"), x, grid)
    w = Tensor(rng.standard_normal((2, 2, 3, 2)))
    _check(
        lambda a, b: a.conv_transpose2d(
            b, stride=2, padding=1, output_padding=1, groups=2
        ),
        x,
        w,
    )


def test_checked_matrix_calls_and_device_effects():
    spec = TensorSpec((3, 3))
    inv = make_ir(lambda a: a.inverse(), spec)
    assert inv.instructions[0][0].matrix_function == "inverse"
    with pytest.raises(ValueError):
        Primitive("factor", value="unknown_function")
    with pytest.raises((ValueError, RuntimeError)):
        inv.jvp().jvp()
    copy = make_ir(lambda a: a.copy_to("cpu"), spec)
    assert copy.instructions[0][0].target_device == "cpu"
    assert len(copy.effects) == 1
    with pytest.raises(ValueError):
        make_ir(lambda a: a.inverse(), TensorSpec((3, 4)))
