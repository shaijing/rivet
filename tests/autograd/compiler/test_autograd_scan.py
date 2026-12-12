"""Static scans and counted loops in eager mode and staged programs."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    TensorSpec,
    fori_loop,
    grad,
    jit,
    linearize,
    make_ir,
    scan,
    vmap,
)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_odd_length_scan_transpose_and_reuse(reverse, dtype):
    calls = []

    def step(c, x):
        calls.append(1)
        return c + x, c + x

    def run(c, x):
        return scan(step, c, x, length=5, reverse=reverse)

    args = Tensor(1, dtype=dtype), Tensor([1, 2, 3, 4, 5], dtype=dtype)
    p = make_ir(run, *args)
    assert len(calls) == 5
    (carry, ys), staged = p.linearize()(*args)
    (_, eager_ys), push = linearize(run, *args)
    assert len(calls) == 10
    expected = [16, 15, 13, 10, 6] if reverse else [2, 4, 7, 11, 16]
    assert carry.item() == 16
    np.testing.assert_array_equal(ys.numpy(), expected)
    np.testing.assert_array_equal(eager_ys.numpy(), expected)
    seeds = Tensor(2, dtype=dtype), Tensor.ones((5,), dtype=dtype)
    for mapping in (p.verify_linear(), staged, push.verified()):
        np.testing.assert_array_equal(mapping(*args)[1].numpy(), expected)
        dc, dx = mapping.transpose()(seeds)
        assert dc.item() == 7
        np.testing.assert_array_equal(
            dx.numpy(), [3, 4, 5, 6, 7] if reverse else [7, 6, 5, 4, 3]
        )
    assert len(calls) == 10


def test_cubic_prefixes_through_jit_and_third_derivatives():
    xs = Tensor([1.0, -2.0, 3.0, 1.0, 0.0])

    def step(c, x):
        z = c + x
        return z, z.square() * z

    def loss(a):
        return scan(step, a, xs)[1].sum()

    point = Tensor(2.0)
    f = loss
    for expected in [342.0, 228.0, 108.0, 30.0]:
        assert f(point).item() == expected
        assert jit(f)(point).item() == expected
        f = grad(f)
    assert grad(jit(loss))(point).item() == 228.0


@pytest.mark.parametrize("size", [0, 1, 4])
def test_batched_scan_dynamic_input_captured_initial_and_vector_outputs(size):
    initial = Tensor([1.0, 2.0])
    values = np.arange(6 * size, dtype="float64").reshape(3, size, 2)

    def lane(xs):
        return scan(lambda c, x: (c + x, (c + x).sum()), initial, xs)

    mapped = vmap(lane, in_axes=1, out_axes=(0, 1), strategy="program")
    final, history = mapped(Tensor.from_numpy(values))
    expected = values.cumsum(0) + np.array([1.0, 2.0])
    np.testing.assert_array_equal(final.numpy(), expected[-1])
    np.testing.assert_array_equal(history.numpy(), expected.sum(2))


def test_empty_scan_uses_explicit_or_carry_signature_without_callback():
    def never(*_):
        raise AssertionError("empty body ran")

    init = Tensor(3.0)
    xs = Tensor.zeros((0, 4), dtype="float64")
    output = TensorSpec((2, 3), dtype="float32")

    def run(c, t):
        return scan(never, c, t, output_spec=output)

    for execute in (run, make_ir(run, init, xs)):
        c, y = execute(init, xs)
        assert c.item() == 3 and y.shape == (0, 2, 3) and y.dtype == "float32"
    assert scan(never, init, xs)[1].shape == (0,)
    assert fori_loop(3, -1, never, init).item() == 3


def test_counted_loop_negative_bounds_and_capture():
    calls = []

    def loop(x):
        def body(i, c):
            calls.append(i)
            return c + x * i

        return fori_loop(-1, 4, body, x)

    x = Tensor(2.0)
    compiled = jit(loop)
    assert compiled(x).item() == 12
    assert compiled(Tensor(-1.0)).item() == -6
    assert calls == [-1, 0, 1, 2, 3]
    assert grad(loop)(x).item() == 6
    assert jit(grad(loop))(x).item() == 6


def test_reject_invalid_signatures_and_recover_callback_errors():
    c = Tensor(2.0)
    xs = Tensor([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="leading"):
        scan(lambda a, x: (a, x), c, c)
    with pytest.raises(ValueError, match="length"):
        scan(lambda a, x: (a, x), c, xs, length=4)
    with pytest.raises(ValueError, match="carry"):
        fori_loop(0, 1, lambda i, v: xs, c)
    with pytest.raises(ValueError, match="carry"):
        scan(lambda a, x: (xs, x), c, xs)
    with pytest.raises(ValueError, match="output"):
        scan(lambda a, x: (a, x), c, xs, output_spec=TensorSpec((1,)))

    def fail(a, x):
        raise LookupError("scan step")

    with pytest.raises(LookupError, match="scan step"):
        make_ir(lambda a, x: scan(fail, a, x), c, xs)
    p = make_ir(lambda a, x: scan(lambda state, y: (state + y, y), a, x), c, xs)
    assert p(c, xs)[0].item() == 8
