"""Explicit F32/F64 conversions in checked maps and native programs."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    Primitive,
    PrimitiveRegistry,
    TensorSpec,
    autocast,
    grad,
    linearize,
    make_ir,
    no_grad,
    vjp,
)


@pytest.mark.parametrize(
    ("source", "target"), [("float32", "float64"), ("float64", "float32")]
)
def test_direction_and_cotangent_cast_in_opposite_directions(source, target):
    a = np.arange(6, dtype=source).reshape(3, 2) / 7
    x = Tensor.from_numpy(a).t()
    seed = Tensor.from_numpy(np.full(x.shape, 1.33, dtype=target))
    expected = x.numpy().astype(target)
    expected_grad = seed.numpy().astype(source)

    def f(t):
        return t.astype(target)

    p = make_ir(f, x)
    _, staged = p.linearize()(x)
    _, eager = linearize(f, x)
    _, pull = vjp(f, x)
    np.testing.assert_array_equal(p.compile()(x).numpy(), expected, strict=True)
    np.testing.assert_array_equal(p.jvp()(x, x)[1].numpy(), expected, strict=True)
    np.testing.assert_array_equal(
        p.vjp()(x, seed)[0].numpy(), expected_grad, strict=True
    )
    np.testing.assert_array_equal(pull(seed).numpy(), expected_grad, strict=True)
    for linear in [p.verify_linear(), staged, eager.verified()]:
        assert linear.instructions == ["cast"]
        assert linear.residuals == []
        with pytest.raises(AutogradError) as e:
            linear(seed)
        assert e.value.kind == "SeedMismatch"
        reverse = linear.transpose()
        np.testing.assert_array_equal(
            reverse(seed)[0].numpy(), expected_grad, strict=True
        )
        for forward in (linear, reverse.transpose()):
            np.testing.assert_array_equal(forward(x).numpy(), expected, strict=True)
    for n in (0, 3):
        batch = np.repeat(x.numpy()[:, None, :], n, axis=1)
        actual = p.vmap(n, 1, -1)(Tensor.from_numpy(batch))
        np.testing.assert_array_equal(
            actual.numpy(), np.moveaxis(batch, 1, -1).astype(target), strict=True
        )


def test_casts_survive_optimization_and_preserve_storage_precision_in_gradients():
    x = Tensor(1.0 + 2**-25, dtype="float64")

    def loss(v):
        return v.astype("float32").square().astype("float64")

    assert grad(loss)(x).item() == 2.0
    assert grad(grad(loss))(x).item() == 2.0
    p = make_ir(lambda v: (loss(v), v.astype("float64")), x).optimized()
    for run in (p, p.compile()):
        rounded, full = run(x)
        assert rounded.item() == 1.0 and full.item() == x.item()
    leaf = x.require_grad()
    loss(leaf).backward()
    assert leaf.grad.dtype == "float64" and leaf.grad.item() == 2.0


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "int32", "uint8"])
def test_half_and_integer_targets_remain_outside_tracked_casts(dtype):
    x = Tensor([1.0, 2.0], dtype="float32").require_grad()
    with pytest.raises(AutogradError) as error:
        x.astype(dtype)
    assert error.value.kind == "BackwardUnsupported"
    with no_grad():
        assert not x.astype(dtype).requires_grad
    p = make_ir(lambda t: t.astype(dtype), x)
    op = Primitive("cast", dtype=dtype)
    assert PrimitiveRegistry().query(op, [TensorSpec.of(x)]).supported
    assert op.execute(x.detach()).dtype == dtype
    assert p.freeze()(x.detach()).dtype == dtype
    expected = "float0" if dtype in ("int32", "uint8") else "tensor"
    assert p.values[p.outputs[0]].tangent_type.kind == expected
    with pytest.raises(AutogradError):
        p(x)


@pytest.mark.parametrize("low", ["float16", "bfloat16"])
def test_explicit_cast_does_not_override_implicit_autocast(low):
    x = Tensor([[1.25, 2.5]], dtype="float32").require_grad()
    with autocast(low):
        y = x.astype("float64")
        assert y.dtype == "float64" and (y @ y.t()).dtype == "float64"
        z = x @ x.t()
        assert z.dtype == "float32"
        with pytest.raises(AutogradError):
            x.astype(low)
    z.astype("float64").sum().backward()
    np.testing.assert_array_equal(
        x.grad.numpy(), np.array([[2.5, 5.0]], dtype="float32"), strict=True
    )
