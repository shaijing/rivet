"""The standalone primitive contract and the corresponding Expr operations."""

import operator

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import Expr, Primitive, TensorSpec, eval_shape, grad, make_ir


def check(primitive, inputs, expected):
    specs = [TensorSpec.of(x) for x in inputs]
    assert primitive.arity == len(inputs)
    inferred = primitive.infer(*specs)
    abstract = primitive.abstract_eval(*(spec.value_type for spec in specs))
    for guard in abstract.constraints:
        guard.check({})
    assert abstract.value.specialize({}) == inferred
    result = primitive.execute(*inputs)
    assert inferred == TensorSpec.of(result)
    assert inferred.shape == np.shape(expected)
    np.testing.assert_allclose(result.numpy(), expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_spec_and_literal_metadata(dtype):
    x = Tensor([[1.0, 2.0]], dtype=dtype)
    spec = TensorSpec((1, 2), dtype=dtype, device="cpu")
    assert spec == TensorSpec.of(x)
    assert hash(spec) == hash(TensorSpec.of(x))
    assert spec.dtype == dtype and spec.device == "cpu"
    assert spec.ndim == 2 and spec.size == 2
    with pytest.raises(AttributeError):
        spec.dtype = "float32"
    check(Primitive("constant", value=x), (), x.numpy())
    check(Primitive("scalar", value=1.25, dtype=dtype), (), 1.25)

    def inspect(t):
        assert isinstance(t, Expr)
        assert t.spec == spec and t.id == 0
        assert (t.ndim, t.size, t.shape) == (2, 2, (1, 2))
        assert t.device == "cpu" and t.dtype == dtype
        return t.scalar(1.25) + t.constant(x)

    np.testing.assert_array_equal(make_ir(inspect, spec)(x).numpy(), [[2.25, 3.25]])


@pytest.mark.parametrize(
    ("name", "reference"),
    [
        ("neg", np.negative),
        ("sin", np.sin),
        ("cos", np.cos),
        ("exp", np.exp),
        ("log", np.log),
        ("sqrt", np.sqrt),
        ("tanh", np.tanh),
        ("sigmoid", lambda a: 1 / (1 + np.exp(-a))),
        ("stop_gradient", lambda a: a),
    ],
)
def test_elementwise_primitive_and_explicit_bind(name, reference):
    x = Tensor([0.25, 0.5])
    op = Primitive(name)
    assert op.name == name
    expected = reference(x.numpy())
    check(op, (x,), expected)
    result = make_ir(lambda t: (getattr(t, name)(), t.bind(op, t)), x)(x)
    for value in result:
        np.testing.assert_allclose(value.numpy(), expected, rtol=1e-13)


@pytest.mark.parametrize(
    ("name", "apply"),
    [
        ("add", operator.add),
        ("sub", operator.sub),
        ("mul", operator.mul),
        ("div", operator.truediv),
        ("pow", operator.pow),
        ("matmul", operator.matmul),
    ],
)
def test_captured_tensor_and_reflected_arithmetic(name, apply):
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[2.0, 3.0], [1.0, 2.0]])
    op = Primitive(name)
    expected = apply(a.numpy(), b.numpy())
    check(op, (a, b), expected)
    assert op.infer([TensorSpec.of(a), TensorSpec.of(b)]) == TensorSpec.of(a)
    np.testing.assert_allclose(op.execute((a, b)).numpy(), expected)
    # Both directions must work when the other operand is captured.
    program = make_ir(lambda t: (apply(a, t), apply(t, a), getattr(t, name)(a)), b)
    reflected, direct, method = program(b)
    np.testing.assert_allclose(reflected.numpy(), expected, rtol=1e-13)
    for v in (direct, method):
        np.testing.assert_allclose(v.numpy(), apply(b.numpy(), a.numpy()), rtol=1e-13)
    if name != "matmul":
        scalar = make_ir(lambda t: apply(2.0, t), b)
        np.testing.assert_allclose(scalar(b).numpy(), apply(2.0, b.numpy()))


def test_layout_reductions_and_signed_axes():
    data = np.arange(1.0, 13.0).reshape(2, 3, 2)
    x = Tensor.from_numpy(data)
    check(Primitive("permute", axes=[2, 0, 1]), (x,), data.transpose(2, 0, 1))
    check(Primitive("reshape", shape=(4, 3)), (x,), data.reshape(4, 3))
    check(
        Primitive("broadcast", shape=(2, 3, 2)),
        (x[0],),
        np.broadcast_to(data[0], data.shape),
    )
    check(
        Primitive("sum", axes=[0, 2], keepdim=True),
        (x,),
        data.sum((0, 2), keepdims=True),
    )
    check(Primitive("mean", axes=[1]), (x,), data.mean(1))

    def f(t):
        return (
            t.T,
            t.t(),
            t.transpose(-3, -2),
            t.permute((-1, 0, 1)),
            t.sum((-3, -1), keepdim=True),
            t.mean(-2),
            t.mean(()),
            t.reshape((-1, 3)),
            t.reshape_infer((4, -1)),
            t.sum_all(),
            t.mean_all(),
        )

    expected = (
        data.T,
        data.swapaxes(1, 2),
        data.swapaxes(0, 1),
        data.transpose(2, 0, 1),
        data.sum((0, 2), keepdims=True),
        data.mean(1),
        data,
        data.reshape(4, 3),
        data.reshape(4, 3),
        data.sum(),
        data.mean(),
    )
    for result, ref in zip(make_ir(f, x)(x), expected, strict=True):
        np.testing.assert_array_equal(result.numpy(), ref)
    assert eval_shape(lambda t: t.broadcast_to((2, 3, 2)), x[0]) == TensorSpec.of(x)


def test_explicit_primitives_preserve_history_and_stop_boundaries():
    cube = Primitive("powf", exponent=3)
    x = Tensor(2.0)
    check(cube, (x,), 8.0)
    assert grad(grad(lambda t: cube.execute(t)))(x).item() == 12.0
    traced = make_ir(lambda t: t.bind(cube, [t]) + t.stop_gradient() * t, x)
    assert traced.grad()(x)[0].item() == 14.0
    assert traced.grad().grad()(x)[0].item() == 12.0


def test_invalid_specs_captures_and_dynamic_data_are_rejected():
    x = Tensor([1.0, 2.0])
    spec = TensorSpec.of(x)
    for bad in (
        lambda: TensorSpec((2,), device="unknown"),
        lambda: TensorSpec((2,), dtype="unknown"),
        lambda: Primitive("unknown"),
        lambda: Primitive("powf"),
        lambda: Primitive("exp", axes=[0]),
        lambda: Primitive("constant", value=x.require_grad()),
        lambda: Primitive("add").infer(spec),
        lambda: Primitive("add").execute(x),
        lambda: Primitive("mean", axes=[0]).infer(TensorSpec((0,))),
        lambda: Primitive("sum", axes=[0, 0]).execute(x),
        lambda: Primitive("broadcast", shape=(3,)).infer(spec),
        lambda: eval_shape(lambda t: t.reshape((3,)), x),
        lambda: eval_shape(lambda t: t.mean(-2), x),
        lambda: eval_shape(lambda t: t + x.require_grad(), x),
        lambda: eval_shape(lambda t: x.require_grad() + t, x),
        lambda: eval_shape(lambda t: t.sum((0, -1)), x),
        lambda: eval_shape(lambda t: t.permute((0, -1)), x),
        lambda: eval_shape(lambda t: t + Tensor([1.0, 2.0], dtype="float32"), x),
    ):
        with pytest.raises(ValueError):
            bad()
    for access in (lambda t: t > 0, lambda t: t.reshape((t,)), lambda t: t.numpy()):
        with pytest.raises(TypeError, match="dynamic"):
            make_ir(access, x)


def test_cross_trace_operands_fail_without_poisoning_the_next_trace():
    x = Tensor([2.0, 3.0])

    def invalid(t):
        return make_ir(lambda y: y + t, x)(x)

    with pytest.raises(ValueError, match="different trace"):
        make_ir(invalid, x)
    np.testing.assert_array_equal(make_ir(lambda t: t.square(), x)(x).numpy(), [4, 9])


def test_static_reshape_rejects_incompatible_products():
    spec = TensorSpec((2, 3))
    op = Primitive("reshape", shape=(5,))
    with pytest.raises(ValueError):
        op.infer(spec)
    with pytest.raises(ValueError):
        op.abstract_eval(spec.value_type)
