"""Abstract signatures, discrete tangent slots and runtime shape guards."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    DimExpr,
    ElementType,
    Primitive,
    ShapeConstraint,
    ShapeExpr,
    TensorSpec,
    ValueType,
    fori_loop,
    make_ir,
)


@pytest.mark.parametrize(
    "dtype",
    [
        "uint8",
        "uint32",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
)
def test_storage_types_and_tangents(dtype):
    x = Tensor([1, 2], dtype=dtype)
    p = make_ir(lambda a: (a + x).square(), x)
    frozen = p.freeze(cse=True)
    result = frozen(x)
    assert result.dtype == dtype
    assert result.astype("float64").numpy().tolist() == [4, 16]
    info = frozen.values[frozen.outputs[0]]
    assert info.value_type.dtype == dtype
    assert info.tangent_type.shape == ShapeExpr([2])
    if ElementType(dtype).differentiable:
        assert info.tangent_type.kind == "tensor"
        assert info.tangent_type.dtype == dtype
        grad = make_ir(lambda a: a.square().sum(), x).grad()(x)[0]
        assert grad.astype("float64").numpy().tolist() == [2, 4]
    else:
        assert info.tangent_type.kind == "float0"
        assert frozen.compile()(x).numpy().tolist() == [4, 16]


def test_non_storage_abstract_values_and_weak_literals():
    for dtype in ["complex64", "complex128", "bool"]:
        ty = ValueType.tensor(("B",), dtype)
        assert ty.tangent_type.kind == ("float0" if dtype == "bool" else "tensor")
        with pytest.raises(ValueError, match="storage"):
            ty.specialize({"B": 1})
    for ty in (ValueType.token("io"), ValueType.random_key("counter")):
        assert ty.tangent_type.kind == "no_tangent"
        assert ty.tangent_type.shape is None
    assert ValueType.index().tangent_type.kind == "float0"
    assert ElementType.Bool == ElementType("bool")
    weak = ValueType.tensor((), ElementType.F64, weak_type=True)
    strong = ValueType.tensor(("B",), "float32")
    assert Primitive("add").abstract_eval(weak, strong).value == strong
    p = make_ir(lambda a: a + 1, Tensor(1.0))
    assert [v.value_type.weak_type for v in p.freeze().values] == [False, True, False]


def test_discrete_cast_boundary_and_compact_directions():
    x, i = Tensor(2.0), Tensor(3, dtype="int64")
    p = make_ir(lambda a, n: (a * n, n), x, i)
    primal, index, tangent = p.jvp_compact()(x, i, Tensor(4.0))
    assert (primal.item(), index.item(), tangent.item()) == (6, 3, 12)
    (dx,) = p.vjp_compact()(x, i, Tensor(4.0))
    assert dx.item() == 12
    discrete = make_ir(lambda n: n + n, i)
    assert discrete.vjp_compact()(i) == ()
    assert len(discrete.jvp_compact()(i)) == 1
    cast = make_ir(lambda a: a.astype("int64").astype("float64"), x)
    assert cast.grad()(x)[0].item() == 0


def test_exact_loop_indices_above_float_precision():
    start = 2**55
    x = Tensor(1.0)
    n = Tensor(start + 3, dtype="int64")

    def body(i, a):
        assert i.dtype == "int64"
        return a + (i - start)

    p = make_ir(lambda a, k: fori_loop(start, k, body, a, max_steps=3), x, n)
    for run in (p, p.freeze(cse=True), p.compile()):
        assert run(x, n).item() == 4
        with pytest.raises(ValueError, match="max_steps"):
            run(x, Tensor(start + 4, dtype="int64"))
    static = make_ir(lambda a: fori_loop(start, start + 3, body, a), x)
    assert static.compile()(x).item() == 4


def test_symbolic_guards_broadcast_and_checked_arithmetic():
    batch = DimExpr("B")
    assert (2 * batch + 1).evaluate({"B": 3}) == 7
    assert ShapeExpr((batch, 1)).broadcast((1, 7)).evaluate({"B": 0}) == [0, 7]
    with pytest.raises(ValueError, match="overflow"):
        (batch * 2).evaluate({"B": 2**63})
    with pytest.raises(ValueError, match="unbound"):
        batch.evaluate({})
    a = ValueType.tensor(("B", 1))
    b = ValueType.tensor(("C", 7))
    result = Primitive("add").abstract_eval(a, b)
    assert result.value.specialize({"B": 1, "C": 4}).shape == (4, 7)
    with pytest.raises(ValueError, match="guard"):
        result.constraints[0].check({"B": 2, "C": 4})


def test_symbolic_reshape_matmul_and_slot_planning():
    batch = DimExpr("B")
    calls = []

    def f(x, w):
        calls.append(1)
        return (x.reshape((2, 6)) @ w).square()

    p = make_ir(f, TensorSpec((2, 2, 3)), TensorSpec((6, 4)))
    reshape_id = p.operations[0].results[0]
    q = p.polymorphic(
        [(batch, 2, 3), (6, 4)],
        constraints=[ShapeConstraint.divisible(batch, 2)],
        targets={reshape_id: (batch, 6)},
    )
    assert q.output_types[0].shape == ShapeExpr((batch, 4))
    w = Tensor.ones((6, 4), dtype="float64")
    for n in [2, 6, 0]:
        x = Tensor.ones((n, 2, 3), dtype="float64")
        assert q.bind(x, w) == {"B": n}
        assert q(x, w).shape == (n, 4)
        assert max(q.memory_plan(x, w)) >= n * 6 * 8
        if n:
            np.testing.assert_array_equal(
                q.specialize(x, w).compile()(x, w).numpy(), 36
            )
    assert calls == [1]
    with pytest.raises(ValueError, match="guard"):
        q(Tensor.ones((3, 2, 3), dtype="float64"), w)
    with pytest.raises(ValueError, match="dtype"):
        q.bind(TensorSpec((2, 2, 3), dtype="float32"), w)


def test_symbolic_scan_can_specialize_to_empty_with_identity_carry():
    from rivet.autograd import scan

    c = Tensor(3.0)
    p = make_ir(
        lambda a, x: scan(lambda t, y: (t + y, t * y), a, x),
        c,
        TensorSpec((2,)),
    ).polymorphic([(), ("T",)])
    assert p.output_types[1].shape == ShapeExpr(("T",))
    for n in (0, 1, 5):
        x = Tensor.ones((n,), dtype="float64")
        state, ys = p(c, x)
        assert state.item() == 3 + n
        assert ys.shape == (n,)
        q = p.specialize(c, x)
        dc, dx = q.vjp()(c, x, (Tensor(1.0), x))
        assert dc.item() == 1 + n
        assert dx.shape == (n,)


@pytest.mark.parametrize(("function", "shape"), [("pinv", (3, 2)), ("svd", (12,))])
def test_factor_abstract_shapes(function, shape):
    x = ValueType.tensor((2, 3), ElementType.F64)
    y = ValueType.tensor(shape, ElementType.F64)
    assert Primitive("factor", value=function).abstract_eval(x).value == y
    jvp = Primitive("factor_jvp", value=function)
    vjp = Primitive("factor_vjp", value=function)
    assert jvp.abstract_eval(x, x).value == y
    assert vjp.abstract_eval(x, y).value == x
    with pytest.raises(ValueError, match="direction"):
        jvp.abstract_eval(x, y)
    with pytest.raises(ValueError, match="direction"):
        vjp.abstract_eval(x, x)


def test_factor_invalid_shapes():
    det = Primitive("factor", value="det")
    with pytest.raises(ValueError, match="square"):
        det.abstract_eval(ValueType.tensor((2, 3), ElementType.F64))
    with pytest.raises(ValueError, match="static operand dimensions"):
        det.abstract_eval(ValueType.tensor(("N", "N"), ElementType.F64))
