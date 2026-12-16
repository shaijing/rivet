import numpy as np
import pytest

from rivet import Tensor


def test_apply_all_registered_signatures():
    matrix = Tensor.ones((2, 2))
    vector = Tensor.ones((2,))
    mask = Tensor.ones((2, 2), dtype="uint8")
    indices = Tensor.ones((2,), dtype="int64")
    inputs = {
        "dot": [vector, vector],
        "outer": [vector, vector],
        "mv": [matrix, vector],
        "batch_mv": [matrix, vector],
        "norm_l1": [vector],
        "argmax_abs": [vector],
        "embedding": [matrix, indices],
        "index_select": [matrix, indices],
        "index_add": [matrix, indices, matrix],
        "take": [matrix, indices],
        "select_assign": [matrix, indices, matrix],
        "gather_nd": [matrix, indices],
        "repeat_interleave_counts": [matrix, indices],
        "mask_select": [matrix, mask],
        "masked_softmax": [matrix, mask],
        "where_cond": [mask, matrix, matrix],
        "cross": [Tensor.ones((3, 2))] * 2,
    }
    ints = Tensor.ones((2, 2), dtype="int64")
    for name in ("powi", "gather"):
        inputs[name] = [matrix, ints]
    for name in ("scatter", "scatter_add"):
        inputs[name] = [matrix, ints, matrix]
    args = {
        "min": 0,
        "max": 2,
        "rhs": 2,
        "value": 1,
        "scalar": 1,
        "mul": 2,
        "add": 1,
        "alpha": 0.2,
        "decimals": -1,
        "exponent": 2,
        "negative_slope": 0.1,
        "dim": 0,
        "dims": (0,),
        "shape": (2, 2),
        "dtype": "float32",
        "device": "cpu",
        "dim1": 0,
        "dim2": 1,
        "a": 0,
        "b": 1,
        "start_dim": 0,
        "end_dim": 1,
        "k": 1,
        "size": 1,
        "times": 2,
        "chunks": 2,
        "equation": "ij->ji",
        "indices": (slice(None),),
    }
    ops = Tensor.apply_ops()
    registered = set(ops)
    assert {"add", "sum", "reshape", "matmul", "quantize_dynamic", "ones"} <= registered
    assert ops == [op for op in Tensor.op_names() if op in registered]
    for op in ops:
        schema = Tensor.op_schema(op)
        x = next(t for t in (matrix, ints, mask) if t.supports(op))
        xs = inputs.get(op, [x] * schema["min_inputs"])
        kwargs = {k: args[k] for k in schema["parameters"] if k in args}
        if op == "permute":
            kwargs["dims"] = (1, 0)
        result = Tensor.apply(op, xs, **kwargs)
        assert isinstance(
            result,
            {
                "tensor": Tensor,
                "pair": tuple,
                "triple": tuple,
                "list": list,
                "bool": bool,
                "index": int,
            }[schema["output"]],
        ), op


def test_apply_strides_broadcast_and_views():
    x = Tensor.arange(6, dtype="int32").reshape((2, 3))
    view = Tensor.apply("transpose", [x], dim1=-1, dim2=0)
    assert view.same_storage(x)
    np.testing.assert_array_equal(
        Tensor.apply("add", [view, view]).numpy(), view.numpy() * 2
    )
    y = Tensor.ones((2,), dtype="int32")
    np.testing.assert_array_equal(
        Tensor.apply("gt", [view, y]).numpy(), view.numpy() > 1
    )
    np.testing.assert_array_equal(
        Tensor.apply("broadcast_add", [view, y]).numpy(), view.numpy() + 1
    )
    values, indices = Tensor.apply("topk_with_indices", [view], k=1, dim=-1)
    np.testing.assert_array_equal(values.numpy(), [[3], [4], [5]])
    np.testing.assert_array_equal(indices.numpy(), [[1], [1], [1]])


def test_apply_rejects_invalid_calls():
    x = Tensor.ones((3, 3))
    with pytest.raises(ValueError):
        Tensor.apply("add", [x])
    with pytest.raises(ValueError):
        Tensor.apply("sum", [x], typo=0)
    with pytest.raises(ValueError):
        Tensor.apply("sum", [x])
    with pytest.raises(ValueError):
        Tensor.apply("unknown", [x])
    assert "swap" not in Tensor.apply_ops()
    with pytest.raises(ValueError):
        Tensor.apply("swap", [x, x])


def test_apply_math_families_and_exact_scalars():
    families = {"elementwise", "numerics", "reductions"}
    expected = {op for op, family, _ in Tensor.op_definitions() if family in families}
    assert {"sum_dims", "min_dims", "max_dims", "leaky_relu", "eq_scalar"} <= expected
    assert expected <= set(Tensor.apply_ops())
    n = (1 << 54) + 1
    x = Tensor.ones((2,), dtype="int64")
    y = Tensor.apply("add_scalar", [x], rhs=n)
    np.testing.assert_array_equal(y.numpy(), [n + 1, n + 1])
    np.testing.assert_array_equal(
        Tensor.apply("clamp", [y], min=0, max=n).numpy(), [n, n]
    )
    with pytest.raises(ValueError):
        Tensor.apply("add_scalar", [x], scalar=n)


def test_apply_strided_stats_and_numeric_parameters():
    x = Tensor.arange(6, dtype="float32").reshape((2, 3)).transpose(0, 1)
    y = Tensor.apply("affine", [x], mul=2, add=-4)
    z = Tensor.apply("leaky_relu", [y], negative_slope=0.25)
    expected = x.numpy() * 2 - 4
    np.testing.assert_array_equal(
        z.numpy(), np.where(expected < 0, expected * 0.25, expected)
    )
    var, mean = Tensor.apply(
        "var_mean_dims", [x], dims=(-1,), correction=0, keepdim=True
    )
    np.testing.assert_allclose(var.numpy(), x.numpy().var(axis=-1, keepdims=True))
    np.testing.assert_allclose(mean.numpy(), x.numpy().mean(axis=-1, keepdims=True))
