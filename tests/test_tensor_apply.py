from collections.abc import Iterator

import numpy as np
import pytest

from rivet import ExclusiveTensor, Generator, Tensor


def test_apply_all_registered_signatures():
    matrix = Tensor.ones((2, 2))
    vector = Tensor.ones((2,))
    mask = Tensor.ones((2, 2), dtype="uint8")
    indices = Tensor.ones((2,), dtype="int64")
    inputs = {
        "solve": [Tensor.eye(2), vector],
        "inv": [Tensor.eye(2)],
        "cholesky": [Tensor.eye(2)],
        "meshgrid": [vector, vector],
        "cartesian_grid": [vector, vector],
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
    image = Tensor.ones((1, 2, 2))
    batch = Tensor.ones((2, 2, 2))
    inputs.update(
        {
            "addmv": [vector, matrix, vector],
            "addr": [matrix, vector, vector],
            "symmetric_mv": [matrix, vector],
            "triangular_mv": [matrix, vector],
            "symmetric_rank1_update": [matrix, vector],
            "symmetric_rank2_update": [matrix, vector, vector],
            "baddbmm": [batch, batch, batch],
            "addbmm": [matrix, batch, batch],
            "batch_addmv": [vector, matrix, vector],
            "batch_triangular_solve_vector": [matrix, vector],
            "grid_sample_2d": [image, Tensor.ones((2, 2, 2))],
            "fold2d": [Tensor.ones((1, 4))],
        }
    )
    for name in ("conv1d", "conv_transpose1d"):
        inputs[name] = [matrix, Tensor.ones((2, 2, 1))]
    for name in ("conv2d", "conv_transpose2d"):
        inputs[name] = [image, Tensor.ones((1, 1, 1, 1))]
    for name in (
        "avg_pool2d",
        "max_pool2d",
        "adaptive_avg_pool2d",
        "adaptive_max_pool2d",
        "interpolate2d",
        "upsample_bilinear2d",
        "upsample_nearest2d",
    ):
        inputs[name] = [image]
    extra = {
        "randint": {"dtype": "int64", "low": 0, "high": 8},
        "randperm": {"n": 4},
        "movedims": {"source": [0], "destination": [1]},
        "repeat_interleave": {"repeats": 2},
        "stft": {"options": {"n_fft": 2}},
        "avg_pool2d": {"options": {"kernel_size": 2}},
        "max_pool2d": {"options": {"kernel_size": 2}},
        "fold": {"output_size": 3, "step": 1},
        "fold2d": {"output_size": 2, "kernel_size": 1},
    }
    ints = Tensor.ones((2, 2), dtype="int64")
    for name in ("powi", "gather"):
        inputs[name] = [matrix, ints]
    for name in ("scatter", "scatter_add"):
        inputs[name] = [matrix, ints, matrix]
    scale = Tensor.ones(())
    zero = Tensor.zeros((), dtype="uint8")
    inputs.update(
        {
            "mask_fill": [matrix, mask],
            "masked_sum": [matrix, mask],
            "masked_mean": [matrix, mask],
            "lengths_to_mask": [indices],
            "bincount": [indices],
            "scatter_nd": [matrix, indices, Tensor.ones(())],
            "copy_many_to": [matrix, indices],
            "quantize": [matrix, scale, zero],
            "dequantize": [mask, scale, zero],
        }
    )
    extra.update(
        {
            "one_hot": {"num_classes": 3},
            "one_hot_as": {"num_classes": 3},
            "one_hot_fill": {"num_classes": 3, "on_value": 1, "off_value": 0},
            "pad": {"padding": [(1, 1)]},
            "pad_constant": {"padding": [(1, 1)]},
            "pad_with_same": {"left": 1, "right": 2},
            "pad_with_zeros": {"left": 1, "right": 2},
            "stack_padded": {"sample_shape": (3, 2)},
            "scatter_nd": {"add": False},
            "quantile": {"q": 0.5},
            "percentile": {"p": 50.0},
            "multinomial": {"samples": 1},
            "tensordot": {"left": [0], "right": [1]},
            "layer_norm": {"normalized_shape": (2,)},
            "rms_norm": {"normalized_shape": (2,)},
        }
    )
    args = {
        "sizes": [1, 1],
        "source": 0,
        "destination": 1,
        "repeats": [1, 2],
        "shift": 1,
        "shifts": [1],
        "start": 0,
        "step": 1,
        "end": 3,
        "steps": 4,
        "rows": 2,
        "cols": 2,
        "index": 0,
        "left_shape": [1],
        "len": 1,
        "count": 1,
        "lhs": 2,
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
    assert ops == [
        op for op in Tensor.op_names() if op not in ExclusiveTensor.apply_ops()
    ]
    for op in ops:
        schema = Tensor.op_schema(op)
        x = next(t for t in (matrix, ints, mask) if t.supports(op))
        xs = inputs.get(op, [x] * schema["min_inputs"])
        kwargs = {k: args[k] for k in schema["parameters"] if k in args}
        if op == "permute":
            kwargs["dims"] = (1, 0)
        kwargs.update(extra.get(op, {}))
        inferred = Tensor.infer(op, [t.spec() for t in xs], **kwargs)
        result = Tensor.apply(op, xs, **kwargs)
        assert inferred["output"] == schema["output"], op
        outputs = inferred["tensors"]
        if isinstance(result, Iterator):
            items = list(result)
            assert inferred["iterator_len"] == len(items), op
            assert len(outputs) == 1, op
            outputs *= len(items)
        elif isinstance(result, Tensor):
            items = [result]
        elif isinstance(result, (bool, int)):
            items = []
        else:
            items = result
        assert len(outputs) == len(items), op
        for spec, item in zip(outputs, items, strict=True):
            actual = item.spec()
            assert spec["device"] == actual["device"], op
            assert spec["dtype"] == actual["dtype"], op
            assert all(
                a is None or a == b
                for a, b in zip(spec["shape"], actual["shape"], strict=True)
            ), op
        assert isinstance(
            result,
            {
                "tensor": Tensor,
                "pair": tuple,
                "triple": tuple,
                "list": list,
                "iterator": Iterator,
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


def test_apply_structured_coverage_and_matrix_options():
    registered = set(Tensor.apply_ops())
    for name, family, _ in Tensor.op_definitions():
        if family in {"matmul", "linalg", "spectral", "spatial"}:
            info = Tensor.op_info(name)
            assert (name in registered) == (info["kind"] != "in_place")
            if info["kind"] == "kernel":
                assert info["kernel_signature"] == "structured", name
                assert info["function_bound"], name
    x = Tensor.arange(6, dtype="float64").reshape((2, 3))
    t = Tensor.arange(9, dtype="float64").reshape((3, 3))
    result = Tensor.apply(
        "triangular_matmul_with_options",
        [t, x],
        options={"side": "right", "upper": True, "transpose": True},
    )
    np.testing.assert_allclose(result.numpy(), x.numpy() @ np.triu(t.numpy()).T)
    y = Tensor.apply("matrix_copy", [x], transpose=True, alpha=0.5)
    np.testing.assert_allclose(y.numpy(), x.numpy().T * 0.5)
    with pytest.raises(ValueError):
        Tensor.apply(
            "triangular_matmul_with_options", [t, x], options={"side": "invalid"}
        )


def test_apply_optional_window_bias_and_layout():
    x = Tensor.arange(8, dtype="float32")
    w = Tensor.ones((4,))
    got = Tensor.apply(
        "stft",
        [x, w],
        options={"n_fft": 4, "hop_length": 2, "norm": "ortho", "center": False},
    )
    np.testing.assert_allclose(
        got.numpy(), x.stft(4, 2, w, center=False, norm="ortho").numpy()
    )
    image = x.reshape((2, 2, 2))
    weight = Tensor.ones((1, 2, 1, 1))
    bias = Tensor.ones((1,))
    out = Tensor.apply("conv2d", [image, weight, bias], options={"layout": "hwc"})
    np.testing.assert_allclose(
        out.numpy(), image.numpy().sum(axis=-1, keepdims=True) + 1
    )
    with pytest.raises(ValueError):
        Tensor.apply("conv2d", [image, weight], options={"strides": 2})


def test_shared_views_and_mixed_advanced_indices():
    x = Tensor.arange(6, dtype="int64").reshape((2, 3))
    views = Tensor.apply("iter_dim", [x], dim=-1)
    assert iter(views) is views
    parts = list(views)
    assert len(parts) == 3 and all(part.same_storage(x) for part in parts)
    indices = Tensor([2, 0], dtype="int64")
    y = Tensor.apply("advanced_index", [x], indices=(slice(None), indices))
    assert Tensor.infer("advanced_index", [x.spec()], indices=(slice(None), indices))[
        "tensors"
    ] == [y.spec()]
    np.testing.assert_array_equal(y.numpy(), [[2, 0], [5, 3]])
    left, right = Tensor.apply("split_with_sizes", [x], sizes=[1, 2], dim=-1)
    assert left.same_storage(x) and right.same_storage(x)


def test_factory_scalars_and_stateful_sampling():
    n = 2**54 + 1
    y = Tensor.apply("linspace", [], start=n, end=n + 4, steps=3, dtype="int64")
    np.testing.assert_array_equal(y.numpy(), [n, n + 2, n + 4])
    a, b = Generator(17), Generator(17)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        Tensor.apply("rand", [], shape=(3,), dtype="int64", rng=a)
    assert a.state == b.state
    for op in ("rand", "randn"):
        predicted = Tensor.infer(op, [], shape=(3, 4), rng=a)
        assert a.state == b.state
        actual = Tensor.apply(op, [], shape=(3, 4), rng=a)
        assert predicted["tensors"] == [actual.spec()]
        expected = getattr(Tensor, op)((3, 4), generator=b)
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())
        assert a.state == b.state
    weights = Tensor.ones((3, 5))
    np.testing.assert_array_equal(
        Tensor.apply("categorical", [weights], rng=a).numpy(),
        weights.categorical(generator=b).numpy(),
    )
    assert a.state == b.state


def test_exclusive_apply_and_consumption():
    assert set(ExclusiveTensor.apply_ops()) == {
        "axpy",
        "scale",
        "axpby",
        "copy_from",
        "rotate",
        "swap",
        "addmm_",
        "addmv_",
        "addr_",
        "baddbmm_",
        "addbmm_",
        "gram_",
        "gram_update_",
        "symmetric_rank1_update_",
        "symmetric_rank2_update_",
        "symmetric_rank2k_update_",
        "batch_addmv_",
        "batch_triangular_solve_",
        "batch_triangular_solve_vector_",
    }
    x = Tensor.arange(6, dtype="float64").reshape((2, 3)).transpose(0, 1)
    a, b = ExclusiveTensor(x), ExclusiveTensor(x)
    with pytest.raises(ValueError):
        a.apply("swap", x)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        a.apply("axpy", Tensor.ones((3,), dtype="float64"), alpha=2)
    a.apply("scale", alpha=2)
    a.apply("axpy", x, alpha=1)
    a.apply("axpby", x, alpha=2, beta=2)
    b.apply("copy_from", x)
    a.apply("rotate", b, c=0, s=1)
    a.apply("swap", b)
    original = np.arange(6).reshape(2, 3).T
    np.testing.assert_array_equal(a.into_tensor().numpy(), -8 * original)
    np.testing.assert_array_equal(b.into_tensor().numpy(), original)
    np.testing.assert_array_equal(x.numpy(), original)
    with pytest.raises(ValueError):
        a.into_tensor()
    with pytest.raises(ValueError):
        a.apply("scale", alpha=1)


def test_registered_typed_methods_preserve_values_and_broadcast_axes():
    x = Tensor.arange(3, dtype="float32")
    y = Tensor.ones((2, 3))
    for name in ("cross", "cosine_similarity"):
        actual = Tensor.apply(name, [x, y], dim=-1)
        np.testing.assert_allclose(actual.numpy(), getattr(x, name)(y, dim=-1).numpy())

    n = 2**63 - 1
    labels = Tensor([0, 1], dtype="int64")
    encoded = Tensor.apply(
        "one_hot_fill", [labels], num_classes=2, on_value=n, off_value=-1, dtype="int64"
    )
    assert encoded.numpy().tolist() == [[n, -1], [-1, n]]
    padded, lengths = Tensor.apply(
        "pad_sequence", [labels, labels[:1]], side="left", fill=n
    )
    assert padded.numpy().tolist() == [[0, 1], [n, 0]]
    assert lengths.numpy().tolist() == [2, 1]
    assert Tensor.apply("copy_many_to", [], device="cpu") == []


def test_multinomial_apply_uses_the_supplied_stream():
    weights = Tensor.ones((3, 5))
    a, b = Generator(23), Generator(23)
    for replacement in (False, True):
        kwargs = {"samples": 3, "replacement": replacement, "rng": a}
        predicted = Tensor.infer("multinomial", [weights], **kwargs)
        assert a.state == b.state
        actual = Tensor.apply("multinomial", [weights], **kwargs)
        expected = weights.multinomial(3, replacement=replacement, generator=b)
        assert predicted["tensors"] == [actual.spec()]
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())
        assert a.state == b.state


def test_exclusive_matrix_bindings_match_functional_ops():
    a = Tensor.from_numpy(np.array([[3.0, 0.0], [2.0, 4.0]]))
    b = Tensor.arange(4, dtype="float64").reshape((2, 2)).transpose(0, 1)
    x = Tensor.arange(2, dtype="float64")
    y = Tensor.ones((2,), dtype="float64")
    batch = a.unsqueeze(0).broadcast_to((3, 2, 2))
    coeff = {"alpha": 0.5, "beta": -2.0}
    rank = dict(coeff, upper=True)
    opts = {"options": {"upper": False}}
    cases = {
        "addmm": (b, [a, b], coeff),
        "addmv": (y, [a, x], coeff),
        "addr": (a, [x, y], coeff),
        "baddbmm": (batch, [batch, b], coeff),
        "addbmm": (a, [batch, b], coeff),
        "gram": (b, [a], {"transpose": True}),
        "gram_update": (b, [a], dict(rank, transpose=True)),
        "symmetric_rank1_update": (b, [x], rank),
        "symmetric_rank2_update": (a, [x, y], rank),
        "symmetric_rank2k_update": (a, [a, b], dict(rank, transpose=True)),
        "batch_addmv": (y, [b, x], dict(coeff, transpose=True)),
        "batch_triangular_solve": (b, [a], opts),
        "batch_triangular_solve_vector": (y, [a], opts),
    }
    for name, (seed, inputs, kwargs) in cases.items():
        if name == "gram":
            args = inputs
        elif name.startswith("batch_triangular"):
            args = [*inputs, seed]
        else:
            args = [seed, *inputs]
        expected = Tensor.apply(name, args, **kwargs)
        dest = ExclusiveTensor(seed)
        dest.apply(name + "_", *inputs, **kwargs)
        np.testing.assert_allclose(
            dest.into_tensor().numpy(), expected.numpy(), err_msg=name
        )


def test_exclusive_checks_all_operands_before_writing():
    a = Tensor.ones((2, 2))
    dest = ExclusiveTensor(a)
    for inputs in ([a], [a, a, a], [a, a.astype("float64")], [a, a.unsqueeze(0)]):
        with pytest.raises((ValueError, RuntimeError)):
            dest.apply("addmm_", inputs)
    with pytest.raises((ValueError, RuntimeError)):
        dest.apply("batch_triangular_solve_", a.unsqueeze(0).broadcast_to((3, 2, 2)))
    dest.apply("addmm_", [a, a])
    np.testing.assert_array_equal(dest.into_tensor().numpy(), np.full((2, 2), 3))
