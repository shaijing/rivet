import pytest

from rivet import ExclusiveTensor, Tensor


def check(op, inputs, actual, **options):
    result = Tensor.infer(op, inputs, **options)
    outputs = actual if isinstance(actual, (list, tuple)) else [actual]
    assert result["tensors"] == [x.spec() for x in outputs], op
    assert result["output"] == Tensor.op_schema(op)["output"]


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
def test_static_metadata_matches_execution(dtype):
    x = Tensor.ones((2, 3), dtype=dtype)
    check("add", [x, x.spec()], x + x)
    check("transpose", [x], x.transpose(0, 1), dims=(0, 1))
    check("sum", [x], x.sum(-1), dim=-1)
    check("argmax", [x], x.argmax(1), dim=1)
    check("var_mean_dims", [x], x.var_mean(1, keepdim=True), dims=(1,), keepdim=True)
    check("cummin", [x], x.cummin(1), dim=1)
    check("topk_with_indices", [x], x.topk_with_indices(2), dim=-1, k=2)
    check("quantile", [x], x.quantile(0.5), dim=-1)
    check("chunk", [x], x.chunk(2, 1), dim=1, size=2)
    check("slice", [x], x[:, ::-2], indices=(slice(None), slice(None, None, -2)))


def test_metadata_only_inference():
    huge = ((10**12, 3), "float32")
    assert Tensor.infer("matmul", [huge, ((3, 8), "float32")])["tensors"] == [
        {"shape": (10**12, 8), "dtype": "float32", "device": "cpu"}
    ]
    check("zeros", [], Tensor.zeros((0, 3)), shape=(0, 3), dtype="float32")
    check("reshape_infer", [((2, 3), "float32")], Tensor.ones((6,)), shape=(-1,))
    assert Tensor.infer("copy_many_to", [])["tensors"] == []
    assert Tensor.infer("iter_dim", [huge], dim=0)["iterator_len"] == 10**12
    assert Tensor.infer("swap", [huge, huge])["tensors"] == []


def test_inference_specialized_rules():
    x = Tensor.ones((2, 8))
    check("rfft", [x], x.rfft())
    check("stft", [x], x.stft(4), n=4)
    check("quantize_dynamic", [x], x.quantize_dynamic(1), dim=1)
    check("einsum", [x, x], Tensor.einsum("ij,kj->ik", [x, x]), equation="ij,kj->ik")
    image = Tensor.ones((2, 3, 7, 9))
    weight = Tensor.ones((4, 3, 3, 3))
    check("conv2d", [image, weight], image.conv2d(weight, stride=2), stride=(2, 2))
    check("max_pool2d", [image], image.max_pool2d(2), kernel=(2, 2))


def test_data_dependent_extents():
    x = Tensor.ones((2, 3))
    assert Tensor.infer("argwhere", [x])["tensors"] == [
        {"shape": (None, 2), "dtype": "int64", "device": "cpu"}
    ]
    assert [t["shape"] for t in Tensor.infer("nonzero", [x])["tensors"]] == [
        (None,)
    ] * 2
    counts = ((3,), "int64")
    result = Tensor.infer("repeat_interleave_counts", [x, counts], dim=-1)
    assert result["tensors"][0]["shape"] == (2, None)


def test_reject_invalid_metadata():
    x = ((2, 3), "float32")
    with pytest.raises(ValueError):
        Tensor.infer("add", [x])
    with pytest.raises(ValueError):
        Tensor.infer("sum", [x], dim=2)
    with pytest.raises(ValueError):
        Tensor.infer("mean_dims", [x], dims=(0, -2))
    with pytest.raises(ValueError):
        Tensor.infer("topk", [x], dim=1, k=4)
    with pytest.raises(ValueError):
        Tensor.infer("sum", [x], typo=1)


def test_empty_and_scalar_outputs():
    empty = Tensor.zeros((0, 4))
    check("argwhere", [empty], empty.argwhere())
    check("sum_all", [empty], empty.sum())
    check(
        "arange_step",
        [],
        Tensor.arange(9, -1, -2, dtype="int64"),
        range=(9, -1, -2),
        dtype="int64",
    )
    x = Tensor.ones((1, 3))
    check("var_dims", [x], x.var(0, correction=0), dims=[0], correction=0)


def test_inference_for_typed_and_exclusive_operations():
    x = ((2, 2), "float32")
    i = ((2,), "int64")
    mask = ((2, 2), "uint8")
    quant = [((2,), "float32"), ((2,), "uint8")]
    cases = {}

    def register(names, operands, **kwargs):
        for name in names.split():
            assert name not in cases
            cases[name] = (operands, kwargs)

    register("one_hot", [i], num_classes=3)
    register("one_hot_fill", [i], num_classes=3, dim=0, on_value=1.0, off_value=0.0)
    register("one_hot_as", [i], num_classes=3, dim=0, dtype="uint8")
    register("mask_fill masked_sum masked_mean", [x, mask])
    register("pad pad_constant", [x], padding=[(0, 1)])
    register("pad_with_same pad_with_zeros", [x], dim=0, left=1, right=2)
    register("slice_scatter", [x, x], dim=0, start=0)
    register("nan_to_num tril triu argsort_last_dim pad_sequence", [x])
    register("copy_to to_device", [x], device="cpu")
    register("copy_many_to", [x, i], device="cpu")
    register("is_close all_close", [x, x])
    register("quantile percentile vector_norm normalize", [x], dim=0)
    register("slice_assign", [x, x], indices=[])
    register("slice_fill", [x], indices=[])
    register("scatter_nd", [x, ((2, 1), "int64"), x])
    register("histogram", [x], bins=3, range=(0.0, 1.0))
    register("multinomial", [x], samples=3)
    register("lengths_to_mask", [i], max_len=3)
    register("bincount", [i])
    register("cosine_similarity", [x, x], dim=0)
    register("tensordot", [x, x], left=[0], right=[1])
    register("layer_norm rms_norm", [x], normalized_shape=(2, 2))
    register("quantize", [x, *quant], axis=0)
    register("dequantize", [mask, *quant], axis=0, dtype="float32")
    register("stack_padded", [x], sample_shape=(2, 2))
    v = ((2,), "float32")
    register("addmm_ baddbmm_ addbmm_ symmetric_rank2k_update_", [x, x, x])
    register("addmv_ batch_addmv_", [v, x, v])
    register("addr_ symmetric_rank2_update_", [x, v, v])
    register("symmetric_rank1_update_", [x, v])
    register("gram_ gram_update_ batch_triangular_solve_", [x, x])
    register("batch_triangular_solve_vector_", [v, x])
    register("scale", [x], alpha=2.0)
    register("axpy", [x, x], alpha=2.0)
    register("axpby", [x, x], alpha=2.0, beta=1.0)
    register("copy_from swap", [x, x])
    register("rotate", [x, x], c=1.0, s=0.0)
    assert set(Tensor.op_names()) - set(Tensor.apply_ops()) == set(
        ExclusiveTensor.apply_ops()
    )
    assert set(ExclusiveTensor.apply_ops()) <= set(cases)
    for name, (inputs, kwargs) in cases.items():
        out = Tensor.infer(name, inputs, **kwargs)
        assert out["output"] == Tensor.op_info(name)["output"], name
        assert len(out["tensors"]) == {
            "bool": 0,
            "unit": 0,
            "pair": 2,
            "list": len(inputs),
        }.get(out["output"], 1), name


def test_execution_arguments_and_metadata_only_forms_agree():
    x = ((2, 3), "float32")
    assert Tensor.infer("transpose", [x], dim1=0, dim2=1) == Tensor.infer(
        "transpose", [x], dims=(0, 1)
    )
    assert Tensor.infer("movedim", [x], source=0, destination=1) == Tensor.infer(
        "movedim", [x], source=[0], destination=[1]
    )
    for name, values, dtype in [
        ("full", {"value": 7}, "int64"),
        ("randint", {"low": 0, "high": 3}, "int64"),
    ]:
        assert Tensor.infer(name, [], shape=(3,), **values) == Tensor.infer(
            name, [], shape=(3,), dtype=dtype
        )
    assert Tensor.infer("arange_step", [], start=9, end=-1, step=-2)["tensors"] == [
        {"shape": (5,), "dtype": "int64", "device": "cpu"}
    ]
    assert Tensor.infer("arange", [], start=0.0, end=2.0)["tensors"][0]["shape"] == (
        None,
    )
    assert Tensor.infer("pad_with_zeros", [x], dim=1, left=3, right=1)["tensors"][0][
        "shape"
    ] == (2, 7)
    assert Tensor.infer("one_hot_fill", [((2,), "int64")], num_classes=4)["tensors"][0][
        "shape"
    ] == (2, 4)
    image = ((2, 3, 7, 9), "float32")
    weight = ((4, 3, 3, 3), "float32")
    assert Tensor.infer(
        "conv2d", [image, weight], options={"stride": 2}
    ) == Tensor.infer("conv2d", [image, weight], stride=(2, 2))
    with pytest.raises(ValueError):
        Tensor.infer("conv2d", [image, weight], options={"strides": 2})
    with pytest.raises(ValueError):
        Tensor.infer("copy_to", [x], device="missing")
