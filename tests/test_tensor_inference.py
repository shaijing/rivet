import pytest

from rivet import Tensor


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
