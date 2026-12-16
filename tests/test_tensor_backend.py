import ast
from pathlib import Path

import numpy as np
import pytest

from rivet import ExclusiveTensor, Tensor

DTYPES = [
    "uint8",
    "uint32",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
]


def test_operation_registry_matches_type_stub():
    names = Tensor.op_names()
    assert len(names) == len(set(names))
    definitions = Tensor.op_definitions()
    assert [name for name, _, _ in definitions] == names
    assert ("cast", "convert", "Tensor::to_dtype") in definitions
    assert ("axpy", "linalg", "ExclusiveTensor::axpy") in definitions
    stub = Path(__file__).resolve().parents[1] / "src/rivet/_tensor.pyi"
    module = ast.parse(stub.read_text())
    alias = next(
        node
        for node in module.body
        if isinstance(node, ast.TypeAlias) and node.name.id == "_OpId"
    )
    assert list(ast.literal_eval(alias.value.slice)) == names
    aliases = next(
        node
        for node in module.body
        if isinstance(node, ast.TypeAlias) and node.name.id == "_OpAlias"
    )
    assert list(ast.literal_eval(aliases.value.slice)) == [
        alias for row in Tensor.op_registry() for alias in row["aliases"]
    ]
    options = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "_InferOptions"
    )
    keys = {
        field.target.id for field in options.body if isinstance(field, ast.AnnAssign)
    }
    for entry in Tensor.op_registry():
        assert set(entry["parameters"]) <= keys, entry["name"]


@pytest.mark.parametrize("dtype", DTYPES)
def test_supported_ops(dtype):
    x = Tensor.ones((2, 2), dtype=dtype)
    names = x.supported_ops()
    assert names == [op for op in Tensor.op_names() if x.supports(op)]
    assert {"add", "sub", "mul", "div", "neg", "abs", "argmax", "eq"} <= set(names)
    assert ("addmm" in names) == (dtype in ("float32", "float64"))
    assert x.supported_ops("int32") == [
        op for op in Tensor.op_names() if x.supports(op, "int32")
    ]
    with pytest.raises(ValueError):
        x.supports("Add")


@pytest.mark.parametrize("dtype", DTYPES)
def test_capabilities_copy_and_sync(dtype):
    x = Tensor.ones((4, 6), dtype=dtype).transpose(0, 1)[1::2]
    for op in ("copy", "cast", "index_select", "sum", "mask_fill", "pad"):
        assert x.supports(op)
    for op in ("matmul", "log_sum_exp"):
        assert x.supports(op) == ("float" in dtype)
    assert x.supports("matmul", "float32")
    assert not x.supports("matmul", dtype="int64")
    assert x.to_device("cpu").same_storage(x)
    y = x.copy_to("cpu")
    assert y.synchronize() is None
    assert y.is_contiguous() and not y.same_storage(x)
    assert y.dtype == dtype
    assert y.storage_bytes == x.logical_bytes
    np.testing.assert_array_equal(y.astype("float32").numpy(), np.ones((3, 4)))


@pytest.mark.parametrize("dtype", DTYPES)
def test_typed_fills_and_strided_masks(dtype):
    x = Tensor([[1, 2, 3]], dtype="uint8").astype(dtype)
    mask = Tensor([[0, 1], [1, 0], [255, 1]], dtype="uint8").transpose(0, 1)
    fill = 1.5 if "float" in dtype else 7
    result = x.mask_fill(mask, fill)
    assert result.dtype == dtype
    expected = np.where(mask.numpy(), fill, [[1, 2, 3]])
    np.testing.assert_array_equal(result.astype("float32").numpy(), expected)
    for y in [x.pad_constant([(1, 2)], fill), x.pad([(1, 2)], value=fill)]:
        assert y.dtype == dtype
        np.testing.assert_array_equal(
            y.astype("float32").numpy(), [[fill, 1, 2, 3, fill, fill]]
        )
    np.testing.assert_array_equal(
        x.pad([(1, 1)], "reflect").astype("float32").numpy(), [[2, 1, 2, 3, 2]]
    )


@pytest.mark.parametrize("mode", ["constant", "edge", "reflect"])
def test_padding_matches_numpy(mode):
    data = np.arange(120, dtype=np.float32).reshape(4, 5, 6)
    x = Tensor.from_numpy(data)
    for view in [
        x,
        x[1:, :, 1::2],
        x.transpose(0, 2),
        x[:1].broadcast_to((4, 5, 6)),
        x.unfold(1, 3, 1),
    ]:
        array = view.numpy()
        for widths in [
            [(1, 2)],
            [(2, 1), (1, 0)],
            [(1, 0), (0, 0), (0, 0)],
            [(1, 1)] * view.ndim,
        ]:
            full = [(0, 0)] * (view.ndim - len(widths)) + widths
            options = {"value": -2.25} if mode == "constant" else {}
            reference = {"constant_values": -2.25} if mode == "constant" else {}
            result = view.pad(widths, mode, **options)
            np.testing.assert_array_equal(
                result.numpy(), np.pad(array, full, mode, **reference)
            )
            assert result.is_contiguous() and not result.same_storage(x)
        assert view.pad([], mode).same_storage(view)
    np.testing.assert_array_equal(
        x.pad_with_zeros(1, 1, 2).numpy(), np.pad(data, [(0, 0), (1, 2), (0, 0)])
    )
    np.testing.assert_array_equal(
        x.pad_with_same(0, 5, 1).numpy(), np.pad(data, [(5, 1), (0, 0), (0, 0)], "edge")
    )


def test_special_values_empty_axes_and_exact_int64():
    x = Tensor([[np.nan, np.inf, -np.inf]], dtype="float32")
    mask = Tensor([0, 1, 0], dtype="uint8")
    np.testing.assert_array_equal(
        x.mask_fill(mask, -np.inf).numpy(), [[np.nan, -np.inf, -np.inf]]
    )
    big = 2**63 - 1
    integers = Tensor([1, 2, 3], dtype="int64")
    assert integers.mask_fill(mask, big).numpy().tolist() == [1, big, 3]
    assert integers.pad([(1, 0)], value=big).numpy().tolist() == [big, 1, 2, 3]
    empty = Tensor.zeros((0, 3))
    assert empty.mask_fill(mask, 5).shape == (0, 3)
    np.testing.assert_array_equal(
        empty.pad([(1, 2), (0, 0)], value=5).numpy(), np.full((3, 3), 5)
    )
    assert empty.pad([(1, 1)], "reflect").shape == (0, 5)


def test_invalid_arguments():
    x = Tensor.ones((2, 3), dtype="uint8")
    with pytest.raises(ValueError, match="dtype"):
        x.mask_fill(Tensor.ones((2, 3)), 7)
    with pytest.raises(ValueError, match="broadcast"):
        x.mask_fill(Tensor.ones((4,), dtype="uint8"), 7)
    with pytest.raises(OverflowError):
        x.mask_fill(x, 256)
    with pytest.raises(OverflowError):
        x.pad_constant([(1, 0)], -1)
    with pytest.raises(ValueError, match="padding pairs"):
        x.pad([(1, 0)] * 3)
    for mode in ["reflect", "edge"]:
        with pytest.raises(ValueError, match="padding"):
            x[:, :0].pad([(1, 0)], mode)
        with pytest.raises(ValueError, match="value"):
            x.pad([(1, 0)], mode, value=2)
    with pytest.raises(ValueError, match="reflect"):
        x.pad([(3, 0)], "reflect")
    with pytest.raises(ValueError, match="mode"):
        x.pad([(0, 1)], "invalid")
    with pytest.raises(ValueError, match="unknown backend operation"):
        x.supports("invalid")
    with pytest.raises(ValueError, match="device"):
        x.copy_to("unknown")


def test_validate_for_storage_uses_element_offsets():
    x = Tensor.ones((3, 4), dtype="float64")
    view = x[1:, 1:3]
    assert view.validate_for_storage(11) is None
    with pytest.raises(ValueError, match="out of bounds"):
        view.validate_for_storage(10)
    assert x[:0].validate_for_storage(0) is None


def test_operation_schema_registry():
    for name, family, method in Tensor.op_definitions():
        schema = Tensor.op_schema(name)
        assert (schema["family"], schema["method"]) == (family, method)
        low, high = schema["min_inputs"], schema["max_inputs"]
        assert Tensor.op_accepts_inputs(name, low)
        if low:
            assert not Tensor.op_accepts_inputs(name, low - 1)
        if high is None:
            assert Tensor.op_accepts_inputs(name, low + 100)
        else:
            assert Tensor.op_accepts_inputs(name, high)
            assert not Tensor.op_accepts_inputs(name, high + 1)
    with pytest.raises(ValueError):
        Tensor.op_schema("unknown_op")


def test_operation_schema_signatures():
    assert Tensor.op_schema("conv2d") == {
        "family": "spatial",
        "method": "Tensor::conv2d",
        "kind": "kernel",
        "min_inputs": 2,
        "max_inputs": 3,
        "output": "tensor",
        "parameters": ["options"],
    }
    assert Tensor.op_schema("cat")["max_inputs"] is None
    assert Tensor.op_schema("zeros")["max_inputs"] == 0
    assert Tensor.op_schema("quantize_dynamic")["output"] == "triple"
    assert Tensor.op_schema("swap")["kind"] == "in_place"
    assert Tensor.op_schema("add_scalar")["kind"] == "kernel"
    assert Tensor.op_schema("atan2_scalar")["kind"] == "composite"


def test_kernel_definitions_and_inverse_capabilities():
    x = Tensor.ones((1,))
    kernels = dict(x.kernel_definitions())
    assert list(kernels) == [
        op
        for op in Tensor.op_names()
        if Tensor.op_schema(op)["kind"] not in {"view", "composite"}
    ]
    assert kernels["matmul"] == ["bfloat16", "float16", "float32", "float64"]
    assert kernels["axpy"] == ["float32", "float64"]
    assert kernels["logical_and"] == ["uint8"]
    assert x.supported_dtypes("broadcast_matmul") == kernels["matmul"]
    assert set(x.supported_dtypes("transpose")) == set(DTYPES)
    for op in Tensor.op_names():
        types = x.supported_dtypes(op)
        assert len(types) == len(set(types))
        assert set(types) == {dtype for dtype in DTYPES if x.supports(op, dtype)}
        if op in kernels:
            assert kernels[op] == types
    with pytest.raises(ValueError):
        x.supported_dtypes("unknown_op")


def test_registry_capabilities_and_signatures():
    rows = Tensor.op_registry()
    assert [row["name"] for row in rows] == Tensor.op_names()
    assert [r["name"] for r in rows if r["can_apply"]] == Tensor.apply_ops()
    assert [
        r["name"] for r in rows if r["can_apply_exclusive"]
    ] == ExclusiveTensor.apply_ops()
    x = Tensor.ones((1,))
    kernels = dict(x.kernel_definitions())
    for row in rows:
        name = row["name"]
        assert row == Tensor.op_info(name, device="cpu")
        schema = Tensor.op_schema(name)
        assert {k: row[k] for k in schema} == schema
        assert row["has_kernel"] == (name in kernels)
        assert row["supported_dtypes"] == x.supported_dtypes(name)
    for dtype in DTYPES:
        assert [r["name"] for r in Tensor.op_registry(dtype=dtype)] == x.supported_ops(
            dtype
        )
    with pytest.raises(ValueError):
        Tensor.op_info("missing")
    with pytest.raises(ValueError):
        Tensor.op_registry(device="missing")
    with pytest.raises(ValueError):
        Tensor.op_registry(dtype="missing")


def test_kernel_function_bindings():
    rows = {row["name"]: row for row in Tensor.op_registry()}
    for row in rows.values():
        assert (row["kernel_signature"] is not None) == row["has_kernel"]
        assert row["function_bound"] == row["uses_kernel_dispatch"] == row["has_kernel"]
    assert {r["kernel_signature"] for r in rows.values() if r["has_kernel"]} == {
        "point",
        "axis",
        "reduction",
        "structured",
        "factory",
        "exclusive",
        "join",
    }
    assert rows["cumsum"]["function_bound"]
    for name in (
        "cumsum",
        "cumprod",
        "cummin",
        "cummax",
        "softmax",
        "log_softmax",
        "masked_softmax",
    ):
        assert rows[name]["kernel_signature"] == "axis", name
    for name in ("where_cond", "powi", "leaky_relu", "add_scalar"):
        assert rows[name]["kernel_signature"] == "point", name
    for name in ("mean_all", "sum_dims", "var_mean_dims", "argmin", "log_sum_exp"):
        assert rows[name]["kernel_signature"] == "reduction", name
    assert rows["matmul"]["kernel_signature"] == "structured"
    assert rows["add"]["kernel_signature"] == "point"
    assert rows["sum"]["kernel_signature"] == "reduction"
    for row in rows.values():
        if row["kind"] == "factory":
            assert row["kernel_signature"] == "factory", row["name"]
        elif row["kind"] == "in_place":
            assert row["kernel_signature"] == "exclusive", row["name"]
    assert rows["histogram"]["kernel_signature"] == "structured"


def test_structured_kernel_routes():
    for name in (
        "broadcast_matmul",
        "cat",
        "stack",
        "index_select",
        "embedding",
        "gather",
        "scatter",
        "scatter_add",
        "index_add",
        "flip",
    ):
        entry = Tensor.op_info(name)
        assert entry["kind"] == "kernel", name
        assert entry["has_kernel"] and entry["uses_kernel_dispatch"], name
        assert entry["can_apply"], name
        expected = "join" if name in {"cat", "stack"} else "structured"
        assert entry["kernel_signature"] == expected, name

    x = Tensor.arange(6, dtype="int32").reshape((2, 3)).transpose(0, 1)
    y = Tensor.apply("flip", [x], dims=(0, -2))
    np.testing.assert_array_equal(y.numpy(), x.numpy())
    assert not y.same_storage(x)
    assert Tensor.infer("flip", [x.spec()], dims=(0, -2))["tensors"] == [y.spec()]


def test_op_aliases_share_one_definition_and_binding():
    x = Tensor.ones((1, 2))
    for name, aliases, kwargs in [
        ("cast", ["to_dtype", "astype"], {"dtype": "float64"}),
        ("broadcast_as", ["expand", "broadcast_to"], {"shape": (3, 2)}),
    ]:
        info = Tensor.op_info(name)
        assert info["aliases"] == aliases
        expected = Tensor.apply(name, [x], **kwargs)
        for alias in aliases:
            assert alias not in Tensor.op_names()
            assert Tensor.op_info(alias) == info
            assert x.supports(alias)
            assert Tensor.infer(alias, [x.spec()], **kwargs) == Tensor.infer(
                name, [x.spec()], **kwargs
            )
            actual = Tensor.apply(alias, [x], **kwargs)
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())
