"""Forward history, export boundaries and recording mode."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor, linalg
from rivet.autograd import AutogradError, enable_grad, is_grad_enabled, no_grad


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_leaf_alias_history_and_detach(dtype):
    original = Tensor([2.0, -3.0], dtype=dtype)
    x = original.require_grad()
    assert x.same_storage(original)
    assert x.requires_grad and x.is_leaf
    assert not original.requires_grad and not original.is_leaf
    assert x.require_grad().is_leaf and Tensor(x).is_leaf
    assert x.grad is None and x.zero_grad() is None
    assert original.grad is None

    for y in [x + original, original + x, original * x, x * x, x.square(), x.sum()]:
        assert y.requires_grad and not y.is_leaf
        assert y.grad is None
    loss = x.square().sum()
    assert loss.shape == ()
    with pytest.raises(AutogradError) as caught:
        loss.require_grad()
    assert caught.value.kind == "InvalidLeaf"
    assert caught.value.op == "require_grad"
    assert caught.value.dtype == dtype
    detached = loss.detach()
    assert detached.same_storage(loss)
    assert not detached.requires_grad and not detached.is_leaf
    assert detached.item() == 13
    assert detached.require_grad().is_leaf
    assert loss.requires_grad and not loss.is_leaf


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_global_sum_keeps_forward_values_in_every_mode(dtype):
    values = np.arange(36, dtype=dtype).reshape(2, 3, 6) / 7
    inputs = [
        Tensor(-0.0, dtype=dtype),
        Tensor.from_numpy(values.ravel()),
        Tensor.from_numpy(values).transpose(0, 2),
        Tensor.from_numpy(values)[:, :, ::2],
        Tensor.zeros((0, 2), dtype=dtype),
    ]
    for plain in inputs:
        x = plain.require_grad()
        total = x.sum()
        assert total.requires_grad and not total.is_leaf
        assert total.dtype == dtype and total.shape == ()
        with no_grad():
            untracked = x.sum()
        assert not untracked.requires_grad
        expected = plain.sum().numpy().tobytes()
        assert (
            total.detach().numpy().tobytes() == untracked.numpy().tobytes() == expected
        )


@pytest.mark.parametrize("dtype", ["uint8", "int64", "float16", "bfloat16"])
def test_invalid_leaf_reports_dtype(dtype):
    x = Tensor.ones((1,), dtype=dtype)
    with pytest.raises(AutogradError) as caught:
        x.require_grad()
    assert caught.value.kind == "InvalidLeaf"
    assert caught.value.dtype == dtype
    assert caught.value.reason


def test_snapshots_only_retain_values_needed_by_the_rule():
    x = Tensor.ones((2,)).require_grad()
    constant = Tensor.ones((2,))
    added = constant + x
    assert added.requires_grad and constant.is_uniquely_owned()
    product = x * constant
    assert not constant.is_uniquely_owned()
    branch = product + product
    del product
    assert not constant.is_uniquely_owned()
    del branch
    assert constant.is_uniquely_owned()


def test_context_reentry_exceptions_and_threads():
    scope = no_grad()
    assert is_grad_enabled()
    x = Tensor.ones((2,)).require_grad()

    def worker():
        return is_grad_enabled(), x.square().requires_grad

    with pytest.raises(LookupError), scope:
        assert not is_grad_enabled()
        with scope:
            assert not x.square().requires_grad
            with enable_grad():
                assert is_grad_enabled() and x.square().requires_grad
            assert not is_grad_enabled()
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(worker).result() == (True, True)
        assert not is_grad_enabled()
        raise LookupError("leave this scope")
    assert is_grad_enabled() and x.requires_grad
    with scope:
        assert not is_grad_enabled()
    assert is_grad_enabled()


def test_no_grad_discards_history_for_shortcuts_and_kernels():
    x = Tensor.ones((2, 3)).require_grad()
    with no_grad():
        aliases = [
            Tensor(x),
            x.to_device("cpu"),
            x.astype(x.dtype),
            x.contiguous(),
            x.narrow(0, 0, 2),
            x.reshape(x.shape),
            x.sum([]),
        ]
        for y in aliases:
            assert y.same_storage(x)
            assert not y.requires_grad
        for y in (x * x, x + x, x.square(), x.sum(), x.exp(), x.transpose(0, 1)):
            assert not y.requires_grad
    assert x.is_leaf and (x * x).requires_grad


def test_export_requires_explicit_detach_even_inside_no_grad(tmp_path):
    x = Tensor([2.0]).require_grad().sum()
    path = tmp_path / "values"
    for export in [
        x.item,
        lambda: bool(x),
        x.numpy,
        lambda: np.asarray(x),
        lambda: x.__dlpack__(copy=True),
        lambda: np.from_dlpack(x),
        lambda: x.write_npy(path),
        lambda: Tensor.write_npz(path, {"a": x.detach(), "b": x}),
        lambda: Tensor.write_safetensors(path, {"a": x.detach(), "b": x}),
    ]:
        with pytest.raises(AutogradError) as caught:
            export()
        assert caught.value.kind == "BackwardUnsupported"
        assert "detach" in caught.value.reason
        with no_grad(), pytest.raises(AutogradError):
            export()
    assert not path.exists()
    value = x.detach()
    assert value.item() == 2 and bool(value)
    assert np.asarray(value).item() == np.from_dlpack(value).item() == 2
    value.write_npy(path)
    assert Tensor.read_npy(path).item() == 2


def test_unsupported_input_positions_and_capabilities():
    x = Tensor.ones((2, 2)).require_grad()
    plain = x.detach()
    for op in (
        "add",
        "mul",
        "square",
        "sum_all",
        "sum",
        "mean",
        "matmul",
        "dot",
        "mv",
        "transpose",
        "reshape",
        "copy_to",
        "broadcast_div",
        "neg",
    ):
        assert x.supports(op)
        assert x.supports_backward(op)
        assert x.supports_backward(op, "float64")
        assert not x.supports_backward(op, "float16")
        assert not x.supports_backward(op, "uint8")
    assert not x.supports_backward("floor", "float64")
    assert (x + 1).requires_grad
    assert (plain @ x).requires_grad
    assert linalg.matmul(np.ones((2, 2), dtype="float32"), x).requires_grad
    with pytest.raises(ValueError):
        x.supports_backward("unregistered")
    with pytest.raises(ValueError):
        x.supports_backward("matmul", "invalid")
    for call in [
        lambda: x.floor(),
        lambda: x.sign(),
        lambda: x.sqrt().floor(),
    ]:
        with pytest.raises(AutogradError) as caught:
            call()
        assert caught.value.kind == "BackwardUnsupported"
        assert caught.value.dtype == "float32"
    assert x.max().requires_grad and x.sqrt().max().requires_grad
    assert not (x > 0).requires_grad
    assert not x.ones_like().requires_grad
