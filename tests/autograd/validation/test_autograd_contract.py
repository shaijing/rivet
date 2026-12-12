"""Check Rivet and optional PyTorch references against the shared contract."""

import json
from pathlib import Path

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, Pullback, grad, value_and_grad, vjp

CASES = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "crates/rivet-core/tests/fixtures/autograd_contract.json"
    ).read_text()
)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_forward_values_and_analytic_gradients(dtype):
    x = Tensor(CASES["x"], dtype=dtype)
    energy = CASES["energy"]
    loss = x.square().sum()
    assert loss.shape == tuple(energy["shape"]) == ()
    assert loss.dtype == dtype
    assert loss.numpy().item() == energy["value"]
    dx = 2 * x.numpy()
    np.testing.assert_array_equal(dx, energy["grad"])

    square = CASES["square_vjp"]
    np.testing.assert_array_equal(x.square().numpy(), square["value"])
    for entry in square["pullbacks"]:
        np.testing.assert_array_equal(dx * entry["seed"], entry["grad"])

    z = x * x
    shared = CASES["shared_subexpression"]
    assert (z + z).sum().numpy().item() == shared["value"]
    np.testing.assert_array_equal(2 * dx, shared["grad"])


@pytest.mark.parametrize("case", CASES["seeds"])
def test_seed_contract(case):
    # The abstract device "other" exercises the metadata rule without a GPU.
    if case["seed"] is None:
        valid = case["output"] == []
    else:
        valid = (
            case["seed"] == case["output"]
            and case.get("seed_dtype", "float32") == "float32"
            and case.get("seed_device", "cpu") == "cpu"
        )
    assert case["error"] == (None if valid else "SeedMismatch")

    if case.get("seed_device") == "other":
        return
    x = Tensor.ones(case["output"], dtype="float32").require_grad()
    seed = (
        None
        if case["seed"] is None
        else Tensor.ones(case["seed"], dtype=case.get("seed_dtype", "float32"))
    )
    if valid:
        x.backward(seed=seed)
        np.testing.assert_array_equal(x.grad.numpy(), x.detach().numpy())
    else:
        with pytest.raises(AutogradError) as caught:
            x.backward(seed=seed)
        assert caught.value.kind == case["error"]
        assert x.grad is None


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_leaf_snapshots_and_shared_paths(dtype):
    x = Tensor(CASES["x"], dtype=dtype).require_grad()
    slots = CASES["energy"]["backward"]
    assert x.grad is slots["initial"] is None
    loss = x.square().sum()
    assert loss.backward(retain_graph=True) is None
    first = x.grad
    assert first.dtype == dtype and not first.requires_grad
    assert first.numpy().tolist() == slots["first"]
    loss.backward()
    assert x.grad.numpy().tolist() == slots["second"]
    x.zero_grad()
    assert x.grad is slots["after_zero_grad"] is None
    assert first.numpy().tolist() == slots["first_snapshot_after_clear"]

    z = x * x
    (z + z).sum().backward()
    assert x.grad.numpy().tolist() == CASES["shared_subexpression"]["grad"]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_scalar_transforms_preserve_caller_slots(dtype):
    x = Tensor(CASES["x"], dtype=dtype).require_grad()
    energy = CASES["energy"]
    expected = energy["functional"]
    x.backward(Tensor(expected["caller_grad_before"], dtype=dtype))
    calls = 0

    def f(t):
        nonlocal calls
        calls += 1
        assert t.is_leaf and t.grad is None
        return t.square().sum()

    gradient = grad(f)
    assert gradient(x).numpy().tolist() == energy["grad"]
    assert gradient(x).numpy().tolist() == energy["grad"]
    value, dx = value_and_grad(f)(x)
    assert calls == 3 * energy["forward_calls_per_transform"]
    assert value.item() == energy["value"] and dx.numpy().tolist() == energy["grad"]
    assert dx.dtype == value.dtype == dtype
    assert not value.requires_grad and not dx.requires_grad
    constant = grad(lambda _: Tensor.ones((), dtype=dtype))(x)
    detached = grad(lambda t: t.detach().sum())(x)
    assert constant.numpy().tolist() == expected["constant_grad"]
    assert detached.numpy().tolist() == expected["detached_grad"]
    assert x.grad.numpy().tolist() == expected["caller_grad_after"]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_reusable_pullback_and_shared_parameter(dtype):
    calls = 0

    def square(t):
        nonlocal calls
        calls += 1
        return t.square()

    x = Tensor(CASES["x"], dtype=dtype)
    expected = CASES["square_vjp"]
    value, pullback = vjp(square, x)
    assert isinstance(pullback, Pullback)
    assert value.numpy().tolist() == expected["value"]
    for entry in expected["pullbacks"]:
        seed = Tensor(entry["seed"], dtype=dtype).require_grad()
        dx = pullback(seed)
        assert not dx.requires_grad and seed.grad is None
        assert dx.numpy().tolist() == entry["grad"]
    assert calls == expected["forward_calls_total"] == 1
    combined = grad(lambda t: (t * t).sum())(x)
    assert combined.numpy().tolist() == CASES["arguments"]["same_position_used_twice"]


def test_reference_leaf_accumulation_and_functional_isolation():
    torch = pytest.importorskip("torch")
    energy = CASES["energy"]
    slots = energy["backward"]
    x = torch.tensor(CASES["x"], dtype=torch.float64, requires_grad=True)
    assert x.grad is slots["initial"] is None
    loss = x.square().sum()
    loss.backward(retain_graph=True)
    first = x.grad.clone()
    assert first.tolist() == slots["first"]
    loss.backward()
    assert x.grad.tolist() == slots["second"]
    x.grad = None
    assert x.grad is slots["after_zero_grad"] is None
    assert first.tolist() == slots["first_snapshot_after_clear"]

    expected = energy["functional"]
    x.grad = x.new_tensor(expected["caller_grad_before"])
    calls = 0

    def f(t):
        nonlocal calls
        calls += 1
        return t.square().sum()

    gradient = torch.func.grad(f)
    assert gradient(x).tolist() == energy["grad"]
    assert gradient(x).tolist() == energy["grad"]
    dx, value = torch.func.grad_and_value(f)(x)
    assert calls == 3 * energy["forward_calls_per_transform"] == 3
    assert dx.tolist() == energy["grad"]
    assert value.item() == energy["value"]
    assert (
        torch.func.grad(lambda t: t.new_ones(()))(x).tolist()
        == expected["constant_grad"]
    )
    assert (
        torch.func.grad(lambda t: t.detach().sum())(x).tolist()
        == expected["detached_grad"]
    )
    assert x.grad.tolist() == expected["caller_grad_after"]


def test_reference_reusable_pullback_and_argument_positions():
    torch = pytest.importorskip("torch")
    x = torch.tensor(CASES["x"], dtype=torch.float64)
    calls = 0

    def square(t):
        nonlocal calls
        calls += 1
        return t.square()

    expected = CASES["square_vjp"]
    value, pullback = torch.func.vjp(square, x)
    assert value.tolist() == expected["value"]
    for entry in expected["pullbacks"]:
        (dx,) = pullback(x.new_tensor(entry["seed"]))
        assert dx.tolist() == entry["grad"]
    assert calls == expected["forward_calls_total"] == 1

    def dot(a, b):
        return (a * b).sum()

    args = CASES["arguments"]
    separate = torch.func.grad(dot, argnums=(0, 1))(x, x)
    assert [a.tolist() for a in separate] == args["same_handle_two_positions"]
    combined = torch.func.grad(lambda t: dot(t, t))(x)
    assert combined.tolist() == args["same_position_used_twice"]
    reordered = torch.func.grad(lambda a, b: dot(a, a), argnums=(1, 0))(x, x)
    assert [a.tolist() for a in reordered] == args["second_unused_argnums_1_0"]
