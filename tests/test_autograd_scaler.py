"""Fixed and dynamic loss scaling across accumulated optimizer steps."""

import json
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, LossScaler, grad, is_grad_enabled


def test_scaled_microbatches_are_unscaled_once_per_update():
    p = Tensor([1.0, -2.0], dtype="float32").require_grad()
    scaler = LossScaler.dynamic(8.0, growth_interval=2)
    for coefficient in (2.0, -1.0, 3.0):
        scaler.scale((p.square() * coefficient).sum()).backward()
    old = p.grad
    np.testing.assert_array_equal(old.numpy(), [64.0, -128.0])
    observed = []

    def update(gradients):
        assert not is_grad_enabled() and scaler.get_scale() == 8.0
        assert not gradients[0].requires_grad
        observed.append(gradients[0])

    assert scaler.step(p.grad, update)
    assert scaler.state_dict()["growth_tracker"] == 1
    np.testing.assert_array_equal(observed[0].numpy(), [8.0, -16.0])
    p.zero_grad()
    np.testing.assert_array_equal(old.numpy(), [64.0, -128.0])
    scaler.scale(p.sum()).backward()
    assert scaler.step([p.grad], update)
    assert scaler.get_scale() == 16.0
    np.testing.assert_array_equal(observed[1].numpy(), [1.0, 1.0])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("dynamic", [True, False])
def test_nonfinite_gradients_skip_every_parameter(value, dynamic):
    scaler = LossScaler(16.0, dynamic=dynamic, growth_interval=4)
    first = Tensor(3.0)
    second = Tensor([[2.0, value], [3.0, 4.0]]).t()
    before = scaler.state_dict()
    assert not scaler.all_finite([first, second])
    assert scaler.all_finite(second[0])
    assert not scaler.step([first, second], lambda _: pytest.fail("must skip"))
    assert scaler.get_scale() == (8.0 if dynamic else 16.0)
    assert scaler.state_dict()["growth_tracker"] == 0
    if not dynamic:
        assert before == scaler.state_dict()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_post_unscale_overflow_subnormal_and_signed_zero(dtype):
    tiny = float(np.finfo(dtype).smallest_subnormal)
    largest = float(np.finfo(dtype).max)
    scaler = LossScaler.fixed(tiny)
    g = Tensor([tiny, -tiny, -0.0], dtype=dtype)
    result = scaler.unscale(g).numpy()
    np.testing.assert_array_equal(result, [1.0, -1.0, 0.0])
    assert np.signbit(result[-1])
    scaler = LossScaler.dynamic(0.5, growth_interval=1)
    scaled = Tensor(largest, dtype=dtype)
    assert scaler.all_finite(scaled)
    assert not scaler.all_finite(scaler.unscale(scaled))
    assert not scaler.step(scaled, lambda _: pytest.fail("overflow on division"))
    assert scaler.get_scale() == 0.25
    assert scaler.step(Tensor.zeros((0, 3), dtype=dtype), lambda _: None)
    assert scaler.get_scale() == 0.5
    s = LossScaler.dynamic(largest, growth_interval=1)
    assert s.step(scaled, lambda _: None)
    assert s.get_scale() == largest


def test_restore_roundtrip_and_invalid_configuration_preserve_state():
    scaler = LossScaler(8.0, growth_factor=4.0, backoff_factor=0.25, growth_interval=2)
    assert scaler.step(Tensor(2.0), lambda _: None)
    snapshot = json.loads(json.dumps(scaler.state_dict()))
    restored = LossScaler.from_state_dict(snapshot)
    assert restored.step(Tensor(3.0), lambda _: None)
    assert restored.get_scale() == 32.0
    restored.load_state_dict(snapshot)
    for changes in [
        {"scale": 0.0},
        {"scale": np.nan},
        {"growth_tracker": 2},
        {"dynamic": False},
        {"growth_interval": 0},
        {"backoff_factor": 1.0},
        {"growth_factor": 1.0},
        {"extra": 42},
    ]:
        with pytest.raises(ValueError):
            restored.load_state_dict({**snapshot, **changes})
        assert restored.state_dict() == snapshot
    snapshot["scale"] = -1.0
    assert restored.state_dict() == scaler.state_dict()
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            LossScaler.fixed(bad)
    for scale in (1e-300, 1e300):
        s = LossScaler(scale)
        with pytest.raises(ValueError, match="float32"):
            s.step(Tensor(1.0, dtype="float32"), lambda _: pytest.fail("invalid scale"))
        assert s.get_scale() == scale


def test_callback_exception_reentrant_calls_and_thread_isolation():
    scaler = LossScaler(4.0, growth_interval=1)
    before = scaler.state_dict()
    error = LookupError("update failed")

    def bad(_):
        assert scaler.state_dict() == before
        with pytest.raises(RuntimeError, match="in progress"):
            scaler.step(Tensor(3.0), lambda _: None)
        raise error

    with pytest.raises(LookupError) as exc:
        scaler.step(Tensor(4.0), bad)
    assert (
        exc.value is error
        and traceback.extract_tb(error.__traceback__)[-1].name == "bad"
    )
    assert is_grad_enabled() and scaler.state_dict() == before
    entered = threading.Event()
    release = threading.Event()

    def update(_):
        entered.set()
        assert release.wait(10)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(scaler.step, Tensor(4.0), update)
        try:
            assert entered.wait(10)
            assert scaler.state_dict() == before
            with pytest.raises(RuntimeError, match="in progress"):
                scaler.load_state_dict(before)
        finally:
            release.set()
        assert pending.result()
    assert scaler.get_scale() == 8.0


def test_no_invalid_step_advances_growth_tracker():
    scaler = LossScaler()
    before = scaler.state_dict()
    with pytest.raises(ValueError):
        scaler.step([], lambda _: None)
    with pytest.raises(TypeError):
        scaler.step(Tensor(1.0), None)
    for dtype in ["uint8", "float16", "bfloat16"]:
        bad = Tensor.ones((2,), dtype=dtype)
        with pytest.raises(AutogradError) as exc:
            scaler.step([Tensor(float("nan")), bad], lambda _: None)
        assert exc.value.kind == "BackwardUnsupported"
    assert scaler.state_dict() == before


def test_dynamic_cpu_training_matches_torch():
    torch = pytest.importorskip("torch")
    t = torch.tensor(2.0, requires_grad=True, dtype=torch.float32)
    optimizer = torch.optim.SGD([t], lr=0.125)
    ref = torch.amp.GradScaler("cpu", init_scale=8.0, growth_interval=2)
    scaler = LossScaler(8.0, growth_interval=2)
    x = Tensor(2.0, dtype="float32").require_grad()

    def apply(gradients):
        nonlocal x
        x = (x - 0.125 * gradients[0]).require_grad()

    for coefficient in [1.0, 2.0, float("nan"), -1.0, float("inf"), 1.0, 1.0]:
        optimizer.zero_grad()
        ref.scale(t.square() * coefficient).backward()
        ref.step(optimizer)
        ref.update()
        x.zero_grad()
        scaler.scale(x.square() * coefficient).backward()
        applied = scaler.step(x.grad, apply)
        assert applied == np.isfinite(coefficient)
        assert x.detach().item() == t.detach().item()
        assert scaler.get_scale() == ref.get_scale()


def test_scaled_derivative_and_curvature_against_jax_and_finite_difference():
    jax = pytest.importorskip("jax")
    scaler = LossScaler.fixed(32.0)
    x = Tensor(1.25, dtype="float64")

    def f(z):
        return scaler.scale(z.square() * z)

    df = grad(f)
    d2 = grad(df)
    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        derivative = jax.grad(lambda t: 32.0 * t * t * t)
        np.testing.assert_allclose(df(x).item(), derivative(1.25), rtol=1e-12)
        np.testing.assert_allclose(d2(x).item(), jax.grad(derivative)(1.25), rtol=1e-12)
    for h in (1e-5, 1e-6):
        for value, d in [(f, df), (df, d2)]:
            np.testing.assert_allclose(
                d(x).item(), (value(x + h) - value(x - h)).item() / (2 * h), rtol=1e-8
            )


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_scaled_mixed_precision_master_gradient_stays_float32(dtype):
    from rivet.autograd import MixedPrecision, autocast

    policy = MixedPrecision(dtype)
    w = policy.master_parameter(Tensor([[2.0], [1.0]], dtype=dtype))
    x = Tensor([[1.0, 2.0]], dtype=dtype)
    scaler = LossScaler()
    with autocast(dtype):
        loss = (x @ w).square().sum()
    scaler.scale(loss).backward()
    assert w.dtype == w.grad.dtype == loss.dtype == "float32"
    np.testing.assert_array_equal(w.grad.numpy(), [[524288.0], [1048576.0]])
    updates = []
    assert scaler.step(w.grad, updates.extend)
    np.testing.assert_array_equal(updates[0].numpy(), [[8.0], [16.0]])
