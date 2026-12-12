"""Native program execution, specialization, derivative composition and AOT."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    CompiledProgram,
    Tangent,
    TensorSpec,
    grad,
    jit,
    jvp,
    linearize_symbolic,
    make_ir,
    vjp,
    vmap,
)


def scalar(value):
    return Tensor(value, dtype="float64")


def test_fused_executable_from_abstract_shapes_and_object_export():
    calls = []

    def model(x):
        calls.append(1)
        return -x.sin().cos().exp().tanh()

    spec = TensorSpec((3, 4))
    program = make_ir(model, spec)
    executable = program.compile()
    assert isinstance(executable, CompiledProgram)
    assert executable.program.input_specs == (spec,)
    assert executable.program.output_specs == spec
    assert executable.loop_count == 1
    assert executable.scratch_bytes == 0
    assert "rivet_run" in executable.source
    data = np.arange(20.0).reshape(4, 5) / 8
    x = Tensor.from_numpy(data)[:, 1:4].t()
    assert not x.is_contiguous()
    y = executable(x)
    expected = -np.tanh(np.exp(np.cos(np.sin(data[:, 1:4].T))))
    np.testing.assert_allclose(y.numpy(), expected, rtol=2e-13, atol=1e-14)
    np.testing.assert_allclose(y.numpy(), program(x).numpy(), rtol=2e-13)
    obj = executable.export_object()
    assert isinstance(obj, bytes) and obj.startswith(b"\x7fELF") and b"rivet_run" in obj
    assert calls == [1]


def test_signature_cache_static_control_and_recompilation():
    calls = []

    @jit(static_argnums=(1,))
    def model(x, normalize):
        calls.append((x.shape, x.dtype, normalize))
        return x.mean() if normalize else x.sum()

    x = Tensor([1.0, 3.0], dtype="float64")
    assert model.cache_size == 0
    first = model.lower(TensorSpec((2,)), True)
    assert model.cache_size == 1 and first(x, True).item() == 2
    assert model(x, True).item() == 2 and model(x * 2, True).item() == 4
    model.lower(x, True)
    assert model.cache_size == len(calls) == 1
    assert model(x, False).item() == 4
    assert model(x.astype("float32"), True).item() == 2
    assert model(Tensor([4.0]), True).item() == 4
    assert model.cache_size == len(calls) == 4
    with pytest.raises(ValueError, match="static"):
        first(x, False)
    with pytest.raises((ValueError, TypeError)):
        first(Tensor(3.0), True)
    with pytest.raises((ValueError, TypeError)):
        first(x.astype("float32"), True)
    with pytest.raises((ValueError, TypeError)):
        model(x, scalar(1))
    model.clear_cache()
    assert model.cache_size == 0 and first(x, True).item() == 2
    assert model(x, True).item() == 2
    assert model.cache_size == 1 and len(calls) == 5


def test_static_nested_metadata_exact_types_and_empty_result_axes():
    @jit
    def f(tree):
        x = tree["x"]
        scale = tree["scale"]
        return {"field": x * scale, "label": type(scale).__name__}

    x = Tensor.zeros((2, 0, 3), dtype="float64")
    y = f({"x": x, "scale": 1})
    z = f({"x": x, "scale": 1.0})
    assert y["field"].shape == z["field"].shape == x.shape
    assert (y["label"], z["label"]) == ("int", "float")
    assert f.cache_size == 2


def test_failed_trace_does_not_poison_cache():
    state = [True]
    error = LookupError("trace aborted")

    @jit
    def f(x):
        if state[0]:
            raise error
        return x.square()

    x = scalar(2)
    with pytest.raises(LookupError) as exc:
        f(x)
    assert exc.value is error and f.cache_size == 0
    state[0] = False
    assert f(x).item() == 4 and f.cache_size == 1
    dynamic = jit(lambda t: t if t.item() > 0 else -t)
    with pytest.raises(TypeError, match="dynamic"):
        dynamic(x)
    assert dynamic.cache_size == 0


def test_jit_grad_grad_jit_and_derivatives_of_directions_and_seeds():
    calls = []

    def loss(t):
        calls.append(1)
        return t**4 + t * t.detach()

    x = scalar(2)
    derivative = jit(grad(loss))
    assert derivative(x).item() == 34
    assert derivative(scalar(3)).item() == 111
    assert calls == [1]
    compiled = jit(loss)
    assert grad(compiled)(x).item() == 34
    assert grad(grad(grad(compiled)))(x).item() == 48
    assert grad(derivative)(x).item() == 48

    def push(t):
        return jvp(compiled, t, t)[1]

    def pull(t):
        return vjp(compiled, t)[1](t)

    # (4 t^3 + stop(t)) t has derivative 16 t^3 + stop(t).
    assert grad(push)(x).item() == 130
    assert grad(pull)(x).item() == 130
    assert calls == [1, 1]


def test_mixed_parameter_dependencies_and_sparse_directions():
    f = jit(lambda x, b: x.square() * b + b.sin())
    x, b = scalar(2), scalar(-3)
    assert grad(lambda a: grad(lambda z: f(a, z))(b))(x).item() == 4
    assert grad(lambda z: grad(lambda a: f(a, z))(x))(b).item() == 4
    singular = jit(lambda t, u: t.square() + u.sqrt())
    _, linear = linearize_symbolic(singular, x, scalar(0))
    assert linear(scalar(3), Tangent.Zero).item() == 12
    powered = jit(lambda t, p: t**p)
    _, dy = jvp(lambda t: powered(t, scalar(3)), scalar(-2), scalar(1))
    assert dy.item() == 12


@pytest.mark.parametrize("batch", [0, 1, 32])
def test_jit_vmap_grad_and_program_transform_match_explicit_loop(batch):
    a = np.arange(4 * batch, dtype=np.float64).reshape(4, batch).T / 8
    b = np.array([0.25, -0.5, 0.75, 2.0])
    x, w = Tensor.from_numpy(a.T.copy()).t(), Tensor.from_numpy(b)
    calls = []

    def loss(t, weight):
        calls.append(1)
        return (t * weight).square().sum()

    lane = make_ir(loss, TensorSpec((4,)), w)
    compiled = lane.grad().vmap(batch, in_axes=(0, None)).compile()
    dx, dw = compiled(x, w)
    assert calls == [1]
    mapped = jit(vmap(grad(loss, 1), in_axes=(0, None)))
    actual = mapped(x, w)
    assert actual.shape == dw.shape == dx.shape == (batch, 4)
    np.testing.assert_array_equal(dx.numpy(), 2 * a * b**2)
    np.testing.assert_array_equal(dw.numpy(), 2 * a**2 * b)
    np.testing.assert_array_equal(actual.numpy(), dw.numpy())
    np.testing.assert_array_equal(mapped(x, w * 2).numpy(), 2 * dw.numpy())
    assert mapped.cache_size == 1 and calls == [1, 1]
    if batch:
        eager = grad(lambda t, weight: (t * weight).square().sum(), 1)
        loop = np.stack([eager(x[i], w).numpy() for i in range(batch)])
        np.testing.assert_array_equal(loop, actual.numpy())


def test_cached_executable_owns_residuals_and_handles_concurrent_calls():
    class Model:
        def __init__(self):
            self.bias = Tensor([2.0, -3.0])

        def __call__(self, x):
            z = (x + self.bias).square()
            return z, z.sum()

    f = Model()
    ref = weakref.ref(f)
    staged = jit(f)
    native = staged.lower(TensorSpec((2,)))
    staged.clear_cache()
    del f, staged
    gc.collect()
    assert ref() is None

    def run(i):
        y, s = native(Tensor([float(i), float(i)]))
        np.testing.assert_array_equal(y.numpy(), [(i + 2) ** 2, (i - 3) ** 2])
        return s.item()

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(run, range(16))) == [
            (i + 2) ** 2 + (i - 3) ** 2 for i in range(16)
        ]


def test_missing_compiler_cannot_publish_a_cache_entry(monkeypatch, tmp_path):
    calls = []

    @jit
    def f(t):
        calls.append(1)
        return (t + 0.25).sin()

    x = scalar(0.5)
    with monkeypatch.context() as env:
        env.setenv("PATH", str(tmp_path))
        with pytest.raises((ValueError, RuntimeError), match="clang"):
            f(x)
    assert f.cache_size == 0 and calls == [1]
    assert f(x).item() == pytest.approx(np.sin(0.75), rel=2e-13)
    assert f.cache_size == 1 and calls == [1, 1]


def test_abstract_input_cannot_reuse_signed_zero_specialization():
    import math

    @jit(static_argnums=(1,))
    def f(x, offset):
        return x * math.copysign(1.0, offset)

    x = scalar(3.0)
    forward = f.lower(TensorSpec(()), 0.0)
    assert f(x, 0.0).item() == 3
    assert f(x, -0.0).item() == -3
    assert f.cache_size == 2
    with pytest.raises(ValueError, match="static"):
        forward(x, -0.0)


def test_concurrent_first_trace_is_shared_and_recursive_calls_are_rejected():
    from threading import Barrier

    callers = Barrier(4)
    calls = []

    @jit
    def f(x):
        calls.append(1)
        return x.square()

    def evaluate(i):
        callers.wait(timeout=10)
        return f(scalar(i)).item()

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(evaluate, range(4))) == [0, 1, 4, 9]
    assert f.cache_size == 1 and calls == [1]

    @jit
    def recursive(x):
        return recursive(x)

    with pytest.raises(RuntimeError, match="recursive"):
        recursive(scalar(2))
    assert recursive.cache_size == 0


def test_nested_jit_aliases_and_detached_auxiliary_outputs():
    from rivet.autograd import value_and_grad

    @jit
    def loss(x, y):
        product = x.square() * y
        return product, {"shared": x * y, "label": "aux"}

    derivative = value_and_grad(loss, (1, 0), has_aux=True)

    @jit
    def repeated(t):
        return derivative(t, t)

    x = scalar(2)
    (value, aux), (dy, dx) = repeated(x)
    assert (value.item(), dy.item(), dx.item()) == (8, 4, 8)
    assert aux["label"] == "aux" and aux["shared"].item() == 4
    assert grad(lambda t: repeated(t)[0][1]["shared"])(x).item() == 0
    assert grad(lambda t: repeated(t)[1][1])(x).item() == 8
