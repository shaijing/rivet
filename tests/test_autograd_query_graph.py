"""Higher derivatives of existing records and lifetime of their returned graphs."""

import gc
import math
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    checkpoint,
    custom_vjp,
    grad,
    gradients,
    is_grad_enabled,
    no_grad,
    parallel_backward,
)


def query(y, x, seed=None):
    return gradients(y, x, seed, create_graph=True)[0]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_repeated_queries_and_backward_have_independent_lifetimes(dtype):
    x = Tensor(2.0, dtype=dtype).require_grad()
    z = x.square()
    z.retain_grad()
    y = z.square()
    with no_grad():
        d = query(y, x)
        assert not is_grad_enabled()
    assert d.requires_grad and d.detach().item() == 32
    assert query(d, x).detach().item() == 48
    assert gradients(query(query(d, x), x), x)[0].item() == 24
    assert x.grad is None and z.grad is None
    y.backward(retain_graph=True)
    y.backward()
    assert query(y, x).detach().item() == 32
    with pytest.raises(AutogradError) as err:
        y.backward()
    assert err.value.kind == "Consumed"
    d.backward()
    assert x.grad.item() == 112 and not z.grad.requires_grad


def test_multi_root_aliases_pruned_coefficient_and_differentiable_seed():
    x, z, w = (Tensor(v).require_grad() for v in (2.0, 3.0, 5.0))
    mid = x.square()
    y = mid * z
    dx, dm, alias = gradients([y, y], [x, mid, x], [w, None], create_graph=True)
    assert dx.same_storage(alias) and dm.detach().item() == 18
    assert [v.item() for v in gradients(dx, (x, z, w))] == [36, 24, 12]
    assert query(x, x, w).requires_grad
    assert not gradients(x, x, w)[0].requires_grad
    assert not query(x + x, x).requires_grad
    assert gradients(x, z, unused="none", create_graph=True) == (None,)
    assert gradients(x, z, unused="zero", create_graph=True)[0].item() == 0
    assert x.grad is z.grad is w.grad is None


def test_outer_transform_parallel_ready_nodes_and_independent_callers():
    x = Tensor(2.0).require_grad()
    y = x.square() + x.square() * x

    def run(_):
        with parallel_backward(2):
            return gradients(query(y, x), x)[0].item()

    with ThreadPoolExecutor(3) as pool:
        assert list(pool.map(run, range(6))) == [14] * 6
    assert grad(lambda t: query(t.square() * t, t))(x).item() == 12
    assert grad(lambda seed: query(y, x, seed))(x).item() == 16
    assert grad(lambda t: query(x.square() * t, x))(x).item() == 4


def test_invalid_or_escaped_inputs_and_seeds_restore_query_state():
    x = Tensor(2.0).require_grad()
    y = x.square()
    escaped = []
    grad(lambda t: escaped.append(t) or t.square())(x)
    stale = escaped[0]
    for out, target, seed, kind in (
        (stale, x, None, "HigherOrderUnsupported"),
        (y, stale, None, "HigherOrderUnsupported"),
        (y, x, stale, "HigherOrderUnsupported"),
        (y.detach(), x, None, "NoGraph"),
        (y, x, Tensor([1.0]), "SeedMismatch"),
        (y, x, Tensor(1.0, dtype="float32"), "SeedMismatch"),
    ):
        with pytest.raises(AutogradError) as err:
            query(out, target, seed)
        assert err.value.kind == kind
    for args in (([], x), (y, []), (y, x, [None, None])):
        with pytest.raises(ValueError):
            query(*args)
    with pytest.raises(TypeError):
        gradients(y, x, create_graph="yes")
    assert query(y, x).detach().item() == 4 and x.grad is None


def test_unrecoverable_residuals_error_only_on_requested_paths():
    @custom_vjp
    def square(t):
        return t.square()

    square.defvjp(lambda t: (t.square(), t), lambda t, g: (2 * t * g,))
    x, z = Tensor(2.0).require_grad(), Tensor(3.0).require_grad()
    for out in (checkpoint(lambda t: t.square(), x), square(x)):
        with pytest.raises(AutogradError) as err:
            query(out, x)
        assert err.value.kind == "HigherOrderUnsupported"
        assert query(out + z.square(), z).detach().item() == 6
        assert gradients(out, x)[0].item() == 4


def test_hook_dependency_and_saved_output_release():
    class Hook:
        def __call__(self, g):
            return g * weight

    x = Tensor(2.0).require_grad()
    weight = Tensor(3.0).require_grad()
    y = x.exp()
    hook = Hook()
    ref = weakref.ref(hook)
    y.register_hook(hook)
    dx = query(y, x)
    assert gradients(dx, weight)[0].item() == pytest.approx(math.exp(2))
    del y, hook
    assert ref() is not None
    del dx
    gc.collect()
    assert ref() is None


def test_nonlinear_mixed_partials_agree_with_torch_and_jax():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    args = (0.25, -0.75, 2.0)
    x, z, w = (Tensor(v, dtype="float64").require_grad() for v in args)
    dx = query((x * z).exp() + x.sin(), x, w)
    actual = [v.item() for v in gradients(dx, (x, z, w))]
    a, b, seed = (
        torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in args
    )
    (da,) = torch.autograd.grad((a * b).exp() + a.sin(), a, seed, create_graph=True)
    expected = torch.autograd.grad(da, (a, b, seed))
    assert actual == pytest.approx([v.item() for v in expected], abs=1e-12, rel=1e-12)
    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        first = jax.grad(lambda t, u, s: s * (jnp.exp(t * u) + jnp.sin(t)))
        refs = jax.grad(first, argnums=(0, 1, 2))(*args)
        assert actual == pytest.approx([float(v) for v in refs], abs=1e-12, rel=1e-12)
