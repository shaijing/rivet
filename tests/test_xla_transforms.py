"""Transform order, JIT specialization and higher derivatives on PJRT."""

from itertools import permutations

import numpy as np
import pytest

import rivet as rv

pytestmark = pytest.mark.skipif(
    not hasattr(rv, "XlaClient"), reason="requires the xla feature"
)


@pytest.fixture(params=["cpu", "xla:cpu", "xla:cuda:0"])
def device(request):
    if request.param == "xla:cuda:0" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires a PJRT CUDA device")
    return request.param


def tensor(a, device):
    return rv.Tensor.from_numpy(np.asarray(a, dtype=np.float64)).to_device(device)


def check(actual, expected, device):
    assert actual.device == device
    assert actual.dtype == "float64"
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=1e-10, atol=1e-11)


def wrap(name, f, u, c, w):
    if name == "jit":
        return rv.jit(f)
    if name == "jvp":
        return lambda t: rv.jvp(f, t, u)[1]
    if name == "vjp":
        return lambda t: rv.vjp(f, t)[1](c)
    if name == "jet":
        return lambda t: rv.jet(f, t, [w, None])[1][1]
    raise AssertionError(name)


@pytest.mark.parametrize(
    "order", list(permutations(("jvp", "vjp", "jet", "jit"))), ids="-".join
)
def test_transform_permutations(device, order):
    # From inner to outer. A diagonal Jacobian lets every ordering share
    # the same independent oracle, d^4 sin(x) / dx^4 = sin(x).
    u = np.array([0.5, 2.0])
    c = np.array([3.0, -1.0])
    w = np.array([-1.0, 0.5])
    seeds = [tensor(a, device) for a in (u, c, w)]

    def sine(t):
        return t.sin()

    f = sine
    for name in order:
        f = wrap(name, f, *seeds)
        if name == "jit":
            compiled = f

    for a in (np.array([0.25, -0.5]), np.array([-0.75, 0.125])):
        check(f(tensor(a, device)), np.sin(a) * u * c * w**2, device)
        assert rv.TransformContext.depth() == 0
    assert compiled.cache_info().misses == 1
    assert compiled.cache_info().hits >= 1

    # A JIT inside AD first replays its plan on tracers. Exercise the same
    # specialization with concrete inputs to force deferred compilation.
    factors = {"jvp": u, "vjp": c, "jet": w**2}
    prefix = order[: order.index("jit")]
    degree = len(prefix) + int("jet" in prefix)
    a = np.array([0.625, -1.0])
    expected = np.sin(a + degree * np.pi / 2)
    for name in prefix:
        expected *= factors[name]
    check(compiled(tensor(a, device)), expected, device)
    assert compiled.cache_info().misses == 1


def test_jit_matrix_derivatives_with_dynamic_seeds(device):
    # Rectangular Jacobian distinguishes the pullback from the pushforward.
    @rv.jit
    def project(x, weight):
        return (x @ weight).sin()

    @rv.jit
    def derivatives(x, weight, v, c):
        def f(t):
            return project(t, weight)

        y, dy = rv.jvp(f, x, v)
        _, pull = rv.vjp(f, x)
        _, series = rv.jet(f, x, [v, None, None])
        _, hv = rv.jvp(lambda t: rv.vjp(f, t)[1](c), x, v)
        return y, dy, pull(c), pull(-c), *series, hv

    rng = np.random.default_rng(41)
    for _ in range(2):
        a = rng.normal(size=(3, 2))
        weight = rng.normal(size=(3, 2))
        v = rng.normal(size=(2, 3))
        c = rng.normal(size=(2, 2))
        outputs = derivatives(
            tensor(a, device).t(),
            tensor(weight, device),
            tensor(v, device),
            tensor(c, device),
        )
        z, dz = a.T @ weight, v @ weight
        y, dy = np.sin(z), np.cos(z) * dz
        dx = (c * np.cos(z)) @ weight.T
        hv = (-c * y * dz) @ weight.T
        expected = (y, dy, dx, -dx, dy, -y * dz**2, -np.cos(z) * dz**3, hv)
        for result, ref in zip(outputs, expected, strict=True):
            check(result, ref, device)
        np.testing.assert_allclose(
            np.vdot(outputs[1].cpu().numpy(), c),
            np.vdot(v, outputs[2].cpu().numpy()),
            atol=1e-11,
        )
        assert rv.TransformContext.depth() == 0
    assert derivatives.cache_info().misses == derivatives.cache_info().hits == 1
    assert project.cache_info().misses == 1


def test_nested_trace_error_unwinds_and_retries(device):
    fail = True

    def f(t):
        if fail:
            raise ValueError("nested derivative failed")
        return t.sin()

    @rv.jit
    def compiled(t, seed):
        def first(z):
            return rv.jvp(f, z, seed)[1]

        def second(z):
            return rv.vjp(first, z)[1](seed)

        return rv.jet(second, t, [seed, None])[1][1]

    a = np.array([0.25, -0.5])
    s = np.array([-1.5, 2.0])
    x, seed = tensor(a, device), tensor(s, device)
    with pytest.raises(ValueError, match="nested derivative failed"):
        compiled(x, seed)
    assert rv.TransformContext.depth() == compiled.cache_info().size == 0
    fail = False
    check(compiled(x, seed), np.sin(a) * s**4, device)
    assert rv.TransformContext.depth() == 0
    assert compiled.cache_info().misses == 2
