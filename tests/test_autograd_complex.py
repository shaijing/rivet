"""Complex derivatives in the real Euclidean tangent and cotangent convention."""

import numpy as np
import pytest

from rivet import ComplexTensor as C
from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    autocast,
    complex_grad,
    complex_jvp,
    complex_linearize,
    complex_value_and_grad,
    complex_vjp,
    holomorphic_grad,
)


def samples(dtype):
    rng = np.random.default_rng(2702)

    def matrix(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)

    return matrix((3, 2)).T, matrix((2, 3)), matrix((2, 2)), matrix((3, 2))


def close(actual, expected):
    tol = 1e-5 if actual.dtype == "complex64" else 2e-12
    np.testing.assert_allclose(
        actual.numpy(), np.asarray(expected), atol=tol, rtol=tol, strict=True
    )


def field(z, coeff):
    return (z * z + z.conj()) @ coeff


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_rectangular_real_blocks_and_adjoint(dtype):
    z, d, w, coeff = samples(dtype)
    x, v, seed, a = map(C.from_numpy, (z, d, w, coeff))
    calls = []

    def f(t):
        calls.append(1)
        return field(t, a)

    # The pointwise map sends (x, y) to (x²-y²+x, 2xy-y).
    # Check both actions using four real matrix blocks.
    xx, yy = z.real, z.imag
    u, t = d.real, d.imag
    b, c = coeff.real, coeff.imag
    dr = (2 * xx + 1) * u - 2 * yy * t
    di = 2 * yy * u + (2 * xx - 1) * t
    dy = (dr @ b - di @ c) + 1j * (dr @ c + di @ b)
    r = w.real @ b.T + w.imag @ c.T
    s = w.imag @ b.T - w.real @ c.T
    dx = ((2 * xx + 1) * r + 2 * yy * s) + 1j * (-2 * yy * r + (2 * xx - 1) * s)
    result, push = complex_linearize(f, x)
    close(result, field(z, coeff))
    close(push(v), dy)
    close(push.transpose(seed), dx)
    assert np.vdot(push(v).numpy(), w).real == pytest.approx(
        np.vdot(d, push.transpose(seed).numpy()).real, rel=1e-5, abs=2e-6
    )
    if dtype == "complex128":
        for h in [2.0**-12, 2.0**-15]:
            delta = (field(z + h * d, coeff) - field(z - h * d, coeff)) / (2 * h)
            np.testing.assert_allclose(push(v).numpy(), delta, rtol=1e-10, atol=1e-10)
    close(push.apply_once(v), dy)
    assert calls == [1]
    with pytest.raises(AutogradError, match="Consumed"):
        push.transpose(seed)

    # For a non-holomorphic map only the real part of the pairing is invariant.
    assert abs(np.vdot(dy, w).imag - np.vdot(d, dx).imag) > 1e-2
    result, pb = complex_vjp(f, x)
    with pytest.raises(AutogradError, match="SeedMismatch"):
        pb(v)
    close(pb(seed), dx)
    close(pb.apply_once(-seed), -dx)
    assert calls == [1, 1]
    with pytest.raises(AutogradError, match="Consumed"):
        pb(seed)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_quartic_real_loss_gradient_mixed_products_and_parseval(dtype):
    z, d, _, _ = samples(dtype)
    x = C.from_numpy(z)
    v = C.from_numpy(d)
    radius = z.real**2 + z.imag**2
    loss = lambda t: t.abs_square().square().sum()
    value, gradient = complex_value_and_grad(loss)(x)
    assert value.item() == pytest.approx((radius**2).sum(), rel=1e-6)
    close(gradient, 4 * radius * z)
    hv = 4 * radius * d + 8 * (z.conj() * d).real * z
    close(complex_jvp(complex_grad(loss), x, v)[1], hv)
    close(complex_vjp(complex_grad(loss), x)[1](v), hv)
    # Differentiate cotangents and directions independently at a fixed point.
    _, push = complex_linearize(lambda t: t * t + t.conj(), x)
    target = 2 * z.conj() * d + d.conj()
    close(complex_jvp(push.transpose, x, v)[1], target)
    close(complex_vjp(push, x)[1](v), target)
    spectral = complex_grad(lambda t: t.fft(norm="ortho").abs_square().sum())
    close(spectral(x), 2 * z)
    close(complex_jvp(spectral, x, v)[1], 2 * d)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_holomorphic_scalar_and_conjugate_rejection(dtype):
    z, d, _, _ = samples(dtype)
    x = C.from_numpy(z)
    v = C.from_numpy(d)
    cube = lambda t: (t * t * t).sum()
    first = holomorphic_grad(cube)
    close(first(x), 3 * z**2)
    close(complex_jvp(first, x, v)[1], 6 * z * d)
    third = holomorphic_grad(holomorphic_grad(holomorphic_grad(cube)))
    assert third(C(2 + 3j, dtype=dtype)).numpy().item() == 6
    with pytest.raises(RuntimeError, match="Cauchy-Riemann"):
        holomorphic_grad(lambda t: t.conj().sum())(x)
    with pytest.raises(RuntimeError, match="complex scalar"):
        holomorphic_grad(lambda t: t)(x)
    with pytest.raises(RuntimeError, match="real scalar"):
        complex_grad(lambda t: t.abs_square())(x)
    with pytest.raises(TypeError):
        complex_grad(cube)(x)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_holomorphic_check_scales_each_coordinate_and_rejects_infinite_rows(dtype):
    info = np.finfo(dtype)
    high, tiny = info.max, info.smallest_subnormal
    x = C.from_real(Tensor([0, 0], dtype=dtype))
    weights = Tensor([high, tiny], dtype=dtype)
    clean = holomorphic_grad(lambda t: (t * weights).sum())(x)
    np.testing.assert_array_equal(clean.real.numpy(), weights.numpy())
    for other in [[high, -tiny], [np.inf, tiny]]:
        im = Tensor(other, dtype=dtype)

        def bad(z, im=im):
            return C.from_parts(z.real * weights, z.imag * im).sum()

        with pytest.raises(RuntimeError, match="Cauchy-Riemann"):
            holomorphic_grad(bad)(x)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_mixed_storage_returns_input_cotangent_precision(dtype):
    z, d, w, coeff = samples("complex64")
    a = C.from_numpy(coeff.astype("complex128"))
    x, v = map(C.from_numpy, (z, d))
    w = w.astype("complex128")
    with autocast(dtype):
        y, push = complex_linearize(lambda t: t @ a, x)
        close(y, z @ coeff.astype("complex128"))
        close(push(v), d @ coeff.astype("complex128"))
        close(push.transpose(C.from_numpy(w)), (w @ coeff.conj().T).astype("complex64"))
        with pytest.raises(AutogradError, match="SeedMismatch"):
            push.transpose(C.from_numpy(w.astype("complex64")))


@pytest.mark.parametrize("framework", ["jax", "torch"])
def test_real_inner_product_convention_against_reference(framework):
    z, d, w, coeff = samples("complex128")
    x, v, seed, a = map(C.from_numpy, (z, d, w, coeff))

    def f(t):
        return field(t, a)

    def loss(t):
        return f(t).abs_square().sum()

    _, tangent = complex_jvp(f, x, v)
    _, pull = complex_vjp(f, x)
    expected_pull = pull(seed)
    gradient, hv = complex_jvp(complex_grad(loss), x, v)
    if framework == "jax":
        jax = pytest.importorskip("jax")
        with jax.enable_x64():
            jnp = jax.numpy
            u, du, s, b = map(jnp.asarray, (z, d, w, coeff))

            def ref(t):
                return field(t, b)

            # JAX cotangents use the bilinear pairing Re(sum(u*v)).
            # Convert both the incoming and the returned cotangent.
            close(tangent, jax.jvp(ref, (u,), (du,))[1])
            close(expected_pull, jax.vjp(ref, u)[1](s.conj())[0].conj())

            def reference_gradient(t):
                return jax.grad(lambda p: jnp.square(jnp.abs(ref(p))).sum())(t).conj()

            g, h = jax.jvp(reference_gradient, (u,), (du,))
            close(gradient, g)
            close(hv, h)
    else:
        torch = pytest.importorskip("torch")
        u, du, s, b = map(torch.tensor, (z, d, w, coeff))

        def ref(t):
            return field(t, b)

        def array(t):
            return t.detach().resolve_conj().numpy()

        # PyTorch already uses the real inner product for VJPs and real losses.
        close(tangent, array(torch.func.jvp(ref, (u,), (du,))[1]))
        close(expected_pull, array(torch.func.vjp(ref, u)[1](s)[0]))
        real_grad = torch.func.grad(lambda t: ref(t).abs().square().sum())
        g, h = torch.func.jvp(real_grad, (u,), (du,))
        close(gradient, array(g))
        close(hv, array(h))


def test_complex_failure_reentry_and_consumption_keep_slot_isolation():
    z = C(2 + 1j).require_grad()
    z.abs_square().backward()
    snapshot = z.grad.numpy().copy()
    calls = []

    def f(t):
        calls.append(1)
        return t * t

    _, pb = complex_vjp(f, z)
    alias = pb
    with pytest.raises(AutogradError, match="SeedMismatch"):
        pb.apply_once(C([1 + 0j]))
    with pytest.raises(AutogradError, match="Consumed"):
        alias(C(1 + 0j))
    assert len(calls) == 1

    def fail(_):
        raise LookupError("interrupted complex trace")

    with pytest.raises(LookupError, match="interrupted"):
        complex_linearize(fail, z)
    escaped = []

    def escape(t):
        escaped.append(t)
        return t

    complex_linearize(escape, z)
    with pytest.raises(AutogradError, match="HigherOrderUnsupported"):
        complex_vjp(f, escaped[0])
    close(complex_grad(lambda t: t.abs_square())(z), snapshot)
    close(z.grad, snapshot)


@pytest.mark.parametrize("norm", ["forward", "backward", "ortho"])
@pytest.mark.parametrize("size", [2, 5])
def test_padded_or_truncated_fft_uses_the_real_adjoint(norm, size):
    data, direction, _, _ = samples("complex128")
    spectrum = np.fft.fft(data, n=size, norm=norm)
    seed = (1 - 2j) * spectrum
    x, v, w = map(C.from_numpy, (data, direction, seed))
    value, push = complex_linearize(lambda t: t.fft(n=size, norm=norm), x)
    close(value, spectrum)
    close(push(v), np.fft.fft(direction, n=size, norm=norm))
    # Explicit rectangular DFT matrix, including the zero or discarded columns.
    kernel = np.exp(-2j * np.pi * np.outer(np.arange(size), np.arange(3)) / size)
    kernel[:, size:] = 0
    kernel /= {"backward": 1, "forward": size, "ortho": np.sqrt(size)}[norm]
    close(push.transpose(w), seed @ kernel.conj())


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_holomorphic_reciprocal_under_cancellation(dtype):
    # At equal components the exact real derivative vanishes. In float32
    # opposite rounding errors in this component can be large in absolute
    # terms while the Cauchy-Riemann residual is tiny relative to the pair.
    values = np.array([1e-10 + 1e-10j, 1e10 + 1e10j], dtype=dtype)
    derivative = holomorphic_grad(lambda t: (1 / t).sum())(C.from_numpy(values))
    relative = np.abs(derivative.numpy() * values * values + 1)
    assert np.max(relative) < (5e-6 if dtype == "complex64" else 5e-14)
