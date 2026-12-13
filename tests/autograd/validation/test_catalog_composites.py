"""Compare staged decompositions to eager kernels, not to their own recipes."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import OpKind, PrimitiveDefinition, TensorSpec, make_ir


@pytest.mark.parametrize("name", ["silu", "gelu", "gelu_erf", "rsqrt", "recip", "tan"])
def test_unary_primals_and_derivatives(name):
    def eager(x):
        return getattr(Tensor(x), name)().item()

    x = Tensor(0.75)
    p = make_ir(lambda a: getattr(a, name)(), x)
    assert p(x).item() == pytest.approx(eager(0.75), rel=1e-12)
    h = 1e-4
    plus, minus = eager(0.75 + h), eager(0.75 - h)
    derivative = (plus - minus) / (2 * h)
    second = (plus - 2 * eager(0.75) + minus) / h**2
    assert p.jvp()(x, Tensor(1.0))[1].item() == pytest.approx(derivative, rel=1e-6)
    assert p.vjp()(x, Tensor(1.0))[0].item() == pytest.approx(derivative, rel=1e-6)
    assert p.grad().grad()(x)[0].item() == pytest.approx(second, abs=1e-6)


@pytest.mark.parametrize("name", ["var", "std", "var_mean", "std_mean"])
@pytest.mark.parametrize("keepdim", [False, True])
def test_corrected_reduction(name, keepdim):
    def f(a):
        return getattr(a, name)((0, -1), keepdim=keepdim, correction=2)

    x = Tensor(np.arange(24, dtype=np.float64).reshape(2, 3, 4) + 1e12)
    p = make_ir(f, x)
    expected, actual = f(x), p(x)
    if not isinstance(expected, tuple):
        expected, actual = (expected,), (actual,)
    for a, b in zip(expected, actual, strict=True):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-12)
    p.jvp()
    p.vjp()
    p.vmap(2)


def test_constant_std_has_zero_gradient_and_invalid_groups_are_rejected():
    x = Tensor([2.0, 2.0])
    p = make_ir(lambda a: a.std(), x)
    np.testing.assert_array_equal(p.grad()(x)[0].numpy(), [0.0, 0.0])
    with pytest.raises(ValueError):
        make_ir(lambda a: a.std(correction=2), x)
    with pytest.raises(ValueError):
        make_ir(lambda a: a.var((0, 0)), x)
    with pytest.raises(ValueError):
        make_ir(lambda a: a.var(), TensorSpec((0,)))


@pytest.mark.parametrize("name", ["layer_norm", "rms_norm"])
@pytest.mark.parametrize("affine", [True, False])
def test_feature_normalization(name, affine):
    def f(x, *params):
        return getattr(x, name)((2, 3), *params, eps=1e-4)

    x = Tensor(np.arange(12, dtype=np.float64).reshape(2, 2, 3) + 1e9)
    args = [x]
    if affine:
        args.append(Tensor([0.5, 1.0, 1.5]))
        if name == "layer_norm":
            args.append(Tensor(0.25))
    p = make_ir(f, *args)
    PrimitiveDefinition.decomposition(OpKind(name), 1, p)
    np.testing.assert_allclose(p(*args).numpy(), f(*args).numpy(), rtol=1e-11)
    p.jvp()
    p.vjp()
    p.vmap(2)
    with pytest.raises(ValueError):
        make_ir(lambda a: getattr(a, name)((2,)), x)
    with pytest.raises(ValueError):
        make_ir(lambda a: getattr(a, name)(eps=0), x)


@pytest.mark.parametrize("name", ["eq", "ne", "le", "ge", "lt", "gt"])
def test_numeric_comparisons_broadcast_and_stop_tangents(name):
    import operator

    x = Tensor([[float("nan")], [-0.0], [3.0]])
    y = Tensor([0.0, 2.0])
    expected = getattr(operator, name)(x.numpy(), y.numpy()).astype(np.float64)
    p = make_ir(lambda a, b: getattr(a, name)(b), x, y)
    for run in (p, p.freeze(cse=True), p.compile()):
        actual = run(x, y).numpy()
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    tangent = p.jvp()(x, y, x, y)[1]
    np.testing.assert_array_equal(tangent.numpy(), np.zeros_like(expected))
    for grad in p.vjp()(x, y, Tensor(np.ones_like(expected))):
        np.testing.assert_array_equal(grad.numpy(), np.zeros_like(grad.numpy()))
    p.vmap(2)


@pytest.mark.parametrize("name", ["silu", "gelu", "gelu_erf", "relu", "leaky_relu"])
def test_activation_infinite_limits(name):
    x = Tensor([-np.inf, -1.0, -0.0, 1.0, np.inf, np.nan])
    p = make_ir(lambda a: getattr(a, name)(), x)
    expected = getattr(x, name)().numpy()
    for run in (p, p.freeze(), p.compile()):
        actual = run(x).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-12)
        np.testing.assert_array_equal(np.signbit(actual[:3]), np.signbit(expected[:3]))


@pytest.mark.parametrize("power", [1.0, 2.0, 3.0, float("inf")])
def test_stable_vector_scaling(power):
    x = Tensor([[1e240, -1e240, 0.0], [0.0, 0.0, 0.0], [3.0, 4.0, 5.0]])
    y = Tensor([3.0, 4.0, 5.0])

    def f(a, b):
        return a.normalize(p=power), a.vector_norm(p=power), a.cosine_similarity(b)

    p = make_ir(f, x, y)
    for run in (p, p.freeze(), p.compile()):
        for actual, expected in zip(run(x, y), f(x, y), strict=True):
            np.testing.assert_allclose(
                actual.numpy(), expected.numpy(), rtol=1e-12, atol=1e-14
            )
    p.jvp()
    p.vjp()
    p.vmap(2)


def test_swapped_numeric_predicate_and_meshgrid_signature():
    x = Tensor([1.0, float("nan"), 4.0])
    p = make_ir(lambda a, b: a.gt(b), x, Tensor(2.0))
    np.testing.assert_array_equal(p(x, Tensor(2.0)).numpy(), [0, 0, 1])
    with pytest.raises(ValueError, match="signature"):
        PrimitiveDefinition.decomposition(
            OpKind("meshgrid"), 1, make_ir(lambda a, b: a.reshape((3,)), x, x)
        )
