"""Finite-difference diagnostics reject bad derivatives and broken seed edges."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, custom_vjp, gradcheck, gradgradcheck, no_grad


def tensor(x):
    return Tensor.from_numpy(np.asarray(x, dtype=np.float64))


def mapping(x, y):
    return x * y, (x.sin() + y).sum()


@pytest.mark.parametrize("checker", [gradcheck, gradgradcheck])
def test_full_and_projected_checks_with_strided_seeds(checker):
    x = tensor([[-0.2], [0.4]]).require_grad()
    x.sum().backward()
    previous = x.grad.numpy()
    y = tensor([0.7, 0.3, -0.8])
    u, v = tensor([[0.3], [-0.1]]), tensor([1.0, -0.2, 0.4])
    a = tensor(np.arange(6.0).reshape(3, 2)).t()
    assert not a.is_contiguous()
    assert checker(mapping, (x, y))
    with no_grad():
        for step in (1e-5, 1e-6):
            assert checker(
                mapping, (x, y), directions=(u, v), seeds=(a, tensor(0.5)), step=step
            )
    np.testing.assert_array_equal(x.grad.numpy(), previous)
    assert checker(lambda t: t.sin(), Tensor.zeros((2, 0), dtype="float64"))
    assert checker(
        lambda t: {"s": t.sin(), "v": [t.square()]},
        tensor(0.7),
        seeds={"v": [tensor(0.3)], "s": tensor(0.4)},
    )


@pytest.mark.parametrize("checker", [gradcheck, gradgradcheck])
def test_invalid_options_and_callback_failure(checker):
    x = tensor(1.0)
    for kwargs in (
        {"step": -1},
        {"step": np.nan},
        {"atol": -1},
        {"rtol": np.inf},
        {"nonsmooth": "ignore"},
    ):
        with pytest.raises(ValueError):
            checker(Tensor.sin, x, **kwargs)
    with pytest.raises(TypeError):
        checker(Tensor.sin, x, unknown=1)
    with pytest.raises(AutogradError, match="expected"):
        checker(Tensor.sin, x, directions=tensor([1.0]))
    with pytest.raises(AutogradError, match="expected"):
        checker(Tensor.sin, x, seeds=Tensor(0.0, dtype="float32"))

    class Failure(Exception):
        pass

    calls = 0

    def broken(t):
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise Failure("after forward")
        return t.square()

    with pytest.raises(Failure, match="after forward"):
        checker(broken, x)
    assert checker(Tensor.sin, x)


def test_corners_and_nonfinite_fail_closed():
    x = tensor(0.0)
    assert not gradcheck(Tensor.abs, x)
    assert gradcheck(Tensor.abs, x, nonsmooth="central")
    assert not gradcheck(Tensor.relu, x, nonsmooth="central")
    assert gradcheck(Tensor.relu, x, nonsmooth="subgradient")
    assert not gradcheck(Tensor.log, x, nonsmooth="subgradient")
    assert gradcheck(
        Tensor.square, Tensor(0.5, dtype="float32"), step=1e-3, atol=1e-3, rtol=1e-3
    )


def test_deliberately_incorrect_derivatives_are_detected():
    x = tensor([1.5, 0.25])

    @custom_vjp
    def wrong(t):
        return t.square()

    wrong.defvjp(lambda t: (t.square(), t), lambda t, g: (3 * t * g,))
    assert not gradcheck(wrong, x)

    @custom_vjp
    def missing_seed(t):
        return t.square()

    missing_seed.defvjp(
        lambda t: (t.square(), t),
        lambda t, g: (2 * t * g.detach(),),
        supports_higher_order=True,
    )
    assert gradcheck(missing_seed, x)
    assert not gradgradcheck(missing_seed, x)

    @custom_vjp
    def missing_input(t):
        return t.square()

    missing_input.defvjp(
        lambda t: (t.square(), t),
        lambda t, g: (2 * t.detach() * g,),
        supports_higher_order=True,
    )
    assert gradcheck(missing_input, x)
    assert not gradgradcheck(missing_input, x, directions=x, seeds=x)


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_smooth_reference_checkers(framework):
    xs = np.array([-0.3, 0.7])
    assert gradcheck(Tensor.sin, tensor(xs))
    assert gradgradcheck(Tensor.sin, tensor(xs))
    if framework == "torch":
        torch = pytest.importorskip("torch")
        t = torch.tensor(xs, requires_grad=True)
        assert torch.autograd.gradcheck(torch.sin, (t,), atol=1e-7, rtol=1e-5)
        assert torch.autograd.gradgradcheck(torch.sin, (t,), atol=1e-7, rtol=1e-5)
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp
        from jax.test_util import check_grads

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            check_grads(
                jnp.sin,
                (jnp.asarray(xs),),
                2,
                modes=["rev"],
                eps=1e-6,
                atol=1e-7,
                rtol=1e-5,
            )


def test_unresolved_perturbations_cannot_validate_a_wrong_zero_gradient():
    # Both x+h and x-h round to x. A comparison with a detached zero gradient
    # would report a false success if the checker did not detect this.
    assert not gradcheck(Tensor.detach, tensor(1e300))
    assert not gradcheck(Tensor.relu, tensor(-np.inf))
