"""Differential checks for direct Pliron linearization and transposition."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import RandomKey, Tensor
from rivet.autograd import IrLinearization, TensorSpec, make_ir


def close(a, b):
    np.testing.assert_allclose(
        a.detach().numpy(), b.detach().numpy(), rtol=2e-5, atol=1e-6
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_linearized_ir_shared_residuals_and_transpose(dtype):
    def f(x):
        a = x * x
        return (a + a.sin()).sum()

    p = make_ir(f, TensorSpec((3,), dtype=dtype))
    pair = p.linearize_ir()
    assert isinstance(pair, IrLinearization)
    assert pair.residual_count == 2
    assert "linear.scale" in pair.linear_ir
    assert "linear.reduce_sum" in pair.linear_ir
    assert "linear.broadcast" in pair.transpose_ir
    x = Tensor([0.25, 0.5, -0.125], dtype=dtype)
    v = Tensor([1.0, 0.0, -2.0], dtype=dtype)
    seed = Tensor(0.5, dtype=dtype)
    y, r = pair.run(x)
    close(y, p(x))
    close(pair.linear(r, (v,)), p.jvp()(x, v)[1])
    close(pair.transposed(r, seed)[0], p.vjp()(x, seed)[0])
    close(pair.jvp((x,), (v,))[1], p.jvp()(x, v)[1])
    close(pair.vjp((x,), seed)[0], p.vjp()(x, seed)[0])
    close(pair.grad(x)[0], p.grad()(x)[0])
    values = x.numpy()
    np.testing.assert_allclose(
        pair.grad(x)[0].numpy(), 2 * values * (1 + np.cos(values**2)), rtol=1e-6
    )
    with pytest.raises(ValueError):
        pair.vjp((x,), v)
    close(pair.grad(x)[0], p.grad()(x)[0])


def test_tree_batched_matrix_nonuniform_seeds_and_concurrent_calls():
    rng = np.random.default_rng(123)
    x = Tensor(rng.normal(size=(2, 1, 3, 4)))
    w = Tensor(rng.normal(size=(5, 4, 2)))
    bias = Tensor(rng.normal(size=(2,)))
    data = {"x": x, "w": w, "bias": bias}

    def f(inputs):
        a = inputs["x"] @ inputs["w"] + inputs["bias"]
        return {"v": a, "other": (a, a.mean((0, 2)))}

    p = make_ir(f, data)
    pair = p.linearize_ir()
    assert "linear.matmul_left" in pair.linear_ir
    assert "linear.matmul_right" in pair.linear_ir
    with pytest.raises(ValueError, match="scalar"):
        pair.grad(data)
    expected = p.vjp()
    seeds = [
        {
            "other": (
                Tensor(rng.normal(size=(2, 5, 3, 2))),
                Tensor(rng.normal(size=(5, 2))),
            ),
            "v": Tensor(rng.normal(size=(2, 5, 3, 2))),
        }
        for _ in range(6)
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for seed, actual in zip(
            seeds, pool.map(lambda s: pair.vjp((data,), s), seeds), strict=True
        ):
            reference = expected(data, seed)
            for name in data:
                close(actual[0][name], reference[0][name])


def test_direct_derivatives_stop_gradient_random_and_cast():
    x = Tensor([0.25, 0.5], dtype="float64")
    key = RandomKey(4)

    def f(a):
        b = a.astype("float32")
        return (b * b.random_uniform(key) + b.detach()).sum()

    p = make_ir(f, x)
    pair = p.linearize_ir()
    assert len(pair.primal.effects) == 1
    assert not pair.linear.effects and not pair.transposed.effects
    close(pair.grad(x)[0], p.grad()(x)[0])
    stopped = make_ir(lambda a: a.sin().detach().sum(), x).linearize_ir()
    assert stopped.residual_count == 0
    np.testing.assert_array_equal(stopped.grad(x)[0].numpy(), [0, 0])


def test_direct_special_functions_and_indexed_add():
    x = Tensor([0.25, 0.5, 0.75], dtype="float64")
    y = Tensor([1.5, 2.0, 2.25], dtype="float64")
    ids = Tensor([0, 1, 1], dtype="int64")
    for f in (
        lambda a, b: (a.pow(b) + a.hypot(b) + a.atan2(b)).sum(),
        lambda a, b: (a.erf() * b.log() + a.sqrt() / b.sigmoid()).sum(),
        lambda a, b: a.index_add(ids, b, 0).square().sum(),
        lambda a, b: (a.powf(0) + b.powf(1)).sum(),
    ):
        p = make_ir(f, x, y)
        pair = p.linearize_ir()
        for actual, expected in zip(pair.grad(x, y), p.grad()(x, y), strict=True):
            close(actual, expected)


def test_pruned_residuals_repeated_outputs_and_linear_superposition():
    def f(x):
        unused = x.sin().cos()
        del unused
        a = x.exp()
        return a, a, x.detach()

    x = Tensor([0.1, -0.5], dtype="float64")
    pair = make_ir(f, x).linearize_ir()
    assert pair.residual_count == 1
    _, residuals = pair.primal(x)
    v = Tensor([0.7, 1.0], dtype="float64")
    w = Tensor([1.5, -1.0], dtype="float64")
    a = pair.linear(residuals, (v,))
    b = pair.linear(residuals, (w,))
    combined = pair.linear(residuals, (v * 2.0 - w * 3.0,))
    for expected_a, expected_b, actual in zip(a, b, combined, strict=True):
        close(actual, expected_a * 2.0 - expected_b * 3.0)
    (dx,) = pair.transposed(residuals, (v, w, v))
    close(dx, (v + w) * x.exp())
    with pytest.raises((TypeError, ValueError)):
        pair.linear((), (v,))
    with pytest.raises((TypeError, ValueError)):
        pair.transposed(residuals, (v,))
    close(pair.transposed(residuals, (v, w, v))[0], dx)


def test_shared_primal_after_context_release_matches_finite_differences():
    from rivet.autograd import grad

    def f(x):
        a = x * x
        return (a + a.sin()).sum()

    x = np.linspace(-0.7, 1.1, 11)
    direction = np.linspace(0.1, 1.5, 11)
    t = Tensor(x)
    p = make_ir(f, t)
    pair = p.linearize_ir()
    compiled = p.grad().freeze(cse=True).compile()
    del p
    expected = 2 * x * (1 + np.cos(x * x))
    for value in (pair.grad(t)[0], grad(f)(t), compiled(t)[0]):
        np.testing.assert_allclose(value.numpy(), expected, atol=1e-12, rtol=1e-12)
    h = 1e-5
    finite = (
        f(Tensor(x + h * direction)).item() - f(Tensor(x - h * direction)).item()
    ) / (2 * h)
    _, tangent = pair.jvp((t,), (Tensor(direction),))
    assert tangent.item() == pytest.approx(finite, rel=1e-9)


def test_nested_random_transform_order_changes_the_specialization():
    p = make_ir(lambda t: t.random_normal(RandomKey(5)), Tensor(1.0))
    rows = p.vmap(3, randomness="same").vmap(3, randomness="different").freeze()
    cols = p.vmap(3, randomness="different").vmap(3, randomness="same").freeze()
    assert rows.fingerprint != cols.fingerprint
    x = Tensor.ones((3, 3), dtype="float64")
    np.testing.assert_array_equal(rows(x).numpy(), cols(x).numpy().T)
