"""Linear coefficients, activity masks and effect-safe rematerialization."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import RandomKey, Tensor
from rivet.autograd import (
    AutogradError,
    RematPolicy,
    ResidualSchema,
    Tangent,
    TensorSpec,
    make_ir,
    while_loop,
)


def test_schema_forwards_shared_input_and_repeated_output():
    def model(t):
        result = t.square().exp()
        return result, result

    x = Tensor([0.25, 0.5])
    p = make_ir(model, x)
    pair = p.linearize()
    schema = pair.residual_schema
    assert isinstance(schema, ResidualSchema)
    assert schema.specs == pair.residual_specs
    assert [v.source.kind for v in schema.saved] == ["input", "output"]
    assert [v.source.index for v in schema.saved] == [0, 0]
    assert [v.bytes for v in schema.saved] == [16, 16]
    assert [v.consumers for v in schema.saved] == pair.residual_uses
    assert all(v.value_type.dtype == "float64" for v in schema.saved)
    assert schema.saved_bytes == 32 and schema.activation_bytes == 16
    assert schema.recomputed == []
    (y, other), linear = pair(x)
    assert y.same_storage(other)
    a, b = linear.residuals
    assert a.same_storage(x) and b.same_storage(y)

    const = make_ir(lambda t: t * 3, x)
    assert const.linearize().residual_schema.saved[0].source.kind == "constant"
    remat = const.linearize(policy=RematPolicy.RecomputeAll)
    assert remat.residual_specs == []
    _, push = remat(x)
    np.testing.assert_array_equal(push(x).numpy(), x.numpy() * 3)


@pytest.mark.parametrize(
    ("policy", "bytes_held"),
    [
        (RematPolicy.SaveAll, 32),
        (RematPolicy.RecomputeAll, 0),
        (RematPolicy.SaveMatmul, 16),
        (RematPolicy.SaveExpensiveOps, 32),
        (RematPolicy.MemoryBudget(0), 0),
        (RematPolicy.MemoryBudget(16), 16),
        (RematPolicy.MemoryBudget(32), 32),
    ],
)
def test_shared_recovery_across_orientations_and_compilation(policy, bytes_held):
    calls = []

    def f(x, w):
        calls.append(1)
        return (x @ w).sin().square().sum()

    x = Tensor([0.25, -0.5])
    w = Tensor([[1.0, 2.0], [3.0, 4.0]])
    args = x, w
    seeds = x.ones_like(), w.ones_like()
    p = make_ir(f, *args)
    expected, push = p.linearize()(*args)
    pair = p.linearize(policy=policy)
    schema = pair.residual_schema
    assert schema.activation_bytes == bytes_held
    assert schema.cost.saved_bytes == schema.saved_bytes
    assert schema.cost.transfer_bytes == 0
    assert all(v.source.kind == "recomputed" for v in schema.recomputed)
    if bytes_held < 32:
        assert schema.cost.compute_flops > 0
    else:
        assert schema.cost.compute_flops == 0
    if policy == RematPolicy.SaveMatmul:
        assert schema.saved[-1].value_id == p.operations[0].results[0]
    value, linear = pair(*args)
    assert value.item() == expected.item()
    assert linear.residual_bytes == 48 + bytes_held
    for m in (linear, linear.transpose(), linear.transpose().transpose()):
        assert [r.consumers for r in m.residual_schema.saved] == m.residual_uses
    assert linear(*seeds).item() == push(*seeds).item()
    assert linear.transpose().transpose()(*seeds).item() == push(*seeds).item()
    assert linear.apply_symbolic(Tangent.Zero, Tangent.Zero) is Tangent.Zero
    ir = p.linearize_ir(policy=policy)
    assert ir.residual_schema.activation_bytes == bytes_held
    _, rs = ir.run(*args)
    assert len(rs) == ir.residual_count == len(schema.saved)
    assert ir.jvp(args, seeds)[1].item() == push(*seeds).item()
    assert ir.linear(rs, seeds).item() == push(*seeds).item()
    one = Tensor(1.0)
    for result in (
        linear.transpose()(one),
        ir.transposed(rs, one),
        ir.grad(*args),
        p.grad(policy=policy)(*args),
        p.vjp(policy=policy)(*args, one),
    ):
        for actual, ref in zip(result, p.grad()(*args), strict=True):
            np.testing.assert_allclose(actual.numpy(), ref.numpy())
    assert p.jvp(policy=policy)(*args, *seeds)[1].item() == push(*seeds).item()
    if policy == RematPolicy.RecomputeAll:
        assert ir.linear.compile()(rs, seeds).item() == pytest.approx(
            push(*seeds).item()
        )
        for actual, ref in zip(
            p.grad(policy=policy).compile()(*args), p.grad()(*args), strict=True
        ):
            np.testing.assert_allclose(actual.numpy(), ref.numpy())
    assert calls == [1]


@pytest.mark.parametrize("nonfinite", [float("inf"), float("nan")])
def test_symbolic_zero_elides_matrix_path_and_concrete_zero_obeys_ieee(nonfinite):
    a = Tensor.ones((2, 2), dtype="float64")
    b = Tensor.full((2, 2), nonfinite, dtype="float64")
    p = make_ir(lambda x, y: {"m": x @ y, "skip": x.detach()}, a, b)
    _, m = p.linearize()(a, b)

    def evaluate(i):
        d = Tangent.Zero if i % 2 else a.zeros_like()
        out = m.apply_symbolic(d, a)
        assert out["skip"] is Tangent.Zero
        if i % 2:
            np.testing.assert_array_equal(out["m"].numpy(), 2)
        else:
            assert np.isnan(out["m"].numpy()).all()

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(evaluate, range(16)))
    assert (
        m.transpose().apply_symbolic({"m": Tangent.Zero, "skip": a})
        == (Tangent.Zero,) * 2
    )
    with pytest.raises(AutogradError, match="SeedMismatch"):
        m.apply_symbolic(Tangent.Zero, Tensor(1.0))
    with pytest.raises(AutogradError, match="SeedMismatch"):
        m.apply_symbolic(Tangent.NoTangent, a)


def test_inactive_output_skips_singular_reverse_coefficient():
    x = Tensor(0.0)
    p = make_ir(lambda t: (t.sqrt(), t + t), x)
    pair = p.linearize_ir(policy=RematPolicy.RecomputeAll)
    assert pair.jvp_symbolic((x,), (Tangent.Zero,))[1] == (Tangent.Zero,) * 2
    one = Tensor(1.0)
    assert pair.vjp_symbolic((x,), (Tangent.Zero, one))[0].item() == 2
    assert np.isnan(pair.vjp_symbolic((x,), (x, one))[0].item())
    n = Tensor(2, dtype="int64")
    _, mapping = make_ir(lambda t, i: (t * i, i), x, n).linearize()(x, n)
    assert mapping.apply_symbolic(Tangent.Zero, Tangent.NoTangent) == (
        Tangent.Zero,
        Tangent.NoTangent,
    )


def test_effect_boundaries_budget_and_dynamic_loop():
    x = Tensor.ones((4,), dtype="float64")
    key = RandomKey(41)
    p = make_ir(lambda t: (t * t.random_uniform(key)).sum(), x)
    with pytest.raises(ValueError, match="budget"):
        p.linearize(policy=RematPolicy.MemoryBudget(31))
    pair = p.linearize_ir(policy=RematPolicy.RecomputeAll)
    assert pair.residual_schema.activation_bytes == 32
    assert len(pair.primal.effects) == 1
    assert not pair.linear.effects and not pair.transposed.effects
    np.testing.assert_array_equal(pair.grad(x)[0].numpy(), p.grad()(x)[0].numpy())

    # A scalar summary of an effect can fit even when the draw itself cannot.
    mixed = make_ir(lambda t: (t * t.random_uniform(key).sum() + t.sin()).sum(), x)
    small = mixed.linearize_ir(policy=RematPolicy.MemoryBudget(8))
    assert small.residual_schema.activation_bytes == 8
    assert not small.linear.effects
    np.testing.assert_allclose(small.grad(x)[0].numpy(), mixed.grad()(x)[0].numpy())

    loop = make_ir(
        lambda t: while_loop(lambda v: v.lt_scalar(4), lambda v: v * 2, t, max_steps=2),
        Tensor(1.0),
    )
    remat = loop.linearize(policy=RematPolicy.RecomputeAll)
    assert remat(Tensor(1.0))[1](Tensor(1.0)).item() == 4
    with pytest.raises(ValueError, match="max_steps"):
        remat(Tensor(0.0))


def test_partial_evaluation_reports_source_in_original_program():
    p = make_ir(lambda x, w: x * w.exp(), TensorSpec(()), TensorSpec(()))
    saved = p.partial_eval([False, True]).residual_schema
    assert saved.saved[0].source.kind == "intermediate"
    assert saved.saved[0].consumers == [0]
    recompute = p.partial_eval([False, True], policy="recompute").residual_schema
    assert recompute.saved[0].source.index == 1
    assert recompute.recomputed[0].source.kind == "recomputed"
    assert recompute.recomputed[0].consumers == [1]
