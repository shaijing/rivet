"""Stage boundaries, residual reuse and observable runtime instructions."""

import numpy as np
import pytest

from rivet import RandomKey, Tensor
from rivet.autograd import (
    TensorSpec,
    checkpoint,
    make_ir,
    partial_eval,
    scan,
    while_loop,
)


def t(x):
    return Tensor(x, dtype="float64")


@pytest.mark.parametrize("policy", ["save", "recompute"])
def test_split_without_values_and_reuse(policy):
    spec = TensorSpec(())
    p = make_ir(lambda x, w: x.sin() * w.exp(), spec, spec)
    pair = partial_eval(p, [False, True], policy=policy)
    assert pair.known_inputs == [False, True]
    assert len(pair.residuals) == 1
    assert pair.known.instruction_count == (1 if policy == "save" else 0)
    assert pair.unknown.instruction_count == (2 if policy == "save" else 3)
    outputs, r = pair.known(t(2))
    assert outputs == ()
    assert r[0].item() == pytest.approx(np.exp(2) if policy == "save" else 2)
    compiled = pair.unknown.compile()
    for x in (0.5, 1.0):
        expected = p(t(x), t(2)).item()
        assert pair.unknown(r, t(x))[0].item() == expected
        assert compiled(r, t(x))[0].item() == pytest.approx(expected)
        assert pair.run(t(x), t(2)).item() == expected


def test_mixed_outputs_dead_code_and_aliases():
    def f(x, params):
        w = params["w"]
        w.sin()
        b = w.exp()
        y = x * b + b
        return x, b, y, w, y, b

    p = make_ir(f, t(0), {"w": t(1)})
    pair = p.partial_eval([False, True])
    assert pair.known.instruction_count == 1
    assert len(pair.residuals) == 1
    assert pair.output_mapping == [
        ("forwarded_input", 0),
        ("known", 0),
        ("unknown", 0),
        ("forwarded_input", 1),
        ("unknown", 0),
        ("known", 0),
    ]
    args = t(3), {"w": t(2)}
    assert [v.item() for v in pair.run(*args)] == [v.item() for v in p(*args)]


@pytest.mark.parametrize("known", [True, False])
def test_empty_stages_and_forwarded_inputs(known):
    p = make_ir(lambda x: (x, x), t(1))
    pair = p.partial_eval([known])
    assert pair.known(*([t(1)] if known else [])) == ((), ())
    assert pair.unknown((), *([] if known else [t(1)])) == ()
    assert [v.item() for v in pair.run(t(2))] == [2, 2]
    q = make_ir(lambda x: x.square(), t(1)).partial_eval([known])
    assert q.run(t(3)).item() == 9


def test_runtime_effects_survive_dead_code_and_all_known_inputs():
    def f(x):
        while_loop(lambda z: z.lt_scalar(8), lambda z: z * 2, x, max_steps=1)
        return x.random_uniform(RandomKey(7))

    p = make_ir(f, t(1))
    pair = p.partial_eval([True])
    assert not pair.known.effects
    assert [e.op for e in pair.unknown.effects] == [e.op for e in p.effects]
    _, r = pair.known(t(1))
    with pytest.raises(ValueError, match="max_steps"):
        pair.unknown(r)
    assert pair.run(t(8)).item() == p(t(8)).item()


def test_invalid_split():
    p = make_ir(lambda x: -x, t(1))
    with pytest.raises(ValueError, match="flag"):
        p.partial_eval([])
    with pytest.raises(ValueError, match="policy"):
        p.partial_eval([True], policy="invalid")


def test_scan_invariant_and_staged_gradient():
    def loss(c, xs, w):
        scale = w.exp()

        def step(a, x):
            b = a + x * scale
            return b, b

        return scan(step, c, xs)[0]

    args = t(0), t([1, 2, 3]), t(1)
    p = make_ir(loss, *args)
    pair = p.partial_eval([False, False, True])
    assert pair.known.instruction_count == 1
    _, residuals = pair.known(args[-1])
    assert sum(r.item() == np.exp(1) for r in residuals if r.shape == ()) == 1
    assert pair.unknown(residuals, *args[:2])[0].item() == p(*args).item()
    grad = p.grad()
    split = grad.partial_eval([False, False, True])
    for a, b in zip(split.run(*args), grad(*args), strict=True):
        np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_checkpoint_stays_at_runtime():
    x = t(1)
    p = make_ir(lambda a: checkpoint(lambda b: b.exp(), a), x)
    pair = p.partial_eval([True])
    assert not pair.known.effects
    assert [e.op for e in pair.unknown.effects] == ["checkpoint"]
    assert pair.run(x).item() == p(x).item()
