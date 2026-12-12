"""Checked custom derivative programs across eager and staged boundaries."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    Tangent,
    backward_many,
    checkpoint,
    custom_jvp,
    custom_vjp,
    grad,
    jit,
    jvp,
    linearize_symbolic,
    make_ir,
    parallel_backward,
    vjp,
    vmap,
)


def square(x):
    return x.square()


def modified(reverse):
    if reverse:
        f = custom_vjp(square)

        def save(x):
            return f(x), {"primal": [x], "key": ("coefficient", 3)}

        def pull(saved, seed):
            assert saved["key"] == ("coefficient", 3)
            return 3 * saved["primal"][0] * seed

        f.defvjp(save, pull, supports_higher_order=True)
    else:
        f = custom_jvp(square)

        @f.defjvp
        def push(inputs, directions):
            (x,) = inputs
            return f(x), 3 * x * directions[0]

    return f


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_modified_rule_in_staging_compilation_and_replay(reverse, dtype):
    f = modified(reverse)
    x = Tensor(2, dtype=dtype)
    d = Tensor(5, dtype=dtype)
    seed = Tensor(7, dtype=dtype)
    p = make_ir(f, x)
    assert p.instructions[-1][0].name == ("custom_vjp" if reverse else "custom_jvp")
    p.validate()
    assert p.jvp()(x, d)[1].item() == 30
    assert p.vjp()(x, seed)[0].item() == 42
    assert p.grad().grad()(x)[0].item() == 3
    _, push = p.linearize()(x)
    assert push(d).item() == 30
    assert push.transpose()(seed)[0].item() == 42
    assert push.transpose().transpose()(d).item() == 30
    for op in (f, p, p.optimized(), p.compile(), jit(f)):
        assert op(x).item() == 4
        assert jvp(op, x, d)[1].item() == 30
        assert vjp(op, x)[1](seed).item() == 42
        assert grad(op)(x).item() == 6
        assert grad(grad(op))(x).item() == 3
    assert jit(grad(f))(x).item() == 6
    batch = Tensor([2, 3, 4], dtype=dtype)
    native = jit(vmap(grad(f), strategy="program"))
    np.testing.assert_array_equal(native(batch).numpy(), [6, 9, 12])
    np.testing.assert_array_equal(
        grad(lambda xs: p.vmap(3)(xs).sum())(batch).numpy(), [6, 9, 12]
    )


def test_frozen_integer_residual_and_per_output_symbolic_zeros():
    ids = Tensor([1, 1, 0], dtype="int64")

    @custom_vjp
    def pair(indices, x, y):
        return {"a": x.index_select(indices, 0), "b": x + y}

    def save(i, x, y):
        return pair(i, x, y), ({"indices": i}, x)

    def pull(saved, g):
        meta, x = saved
        return None, x.zeros_like().index_add(meta["indices"], g["a"], 0) + g["b"], None

    # The scatter base is constant zero and therefore has a homogeneous rule.
    pair.defvjp(save, pull, supports_higher_order=True)
    x = Tensor([1.0, 2.0])
    p = make_ir(lambda x, y: pair(ids, x, y), x, x)
    seed = {"a": Tensor([2.0, 3.0, 4.0]), "b": Tensor([1.0, 2.0])}
    for op in [p.vjp(), p.vjp().compile()]:
        gx, gy = op(x, x, seed)
        np.testing.assert_array_equal(gx.numpy(), [5, 7])
        np.testing.assert_array_equal(gy.numpy(), [0, 0])
    x0 = Tensor([0.0, 0.0])
    _, push = linearize_symbolic(pair, ids, x, x)
    y = push(Tangent.NoTangent, Tangent.Zero, Tangent.Zero)
    assert y == {"a": Tangent.Zero, "b": Tangent.Zero}
    assert p.linearize()(x, x)[1](x0, x)["b"].numpy().tolist() == [0.0, 0.0]


def test_first_order_vjp_stays_restricted_through_compilation():
    x = Tensor(3.0)
    f = custom_vjp(square)
    f.defvjp(lambda x: (x.square(), x), lambda x, g: 3 * x * g)
    p = make_ir(f, x)
    assert p.grad()(x)[0].item() == 9
    for compute in (
        p.jvp,
        p.linearize,
        p.grad().grad,
        lambda: grad(grad(p.compile()))(x),
    ):
        with pytest.raises(AutogradError, match="HigherOrderUnsupported"):
            compute()


@pytest.mark.parametrize(
    "bad",
    [
        lambda d: d.square(),
        lambda d: d + 1.0,
        lambda d: d * d.stop_gradient(),
        lambda d: d.reshape((1,)),
    ],
)
def test_invalid_staged_rules_fail_during_registration(bad):
    @custom_jvp
    def wrong(x):
        return x.square()

    @wrong.defjvp
    def jvp_rule(p, d):
        return p[0].square(), bad(d[0])

    with pytest.raises(AutogradError, match="InvalidProgram"):
        make_ir(wrong, Tensor(1.0))


def test_compiled_program_has_no_python_callback_dependency_and_preserves_parallel_add():
    class Rule:
        def __call__(self, p, d):
            return square(*p), 3 * p[0] * d[0]

    f = custom_jvp(square)
    cb = Rule()
    f.defjvp(cb)
    compiled = make_ir(f, Tensor(1.0)).compile()
    cb.handle = compiled
    ref = weakref.ref(cb)
    del f, cb
    gc.collect()
    assert ref() is None
    x = Tensor(2.0)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda _: grad(compiled)(x).item(), range(8))) == [6] * 8
    assert grad(lambda z: checkpoint(compiled, z))(x).item() == 6
    t = x.require_grad()
    with parallel_backward(2):
        backward_many([compiled(t), compiled(t)])
    assert t.grad.item() == 12


def test_program_rule_api_and_failure_recovery():
    x = Tensor(3.0)
    p = make_ir(square, x)
    r = make_ir(lambda t, d: 3 * t * d, x, x)
    assert p.custom_jvp(r).grad()(x)[0].item() == 9
    assert p.custom_vjp(r, supports_higher_order=True).jvp()(x, x)[1].item() == 27
    with pytest.raises(AutogradError):
        p.custom_jvp(make_ir(lambda t, d: d.square(), x, x))
    assert p.grad()(x)[0].item() == 6


@pytest.mark.parametrize("reverse", [True, False])
def test_symbolic_zero_results_and_method_descriptors(reverse):
    if reverse:
        f = custom_vjp(Tensor.square)
        f.defvjp(
            lambda x: (f(x), None), lambda *_: Tangent.Zero, supports_higher_order=True
        )
    else:
        f = custom_jvp(Tensor.square)

        @f.defjvp
        def derivative(inputs, _):
            return f(*inputs), Tangent.Zero

    x = Tensor(2.0)
    p = make_ir(f, x)
    for op in (f, p, p.compile()):
        y, dy = jvp(op, x, x)
        assert y.item() == 4.0
        assert dy.item() == 0.0
        assert grad(op)(x).item() == 0.0
    assert p.linearize()(x)[1](x).item() == 0.0


@pytest.mark.parametrize("transform", [vjp, linearize_symbolic])
@pytest.mark.parametrize("reverse", [True, False])
def test_eager_callback_cycles_release_and_external_owners_survive(transform, reverse):
    class Rule:
        def __call__(self, x, g):
            if reverse:
                return x * g
            return x[0].square(), x[0] * g[0]

    def capture():
        rule = Rule()
        if reverse:
            f = custom_vjp(Tensor.square)
            f.defvjp(lambda x: (x.square(), x), rule, supports_higher_order=True)
        else:
            f = custom_jvp(Tensor.square)
            f.defjvp(rule)
        _, handle = transform(lambda x: f(x + x), Tensor(2.0))
        rule.handle = handle
        return weakref.ref(rule), handle

    ref, handle = capture()
    alias = handle
    del handle
    gc.collect()
    assert ref() is not None
    assert alias(Tensor(1.0)).item() == 8
    del alias
    gc.collect()
    assert ref() is None


def test_eager_callback_cycle_with_simultaneous_consumer():
    import threading

    from rivet.autograd import linearize

    started = threading.Event()
    finish = threading.Event()

    class Rule:
        owner = None

        def __call__(self, inputs, directions):
            if self.owner is not None:
                started.set()
                assert finish.wait(5)
            return inputs[0].square(), inputs[0] * directions[0]

    def make():
        rule = Rule()
        op = custom_jvp(Tensor.square)
        op.defjvp(rule)
        _, handle = linearize(op, Tensor(3.0))
        rule.owner = handle
        return weakref.ref(rule), handle

    ref, push = make()
    with ThreadPoolExecutor(2) as pool:
        future = pool.submit(push.apply, Tensor(2.0))
        assert started.wait(5)
        gc.collect()
        assert ref() is not None
        finish.set()
        assert push.apply_once(Tensor(1.0)).item() == 3
        assert future.result().item() == 6
    gc.collect()
    assert ref() is None
    with pytest.raises(AutogradError, match="Consumed"):
        push(Tensor(1.0))


@pytest.mark.parametrize("reverse", [True, False])
def test_eager_freeze_disposes_callbacks_but_keeps_residuals(reverse):
    from rivet.autograd import linearize

    class Rule:
        def __call__(self, p, d):
            if reverse:
                return 3 * p * d[0] - d[1].astype("float64")
            return operation(*p), (3 * p[0] * d[0], -d[0].astype("float32"))

    def operation(t):
        return t.square(), t.astype("float32")

    f = (custom_vjp if reverse else custom_jvp)(operation)
    cb = Rule()
    ref = weakref.ref(cb)
    if reverse:
        f.defvjp(lambda t: (operation(t), t), cb, supports_higher_order=True)
    else:
        f.defjvp(cb)
    x = Tensor(2.0)
    _, live = linearize(f, x)
    frozen = live.verified()
    del live, cb, f
    gc.collect()
    assert ref() is None
    y, z = frozen(Tensor(3.0))
    assert (y.item(), z.item(), z.dtype) == (18.0, -3.0, "float32")
    assert (
        frozen.transpose()((Tensor(1.0), Tensor(4, dtype="float32")))[0].item() == 2.0
    )


def test_integer_cotangent_must_have_no_tangent_space():
    ids = Tensor([1, 0], dtype="int64")
    x = Tensor([2.0, 3.0])
    op = custom_vjp(lambda i, t: t.index_select(i, 0))
    op.defvjp(lambda i, t: (op(i, t), None), lambda _, seed: (Tangent.Zero, seed))
    with pytest.raises(ValueError, match="integer cotangent"):
        grad(lambda t: op(ids, t).sum())(x)
    with pytest.raises(ValueError, match="integer cotangent"):
        make_ir(lambda t: op(ids, t), x)
