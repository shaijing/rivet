"""Checkpoint replay across custom derivatives, compiled draws and scans."""

import gc
import weakref

import numpy as np
import pytest

from rivet import RandomKey, Tensor
from rivet.autograd import (
    AutogradError,
    backward_many,
    checkpoint,
    custom_jvp,
    custom_vjp,
    grad,
    graph,
    is_grad_enabled,
    jvp,
    make_ir,
    parallel_backward,
    scan,
)


def rule(reverse):
    # Use 3x² for the derivative of x² to detect accidental fallback.
    if reverse:
        op = custom_vjp(Tensor.square)

        def forward(x):
            y = x.square()
            return y, y * 3.0

        op.defvjp(
            forward, lambda saved, seed: (saved * seed,), supports_higher_order=True
        )
    else:
        op = custom_jvp(Tensor.square)

        @op.defjvp
        def tangent(p, d):
            return p[0].square(), 3.0 * p[0].square() * d[0]

    return op


@pytest.mark.parametrize("reverse", [True, False])
def test_custom_rule_compiled_draw_and_higher_orders(reverse):
    x = Tensor(2.0)
    key = RandomKey(37)
    scale = key.uniform((), dtype=x.dtype).item()
    compiled = make_ir(lambda t: t * t.random_uniform(key), x).compile()
    op = rule(reverse)

    def f(t):
        return checkpoint(lambda u: compiled(op(u)), t)

    y, dy = jvp(f, x, Tensor(-2.0))
    assert y.item() == pytest.approx(4 * scale)
    assert dy.item() == pytest.approx(-24 * scale)
    assert grad(f)(x).item() == pytest.approx(12 * scale)
    assert grad(grad(f))(x).item() == pytest.approx(12 * scale)
    assert grad(grad(grad(f)))(x).item() == pytest.approx(6 * scale)


def test_nested_scan_counts_saved_bytes_and_recomputation():
    x = Tensor(2.0).require_grad()
    xs = Tensor([1.0, -2.0, 3.0])
    calls = []

    def step(carry, t):
        calls.append(1)
        z = carry + t
        return z, z.square() * z

    def block(a):
        carry, ys = scan(step, a, xs)
        return carry + ys.sum()

    plain = block(x)
    calls.clear()
    y = checkpoint(lambda t: checkpoint(block, t), x)
    assert len(calls) == 3
    assert y.detach().item() == plain.detach().item() == 96
    saved = sum(n.snapshot_bytes for n in y.graph().nodes)
    assert saved == x.storage_bytes == 8
    assert saved < sum(n.snapshot_bytes for n in plain.graph().nodes)
    # Replay of the outer region registers a fresh inner checkpoint.
    for passes in (1, 2):
        assert y.gradients().get(x).item() == 79
        assert len(calls) == 3 + passes * 6


def test_parallel_custom_error_retry_and_release():
    x = Tensor(2.0).require_grad()
    x.square().backward()
    old = x.grad

    class Block:
        def __init__(self):
            self.calls = 0
            self.op = rule(True)
            self.cycle = self

        def __call__(self, t):
            self.calls += 1
            if self.calls == 2:
                raise LookupError("replay failed")
            return self.op(t)

    block = Block()
    weak = weakref.ref(block)
    weak_rule = weakref.ref(block.op)
    roots = checkpoint(block, x), checkpoint(Tensor.square, x)
    del block
    assert sum(n.snapshot_bytes for n in graph(roots).nodes) == 16
    with parallel_backward(2):
        with pytest.raises(LookupError, match="replay failed"):
            backward_many(roots)
        assert x.grad.same_storage(old) and is_grad_enabled()
        backward_many(roots)
    assert old.item() == 4 and x.grad.item() == 20
    assert weak().calls == 3
    del roots
    gc.collect()
    assert weak() is None and weak_rule() is None


@pytest.mark.parametrize("same_source", [False, True])
def test_parent_trace_cannot_capture_another_operand_in_custom_replay(same_source):
    def outer(a, b):
        hidden = a.square() if same_source else b
        op = custom_vjp(Tensor.square)

        def forward(t):
            # Only higher-order replay receives differentiable primals.
            residual = t * hidden if t.requires_grad else t.square()
            return t.square(), residual

        op.defvjp(
            forward, lambda saved, seed: (saved * seed,), supports_higher_order=True
        )
        return grad(lambda t: checkpoint(op, t))(a)

    with pytest.raises(AutogradError, match="captured tracked"):
        grad(outer, (0, 1))(Tensor(2.0), Tensor(3.0))
    assert grad(Tensor.square)(Tensor(2.0)).item() == 4


def test_jax_x64_rematerialized_scan_derivatives():
    jax = pytest.importorskip("jax")

    def step(carry, value):
        z = carry + value
        return z, z * z * z

    xs = [1.0, -2.0, 3.0]

    def model(t):
        return checkpoint(lambda a: scan(step, a, Tensor(xs))[1].sum(), t)

    with jax.enable_x64():
        ref = jax.checkpoint(
            lambda a: jax.lax.scan(step, a, jax.numpy.asarray(xs))[1].sum()
        )
        for order in range(4):
            np.testing.assert_equal(model(Tensor(2.0)).item(), float(ref(2.0)))
            if order < 3:
                model = grad(model)
                ref = jax.grad(ref)
