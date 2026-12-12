"""Focused behavioral checks for public transforms outside the scalar grid."""

import jax
import jax.custom_batching as batching
import jax.numpy as jnp
import numpy as np
from jax.experimental import jet
from jax.extend import core

from rivet import Tensor
from rivet import autograd as ad

COVERED = {
    "experimental.jet.jet",
    "experimental.jet.jet2",
    "eval_shape",
    "make_jaxpr",
    "fwd_and_bwd",
    "custom_gradient",
    "custom_jvp",
    "custom_jvp.defjvp",
    "custom_batching.custom_vmap",
    "custom_batching.custom_vmap.def_vmap",
    "custom_batching.sequential_vmap",
    "lax.map",
    "lax.scan",
    "lax.switch",
    "numpy.vectorize",
    "lax.custom_linear_solve",
    "lax.custom_root",
    "tree_util.tree_flatten",
    "tree_util.register_pytree_node",
}


def value(t, expected):
    np.testing.assert_allclose(
        t.numpy(), np.asarray(expected), atol=1e-12, rtol=1e-12, strict=True
    )


def trace_and_reuse(t, x):
    def cost(a):
        return (a * a).sum()

    spec = ad.eval_shape(cost, t)
    abstract = jax.eval_shape(cost, x)
    assert spec.shape == abstract.shape and spec.dtype == str(abstract.dtype)
    program = ad.make_ir(cost, t)
    program.validate()
    trace = jax.make_jaxpr(cost)(x)
    assert [op.name for op, _, _ in program.instructions] == ["mul", "sum"]
    assert [step.primitive for step in trace.eqns] == [
        jax.lax.mul_p,
        jax.lax.reduce_sum_p,
    ]
    value(program(t), core.jaxpr_as_fun(trace)(x)[0])
    forward, backward = jax.fwd_and_bwd(cost, argnums=0)
    for a, u in [(t, x), (2 * t, 2 * x)]:
        y, residuals = forward(u)
        primal, pull = ad.vjp(cost, a)
        value(primal, y)
        for seed in [1.0, -2.0]:
            value(pull(Tensor(seed)), backward(residuals, jnp.asarray(seed)))


def custom_rules(t, x):
    def square(a):
        return a * a

    @jax.custom_gradient
    def modified(z):
        return square(z), lambda seed: (3 * z * seed,)

    rule = ad.custom_vjp(square)
    rule.defvjp(lambda z: (square(z), z), lambda z, g: (3 * z * g,))
    value(ad.grad(lambda a: rule(a).sum())(t), jax.grad(lambda a: modified(a).sum())(x))

    def tangent(primals, directions):
        (z,) = primals
        return square(z), 3 * z * directions[0]

    r, j = ad.custom_jvp(square), jax.custom_jvp(square)
    r.defjvp(tangent)
    j.defjvp(tangent)
    value(ad.jvp(r, t, t)[1], jax.jvp(j, (x,), (x,))[1])
    value(ad.grad(lambda a: r(a).sum())(t), jax.grad(lambda a: j(a).sum())(x))

    @ad.custom_vmap
    def rv(z):
        return z * z

    @batching.custom_vmap
    def jv(z):
        return z * z

    def mapped(n, flags, z):
        assert n == 3 and tuple(flags) == (True,)
        return z * z + 1, True

    rv.def_vmap(mapped)
    jv.def_vmap(mapped)
    value(ad.vmap(rv)(t), jax.vmap(jv)(x))
    assert ad.vmap(rv)(t).numpy()[0] == 5
    for reference in (
        jax.vmap(batching.sequential_vmap(square)),
        jnp.vectorize(square),
        lambda a: jax.lax.map(square, a),
    ):
        value(ad.vmap(square)(t), reference(x))


def regions(t, x):
    def step(state, lane):
        updated = state + lane
        return updated, updated * updated

    def f(z):
        return ad.scan(step, Tensor(1.0), z)[1].sum()

    def g(z):
        return jax.lax.scan(step, jnp.asarray(1.0), z)[1].sum()

    value(f(t), g(x))
    value(ad.grad(f)(t), jax.grad(g)(x))

    branches = (lambda z: -z, lambda z: z * z, lambda z: 2 * z)
    for i in [-1, 1, 7]:
        value(ad.switch(i, branches, t), jax.lax.switch(i, branches, x))


def implicit():
    # The implicit zero solves x²=p, away from the singular point p=0.
    def solve_r(op, rhs):
        return rhs / op(Tensor(1.0))

    def solve_j(op, rhs):
        return rhs / op(jnp.asarray(1.0))

    def r_root(p):
        return ad.custom_root(
            lambda y, a: y * y - a,
            Tensor(1.0),
            lambda op, t: (t * t - op(t)).sqrt(),
            solve_r,
            solve_r,
            params=(p,),
        )

    def j_root(p):
        return jax.lax.custom_root(
            lambda y: y * y - p,
            jnp.asarray(1.0),
            lambda op, t: jnp.sqrt(t * t - op(t)),
            solve_j,
        )

    def r_linear(p):
        return ad.custom_linear_solve(
            lambda y, a: y * a, Tensor(3.0), solve_r, solve_r, params=(p,)
        )

    def j_linear(p):
        return jax.lax.custom_linear_solve(
            lambda y: y * p, jnp.asarray(3.0), solve_j, solve_j
        )

    for f, g in [(r_linear, j_linear), (r_root, j_root)]:
        got = ad.value_and_grad(f)(Tensor(2.0))
        ref = jax.value_and_grad(g)(jnp.asarray(2.0))
        for actual, expected in zip(got, ref, strict=True):
            value(actual, expected)


def trees(t, x):
    class Record:
        def __init__(self, tag, payload):
            self.tag = tag
            self.payload = payload

    def flatten(r):
        return (r.payload,), r.tag

    def build(tag, values):
        return Record(tag, values[0])

    ad.register_pytree_node(Record, flatten, build)
    try:
        jax.tree_util.register_pytree_node(Record, flatten, build)
        a = Record("fixed", (t, {"x": -t}))
        b = Record("fixed", (x, {"x": -x}))
        these, local = ad.tree_flatten(a)
        those, ref = jax.tree_util.tree_flatten(b)
        assert local.unflatten(these).tag == ref.unflatten(those).tag == "fixed"
        for actual, expected in zip(these, those, strict=True):
            value(actual, expected)
    finally:
        ad.unregister_pytree_node(Record)


def taylor(t, x):
    def cubic(v):
        return v * v * v

    for name in ("jet", "jet2"):

        def run(lib, z, name=name):
            return getattr(lib, name)(cubic, (z,), ((2 * z, z, -z),))

        y, series = run(ad, t)
        primal, coefficients = run(jet, x)
        value(y, primal)
        for got, expected in zip(series, coefficients, strict=True):
            value(got, expected)


def check():
    data = np.asarray([2.0, -3.0, 1.25], dtype=np.float64)
    t, x = Tensor.from_numpy(data), jnp.asarray(data)
    trace_and_reuse(t, x)
    custom_rules(t, x)
    regions(t, x)
    implicit()
    trees(t, x)
    taylor(t, x)
