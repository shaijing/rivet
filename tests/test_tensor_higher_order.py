import math

import numpy as np
import pytest

import rivet as rv
from rivet import Tensor


def scalar(x):
    return Tensor(float(x), dtype="float64")


def derivative(f):
    return lambda x: rv.grad(f, x)


@pytest.mark.parametrize(
    "name",
    [
        "exp",
        "expm1",
        "log",
        "log1p",
        "sqrt",
        "rsqrt",
        "recip",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "sigmoid",
        "erf",
        "softplus",
        "silu",
        "gelu",
        "gelu_erf",
        "deg2rad",
        "rad2deg",
        "abs",
        "relu",
        "leaky_relu",
        "square",
        "floor",
        "ceil",
        "round",
        "sign",
        "trunc",
    ],
)
def test_grad_and_jet_against_four_numerical_derivatives(name):
    # Fit a local polynomial using only primal samples. Stay within a smooth
    # branch for piecewise functions and inside the domain of inverse functions.
    x0 = 1.7 if name == "acosh" else 0.61
    x = scalar(x0)

    def f(a):
        return getattr(a, name)()

    nodes = np.arange(-5, 6) * 0.009
    values = np.array([f(scalar(x0 + t)).numpy().item() for t in nodes])
    coeff = np.polynomial.polynomial.polyfit(nodes, values - values[5], 10)
    _, series = rv.jet(f, x, [scalar(1), scalar(0), scalar(0), scalar(0)])
    for order, term in enumerate(series, 1):
        f = derivative(f)
        expected = math.factorial(order) * coeff[order]
        actual = f(x).numpy()
        np.testing.assert_allclose(
            actual, expected, atol=[1e-9, 1e-8, 1e-7, 2e-5][order - 1], rtol=1e-6
        )
        np.testing.assert_allclose(term.numpy(), actual, atol=1e-10, rtol=1e-10)


def test_mixed_power_at_zero_exponent():
    h = rv.hessian(lambda x, y: x.pow(y), (scalar(2), scalar(0)))
    np.testing.assert_allclose(
        [[v.numpy().item() for v in row] for row in h],
        [[0.0, 0.5], [0.5, math.log(2) ** 2]],
    )


def test_product_zero_polynomial_and_mixed_axes():
    x = scalar(0)

    def f(t):
        return Tensor.stack([t, t, t, t, scalar(3)]).prod()

    _, terms = rv.jet(f, x, [scalar(1), x, x, x])
    for term, expected in zip(terms, [0.0, 0.0, 0.0, 72.0], strict=True):
        f = derivative(f)
        assert term.numpy() == f(x).numpy() == expected
    a = Tensor.from_numpy(
        np.array([[[0.0, 1.0], [0.0, 2.0]], [[3.0, 4.0], [5.0, 6.0]]])
    )

    def f(t):
        return t.prod((0, 2), keepdim=True)

    np.testing.assert_allclose(rv.jacrev(f, a).numpy(), rv.jacfwd(f, a).numpy())


@pytest.mark.parametrize("shape", [(), (3,), (2, 3), (0,), (2, 0, 3)])
def test_dense_jacobian_layout_and_empty_axes(shape):
    x = Tensor.from_numpy(np.full(shape, 2.0, dtype=np.float64))
    identity = np.eye(math.prod(shape)).reshape(shape + shape)
    for jac in [rv.jacfwd, rv.jacrev]:
        j = jac(lambda a: a.square(), x)
        assert j.shape == shape + shape
        np.testing.assert_array_equal(j.numpy(), 4 * identity)
    h = rv.hessian(lambda a: a.square().sum(), x)
    np.testing.assert_array_equal(h.numpy(), 2 * identity)


def test_multi_input_and_output_blocks():
    calls = 0

    def f(x, y):
        nonlocal calls
        calls += 1
        return [x * y, x.dot(x)]

    x = Tensor.from_numpy(np.array([1.0, 2.0]))
    xs = (x, scalar(3))
    for jac in [rv.jacfwd, rv.jacrev]:
        j = jac(f, xs)
        assert isinstance(j, list) and isinstance(j[0], tuple)
        np.testing.assert_allclose(j[0][0].numpy(), 3 * np.eye(2))
        np.testing.assert_allclose(j[0][1].numpy(), [1, 2])
        np.testing.assert_allclose(j[1][0].numpy(), [2, 4])
        assert j[1][1].numpy() == 0.0
    h = rv.hessian(f, xs)
    assert calls == 3
    np.testing.assert_allclose(h[0][1][0].numpy(), np.eye(2))
    np.testing.assert_allclose(h[0][0][1].numpy(), np.eye(2))
    np.testing.assert_allclose(h[1][0][0].numpy(), 2 * np.eye(2))


def test_jet_options_tree_composition_and_callback_count():
    calls = 0

    def f(x, y):
        nonlocal calls
        calls += 1
        return (x * y, x + y, scalar(7))

    x, y = scalar(1), scalar(2)
    terms = ([scalar(2), scalar(3), scalar(0)], [scalar(3), scalar(4), scalar(0)])
    _, (product, total, constant) = rv.jet(f, (x, y), terms, factorial_scaled=False)
    assert calls == 1
    np.testing.assert_allclose([t.numpy().item() for t in product], [7, 16, 17])
    np.testing.assert_allclose([t.numpy().item() for t in total], [5, 7, 0])
    np.testing.assert_allclose([t.numpy().item() for t in constant], 0)
    _, empty = rv.jet(lambda t: t, x, [])
    assert empty == []
    seeds = [x] + [scalar(0)] * 9
    _, s = rv.jet(lambda t: t.exp().sin(), x, seeds)
    assert len(s) == 10
    _, s = rv.jet(lambda t: t.exp(), x, seeds)
    np.testing.assert_allclose([d.numpy().item() for d in s], math.e)
    _, s = rv.jet(lambda t: rv.grad(lambda u: u.powf(4), t), x, seeds[:3])
    np.testing.assert_allclose([d.numpy().item() for d in s], [12, 24, 24])
    d = rv.grad(lambda t: rv.jet(lambda u: u.powf(4), t, seeds[:3])[1][-1], x)
    assert d.numpy() == 24.0


def test_errors_restore_outer_scope():
    x = scalar(1)
    with pytest.raises(ValueError, match="equal order"):
        rv.jet(lambda a, b: a + b, (x, x), ([x], [x, x]))
    with pytest.raises(ValueError, match="shape"):
        rv.jet(lambda t: t, x, [Tensor([1.0])])
    with pytest.raises(ValueError, match="floating"):
        rv.jacfwd(lambda t: t.gt(0.0), x)

    def fail(t):
        raise KeyError("sentinel")

    for func in (rv.jacfwd, rv.jacrev, rv.hessian, lambda f, t: rv.jet(f, t, [x, x])):
        with pytest.raises(KeyError, match="sentinel"):
            func(fail, x)
        assert rv.TransformContext.current() is None


def test_aliased_inputs_have_independent_derivative_slots():
    x = scalar(2)
    da, db = rv.grad(lambda a, b: a * b, (x, x))
    assert da.numpy() == db.numpy() == 2
    _, dy = rv.jvp(lambda a, b: a * b, (x, x), (scalar(1), scalar(-2)))
    assert dy.numpy() == -2.0
    np.testing.assert_array_equal(
        [
            [t.numpy().item() for t in row]
            for row in rv.hessian(lambda a, b: a * b, (x, x))
        ],
        [[0.0, 1.0], [1.0, 0.0]],
    )


def test_jacobian_composition_and_series():
    x = Tensor.from_numpy(np.array([0.7, 1.2, 0.8]))
    v = Tensor.from_numpy(np.array([-0.4, 0.2, 0.1]))

    def f(a):
        return a.softmax(0).mul(a).sum()

    h = rv.hessian(f, x)
    np.testing.assert_allclose(h.numpy(), h.numpy().T, atol=1e-12)
    _, expected = rv.jvp(lambda a: rv.grad(f, a), x, v)
    np.testing.assert_allclose(h.mv(v).numpy(), expected.numpy(), atol=1e-12)
    _, ds = rv.jet(f, x, [v, x.zeros_like()])
    np.testing.assert_allclose(ds[1].numpy(), v.dot(expected).numpy(), atol=1e-12)
    _, nested = rv.jet(
        lambda t: rv.jet(lambda u: u.powf(3.0), t, [t, t])[1][1],
        scalar(2),
        [scalar(1), scalar(0)],
    )
    np.testing.assert_allclose([t.numpy().item() for t in nested], [108, 108])


@pytest.mark.skipif(not rv.cuda.is_available(), reason="requires CUDA")
def test_cuda_dense_and_taylor():
    x = Tensor([1.0, 2.0], dtype="float32").cuda()
    g = rv.hessian(lambda a: a.square().sum(), x)
    assert g.device == x.device
    np.testing.assert_allclose(g.cpu().numpy(), 2 * np.eye(2))
    _, d = rv.jet(lambda t: t.square(), x, [x, x.zeros_like()])
    np.testing.assert_allclose(d[1].cpu().numpy(), [2, 8])


def test_jet_frames_are_independent_of_order_and_restore_the_parent():
    ctx = rv.TransformContext
    assert ctx.scope("jet", ctx.current).kind == "jet"
    x, one, zero = scalar(2), scalar(1), scalar(0)
    escaped = []

    def outer(t):
        frame = ctx.current()
        assert ctx.depth() == 1
        assert t.trace_frame == frame and frame.kind == "jet"
        assert not t.primal().is_tracer
        escaped.append(t)

        def inner(u):
            assert ctx.depth() == 2
            assert u.trace_frame.kind == "jet" and u.trace_frame != frame
            assert u.primal().trace_frame == frame
            assert ctx.with_parent(ctx.current) == frame
            return u * t

        _, terms = rv.jet(inner, t, [one, zero])
        assert ctx.current() == frame
        assert terms[0].trace_frame == frame
        return terms[0]

    _, ds = rv.jet(outer, x, [one] + [zero] * 7)
    np.testing.assert_array_equal([d.numpy().item() for d in ds], [1] + [0] * 7)
    assert ctx.current() is None
    with pytest.raises(RuntimeError, match="inactive"):
        escaped[0].sin()


def test_static_jet_strategies_and_linear_lists():
    kinds = {
        row["name"]: rv.Primitive(row["name"]).jet_kind for row in Tensor.op_registry()
    }
    assert set(kinds.values()) == {
        "independent",
        "zero",
        "linear",
        "bilinear",
        "composite",
        "recurrence",
        "non_differentiable",
    }
    assert kinds["stack"] == kinds["chunk"] == "linear"
    assert kinds["exp"] == "recurrence"
    assert kinds["matmul"] == "bilinear"
    assert kinds["prod_all"] == "recurrence"
    x = scalar(2)

    def f(t):
        return Tensor.stack([t, x, t.exp()]).chunk(3)

    _, (first, constant, last) = rv.jet(f, x, [scalar(1), scalar(0)])
    np.testing.assert_array_equal([t.numpy().item() for t in first], [1, 0])
    np.testing.assert_array_equal([t.numpy().item() for t in constant], [0, 0])
    np.testing.assert_allclose([t.numpy().item() for t in last], math.exp(2))


def test_jet_jvp_composition_through_product():
    x, one, zero = scalar(2), scalar(1), scalar(0)

    def cube(t):
        return Tensor.stack([t, t, t]).prod()

    _, d = rv.jvp(lambda t: rv.jet(cube, t, [one, zero])[1][1], x, one)
    assert d.numpy() == 6
    _, ds = rv.jet(lambda t: rv.jvp(cube, t, one)[1], x, [one, zero])
    np.testing.assert_allclose([t.numpy().item() for t in ds], [12, 6])


@pytest.mark.parametrize("method", ["qr", "svd", "cholesky", "eigh", "inv", "det"])
def test_matrix_series_on_independent_curved_directions(method):
    # Coefficients are unrelated across degrees, so every mixed product
    # in the factorization recurrences contributes independently.
    rng = np.random.default_rng(311)
    a = np.array([[4.0, 0.2, -0.5], [0.2, 2.0, 0.2], [-0.5, 0.2, 3.0]])
    coeffs = [a]
    for _ in range(4):
        b = rng.normal(size=a.shape) * 0.1
        coeffs.append(b + b.T)
    inp = [Tensor.from_numpy(v) for v in coeffs]
    value, terms = rv.jet(
        lambda x: getattr(x, method)(), inp[0], inp[1:], factorial_scaled=False
    )
    if isinstance(value, Tensor):
        value, terms = (value,), (terms,)
    factors = [
        [p.numpy()] + [d.numpy() for d in ds]
        for p, ds in zip(value, terms, strict=True)
    ]

    def product(left, right):
        return [sum(left[j] @ right[i - j] for j in range(i + 1)) for i in range(5)]

    def transpose(xs):
        return [v.T for v in xs]

    def orthogonal(xs):
        np.testing.assert_allclose(
            product(transpose(xs), xs), [np.eye(3)] + [np.zeros_like(a)] * 4, atol=1e-12
        )

    if method == "det":
        # Direct polynomial expansion along permutations, without an inverse.
        from itertools import permutations

        reference = np.zeros(5)
        for perm in permutations(range(3)):
            sign = (-1) ** sum(
                perm[i] > perm[j] for i in range(3) for j in range(i + 1, 3)
            )
            term = np.array([float(sign)])
            for i, j in enumerate(perm):
                term = np.convolve(term, [c[i, j] for c in coeffs])[:5]
            reference += term
        np.testing.assert_allclose(factors[0], reference, atol=1e-12)
        return
    if method == "inv":
        np.testing.assert_allclose(
            product(coeffs, factors[0]),
            [np.eye(3)] + [np.zeros_like(a)] * 4,
            atol=1e-12,
        )
        return
    if method == "qr":
        q, r = factors
        orthogonal(q)
        rebuilt = product(q, r)
    elif method == "svd":
        u, s, vt = factors
        orthogonal(u)
        orthogonal(transpose(vt))
        rebuilt = product(product(u, list(map(np.diag, s))), vt)
    elif method == "eigh":
        s, v = factors
        orthogonal(v)
        rebuilt = product(product(v, list(map(np.diag, s))), transpose(v))
    else:
        (l,) = factors
        rebuilt = product(l, transpose(l))
    np.testing.assert_allclose(rebuilt, coeffs, atol=1e-12)


def test_jet_integer_powers_at_zero_and_fixed_exponents():
    x = Tensor.from_numpy(np.zeros(5))
    seeds = [x.ones_like(), x, x, x]
    powers = Tensor.from_numpy(np.arange(5, dtype=np.int32))
    _, ds = rv.jet(lambda t: t.powi(powers), x, seeds)
    expected = np.diag([1, 1, 2, 6, 24])[1:]
    np.testing.assert_array_equal([d.numpy() for d in ds], expected)


def test_jet_multilinear_einsum_and_weighted_histogram():
    x = Tensor.from_numpy(np.array([1.0, 2.0, 3.0]))
    _, ds = rv.jet(
        lambda t: Tensor.einsum("i,i,i->", [t, t, t]),
        x,
        [x.ones_like(), x.zeros_like(), x.zeros_like()],
    )
    np.testing.assert_allclose([d.numpy().item() for d in ds], [42.0, 36.0, 18.0])
    _, (counts, edges) = rv.jet(
        lambda t: t.histogram(2, weights=t.square()), x, [x.ones_like(), x.zeros_like()]
    )
    np.testing.assert_allclose([d.numpy().sum() for d in counts], [12.0, 6.0])
    np.testing.assert_allclose([d.numpy() for d in edges], [np.ones(3), np.zeros(3)])


def test_zero_series_and_raw_coefficients_above_factorial_range():
    x = scalar(2)
    coeffs = [None] * 200
    coeffs[99] = scalar(1)

    def f(t, constant):
        assert rv.TransformContext.depth() == 1
        assert t.trace_frame.kind == "jet"
        assert not t.primal().is_tracer
        assert not constant.is_tracer
        return t.square() + constant

    y, terms = rv.jet(f, (x, x), (coeffs, [None] * 200), factorial_scaled=False)
    assert y.numpy() == 6
    expected = np.zeros(200)
    expected[99], expected[199] = 4, 1
    np.testing.assert_array_equal([t.numpy().item() for t in terms], expected)
    _, zero = rv.jet(lambda t: t.log(), x, [None] * 200)
    np.testing.assert_array_equal([t.numpy().item() for t in zero], 0)
    with pytest.raises(ValueError, match="shape"):
        rv.jet(lambda t: t, x, [None, Tensor([0.0], dtype="float64")])


def test_zero_primal_of_outer_tracer_is_an_active_coefficient():
    def f(v):
        return rv.jet(lambda t: t.square(), scalar(3), [None, v, None])[1][1]

    assert rv.grad(f, scalar(0)).numpy() == 6
    _, ds = rv.jet(f, scalar(0), [scalar(1), None])
    np.testing.assert_allclose([t.numpy().item() for t in ds], [6, 0])


@pytest.mark.parametrize(
    "method",
    [
        "exp",
        "expm1",
        "log",
        "log1p",
        "sin",
        "cos",
        "tanh",
        "sigmoid",
        "silu",
        "softplus",
        "erf",
        "sqrt",
        "recip",
    ],
)
def test_sparse_coefficients_preserve_even_analytic_curves(method):
    x = scalar(1.25)

    def fun(t):
        return getattr(t, method)()

    _, compressed = rv.jet(
        fun, x, [scalar(0.25), None, scalar(-0.125)], factorial_scaled=False
    )
    _, expanded = rv.jet(
        fun,
        x,
        [None, scalar(0.25), None, None, None, scalar(-0.125)],
        factorial_scaled=False,
    )
    np.testing.assert_array_equal([v.numpy().item() for v in expanded[::2]], 0)
    np.testing.assert_allclose(
        [v.numpy().item() for v in expanded[1::2]],
        [v.numpy().item() for v in compressed],
        atol=1e-14,
    )


@pytest.mark.parametrize("method", ["qr", "svd", "eigh", "det", "inv", "cholesky"])
def test_matrix_series_with_missing_degrees(method):
    x = Tensor.from_numpy(np.array([[4.0, 0.5], [0.5, 2.0]]))
    v = Tensor.from_numpy(np.array([[0.25, 0.3], [0.3, -0.1]]))

    def f(t):
        return getattr(t, method)()

    base, ds = rv.jet(f, x, [v, None], factorial_scaled=False)
    _, sparse = rv.jet(f, x, [None, v, None, None], factorial_scaled=False)
    if isinstance(base, Tensor):
        ds, sparse = (ds,), (sparse,)
    for row, expanded in zip(ds, sparse, strict=True):
        for zero in expanded[::2]:
            np.testing.assert_array_equal(zero.numpy(), 0)
        for a, b in zip(row, expanded[1::2], strict=True):
            np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-13)


def test_sparse_convolution_bias_without_signal_or_kernel_terms():
    x = Tensor.from_numpy(np.arange(9.0).reshape(1, 3, 3))
    w = Tensor.from_numpy(np.ones((1, 1, 2, 2)))
    b = Tensor.from_numpy(np.array([0.25]))
    _, ds = rv.jet(lambda t: x.conv2d(w, t), b, [None, b.ones_like(), None])
    for t, expected in zip(ds, [0.0, 1.0, 0.0], strict=True):
        np.testing.assert_array_equal(t.numpy(), expected)


@pytest.mark.skipif(not rv.cuda.is_available(), reason="requires CUDA")
def test_cuda_symbolic_zero_terms():
    x = Tensor([1.0, 2.0], dtype="float32").cuda()
    _, ds = rv.jet(
        lambda t: t.square(), x, [None, x, None, None], factorial_scaled=False
    )
    for t, c in zip(ds, [0.0, 2.0, 0.0, 1.0], strict=True):
        assert t.device == x.device
        np.testing.assert_array_equal(t.cpu().numpy(), np.array([1.0, 4.0]) * c)


def test_indexed_million_degree_jet():
    y, terms = rv.jet_indexed(Tensor.exp, scalar(0), {400_000: scalar(1)}, 1_000_000)
    assert y.numpy().item() == 1
    assert {n: t.numpy().item() for n, t in terms.items()} == {400_000: 1, 800_000: 0.5}
    _, (product, constant) = rv.jet_indexed(
        lambda x, y: (x * y, scalar(2)),
        (scalar(2), scalar(3)),
        ({7: scalar(2)}, {9: scalar(3)}),
        16,
    )
    assert {n: t.numpy().item() for n, t in product.items()} == {7: 6, 9: 6, 16: 6}
    assert constant == {}
    _, d = rv.jet_indexed(
        Tensor.square, scalar(1), {2: scalar(2)}, 4, factorial_scaled=True
    )
    assert {n: t.numpy().item() for n, t in d.items()} == {2: 4, 4: 24}
    for invalid in (0, 5):
        with pytest.raises(ValueError, match="degrees"):
            rv.jet_indexed(Tensor.exp, scalar(0), {invalid: scalar(1)}, 4)


@pytest.mark.parametrize("kind", ["jit", "vmap"])
def test_jet_structural_signature_across_scopes(kind):
    ctx = rv.TransformContext
    x = scalar(2)
    cache = {}

    def apply(t):
        spec, leaves = t.jet_parts()
        assert isinstance(spec, rv.JetSpec)
        assert spec.order == 6 and spec.degrees == [3]
        cached = cache.setdefault(spec, spec)
        with pytest.raises(ValueError, match="leaf count"):
            cached.bind(leaves[:1])
        with pytest.raises(ValueError, match="current trace"):
            cached.bind([t, leaves[1]])
        with pytest.raises(ValueError, match="shape"):
            cached.bind([leaves[0], leaves[1].unsqueeze(0)])
        return cached.bind([v.unsqueeze(0) for v in leaves]).square()

    for value in (0, 1):
        _, d = ctx.scope(
            kind, lambda value=value: rv.jet_indexed(apply, x, {3: scalar(value)}, 6)
        )
        assert set(d) == {3, 6}
        np.testing.assert_array_equal(d[3].numpy(), [4 * value])
    _, d = rv.jet_indexed(
        lambda t: ctx.scope(kind, lambda: apply(t)), x, {3: scalar(2)}, 6
    )
    np.testing.assert_array_equal(d[6].numpy(), [4])
    assert len(cache) == 1 and ctx.depth() == 0
    spec = next(iter(cache))
    with pytest.raises(ValueError, match="active Jet"):
        spec.bind([x, x])
    with pytest.raises(ValueError, match="order"):
        rv.jet_indexed(lambda t: spec.bind([x, x]), x, {}, 7)
    assert ctx.depth() == 0


def test_jet_parts_preserve_outer_grad():
    def inner(t):
        spec, leaves = t.jet_parts()
        return spec.bind(leaves).exp()

    def f(x):
        return rv.jet_indexed(inner, x, {2: scalar(1)}, 4)[1][4]

    assert rv.grad(f, scalar(0)).numpy().item() == pytest.approx(0.5)


def test_indexed_stable_normalization_recurrences():
    # log(exp(a+t)+exp(a-t)) = a + log(2) + t²/2 - t⁴/12 + ...
    x = Tensor.from_numpy(np.array([[1000.0, 1000.0], [-1000.0, -1000.0]]))
    v = Tensor.from_numpy(np.array([[1.0, -1.0], [1.0, -1.0]]))
    _, (p, l, s) = rv.jet_indexed(
        lambda t: (t.softmax(), t.log_softmax(), t.log_sum_exp(-1)),
        x,
        {100_000: v},
        400_000,
    )
    np.testing.assert_allclose(p[300_000].numpy(), -v.numpy() / 6)
    np.testing.assert_allclose(l[200_000].numpy(), -0.5)
    np.testing.assert_allclose(l[400_000].numpy(), 1 / 12)
    np.testing.assert_allclose(s[400_000].numpy(), -1 / 12, atol=1e-12)


@pytest.mark.parametrize("kind", ["vmap", "jit"])
def test_dense_zero_signature_is_static_under_staging(kind):
    def identity(t):
        spec, leaves = t.jet_parts()
        assert spec.degrees == [2]
        return spec.bind(leaves)

    rv.TransformContext.scope(
        kind, lambda: rv.jet(identity, scalar(1), [None, scalar(0)])
    )
    _, d = rv.jet_indexed(identity, scalar(1), {2: scalar(0)}, 2)
    assert set(d) == {2}
