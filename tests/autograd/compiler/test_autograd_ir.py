"""Source transformations of whole-array programs and structured signatures."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import TensorSpec, eval_shape, grad, make_ir


def scalar(value):
    return Tensor(value, dtype="float64")


def test_abstract_shapes_trace_scope_and_callback_exceptions():
    saved = []

    def describe(xs):
        a, b = xs["pair"]
        saved.append(a)
        return {"values": [(a + b).sin(), (a * b).mean()]}

    # A shape evaluation must not materialize the broadcast result.
    inputs = {"pair": (TensorSpec((1_000_000, 1)), TensorSpec((1, 2048)))}
    result = eval_shape(describe, inputs)
    field, average = result["values"]
    assert isinstance(field, TensorSpec)
    assert field.shape == (1_000_000, 2048)
    assert field.dtype == average.dtype == "float64"
    assert average.shape == ()
    assert len(saved) == 1
    with pytest.raises((ValueError, RuntimeError), match="trace|escaped"):
        saved[0].sin()

    def bad(x):
        raise LookupError("trace aborted")

    with pytest.raises(LookupError, match="trace aborted"):
        make_ir(bad, scalar(2))
    assert make_ir(lambda t: t.square(), scalar(2))(scalar(3)).item() == 9


def test_structured_pushforward_pullback_and_repeated_roots():
    x, y = scalar(2), scalar(-3)

    def f(p, b):
        z = p["inputs"][0] * b
        return {"pair": (z, z), "aux": [p["inputs"][1].detach()]}

    p = {"inputs": [x, scalar(7)]}
    dp = {"inputs": [scalar(5), scalar(9)]}
    f_ir = make_ir(f, p, y)
    values, tangents = f_ir.jvp()(p, y, dp, scalar(4))
    assert [v.item() for v in values["pair"]] == [-6, -6]
    assert [v.item() for v in tangents["pair"]] == [-7, -7]
    assert values["aux"][0].item() == 7
    assert tangents["aux"][0].item() == 0
    seeds = {"pair": (scalar(3), scalar(-2)), "aux": [scalar(10)]}
    back = f_ir.vjp()
    parameters, bias = back(p, y, seeds)
    dx, unused = parameters["inputs"]
    assert (dx.item(), unused.item(), bias.item()) == (-3, 0, 2)
    assert 5 * dx.item() + 4 * bias.item() == -7
    with pytest.raises((TypeError, ValueError)):
        back(p, y, {"pair": seeds["pair"]})
    with pytest.raises(ValueError):
        f_ir.grad()


def test_repeated_ad_and_eager_composition_preserve_history():
    count = 0

    def loss(x):
        nonlocal count
        count += 1
        return x**4 + x.sin()

    fn = make_ir(loss, TensorSpec((), dtype="float64", device="cpu"))
    x = scalar(2)
    for order in range(1, 10):
        fn = fn.grad().optimized()
        (result,) = fn(x)
        polynomial = {1: 32, 2: 48, 3: 48, 4: 24}.get(order, 0)
        assert result.item() == pytest.approx(
            polynomial + np.sin(2 + order * np.pi / 2), abs=1e-12
        )
    assert grad(lambda t: fn(t)[0])(x).item() == pytest.approx(-np.sin(2))
    assert count == 1


def test_mixed_derivatives_of_broadcast_weighted_squared_error():
    row = Tensor.from_numpy(np.array([[1.0], [-2.0]]))
    targets = Tensor.from_numpy(np.array([0.25, -0.5, 1.0]))
    weights = Tensor.from_numpy(np.array([1.5, 2.0, 0.5]))
    f = make_ir(lambda x, y, w: x.weighted_squared_error(y, w), row, targets, weights)
    diff = row.numpy() - targets.numpy()
    expected = (diff**2 * weights.numpy()).sum()
    assert f(row, targets, weights).item() == pytest.approx(expected)
    dx, dy, dw = f.grad()(row, targets, weights)
    np.testing.assert_allclose(
        dx.numpy(), (2 * diff * weights.numpy()).sum(axis=1, keepdims=True)
    )
    np.testing.assert_allclose(dy.numpy(), (-2 * diff * weights.numpy()).sum(axis=0))
    np.testing.assert_allclose(dw.numpy(), (diff**2).sum(axis=0))
    # Two successive directional derivatives in x and w, then d/dx.
    args = (row, targets, weights)
    ux = (row.ones_like(), targets.zeros_like(), weights.zeros_like())
    uw = (row.zeros_like(), targets.zeros_like(), weights.ones_like())
    zeros = tuple(t.zeros_like() for t in args)
    second = f.jvp().jvp()

    def mixed(x):
        return second(x, targets, weights, *ux, *uw, *zeros)[1][1]

    np.testing.assert_array_equal(grad(mixed)(row).numpy(), np.full((2, 1), 6.0))


def test_optimizer_prunes_dead_code_and_shares_equal_subexpressions():
    def f(t):
        t.sqrt().cos()
        return t.exp() + t.exp()

    x = scalar(-0.5)
    raw = make_ir(f, x)
    optimized = raw.optimized()
    assert optimized.instruction_count < raw.instruction_count
    assert optimized(x).item() == raw(x).item()
    with ThreadPoolExecutor(4) as workers:
        values = list(workers.map(optimized.grad(), [x] * 12))
    for (dx,) in values:
        assert dx.item() == pytest.approx(2 * np.exp(-0.5))


@pytest.mark.parametrize("batch", [0, 1, 32, 1024])
def test_vmap_grad_against_loop_and_shared_parameter_gradient(batch):
    rng = np.random.default_rng(519)
    x = Tensor.from_numpy(rng.normal(size=(5, batch))).t()
    w = Tensor.from_numpy(rng.normal(size=5))
    calls = []

    def loss(a, b):
        calls.append(1)
        return (a * b).square().sum()

    lane = make_ir(loss, TensorSpec((5,)), w)
    derivative = lane.grad()
    mapped = derivative.vmap(batch, in_axes=(0, None), out_axes=(0, -1))
    assert (
        mapped.instruction_count
        == derivative.vmap(1, (0, None), (0, -1)).instruction_count
    )
    dx, dw = mapped(x, w)
    assert dx.shape == (batch, 5) and dw.shape == (5, batch)
    np.testing.assert_allclose(dx.numpy(), 2 * x.numpy() * w.numpy() ** 2)
    np.testing.assert_allclose(dw.numpy().T, 2 * w.numpy() * x.numpy() ** 2)
    if batch:
        loop = [derivative(x[i], w) for i in range(batch)]
        np.testing.assert_allclose(dx.numpy(), np.stack([a.numpy() for a, _ in loop]))
        np.testing.assert_allclose(dw.numpy().T, np.stack([b.numpy() for _, b in loop]))
    batched_loss = lane.vmap(batch, in_axes=(0, None))
    total = grad(lambda t: batched_loss(x, t).sum())(w)
    np.testing.assert_allclose(
        total.numpy(), dw.numpy().sum(axis=1), rtol=1e-12, atol=1e-12
    )
    assert calls == [1]


def test_nested_vmap_permutations_matmul_and_unmapped_outputs():
    matrix = Tensor.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    lane = make_ir(
        lambda x, w: ((x @ w).reshape((1, 2)).permute((1, 0)), w),
        TensorSpec((3,)),
        matrix,
    )
    inner = lane.vmap(4, in_axes=(-1, None), out_axes=(1, None))
    outer = inner.vmap(5, in_axes=(1, None), out_axes=(-1, None))
    x = np.arange(60, dtype="float64").reshape(3, 5, 4)
    y, unchanged = outer(Tensor.from_numpy(x), matrix)
    reference = np.einsum("ijk,il->lkj", x, matrix.numpy())
    np.testing.assert_array_equal(y.numpy(), reference[:, :, None, :])
    np.testing.assert_array_equal(unchanged.numpy(), matrix.numpy())
    shared = lane.vmap(2, in_axes=None, out_axes=(None, 0))
    _, broadcast = shared(Tensor.ones((3,), dtype="float64"), matrix)
    np.testing.assert_array_equal(broadcast.numpy(), np.stack([matrix.numpy()] * 2))


def test_invalid_signatures_and_axis_mismatches():
    fn = make_ir(lambda x: x.square(), TensorSpec((3,)))
    with pytest.raises((ValueError, IndexError)):
        fn.vmap(3, in_axes=-3)
    with pytest.raises((ValueError, IndexError)):
        fn.vmap(3, out_axes=2)
    with pytest.raises(ValueError):
        fn.vmap(3, out_axes=None)
    with pytest.raises((ValueError, TypeError)):
        fn.vmap(3, in_axes=(0, 1))
    with pytest.raises(ValueError):
        fn.vmap(3)(Tensor.ones((2, 3), dtype="float64"))
    with pytest.raises((TypeError, ValueError)):
        fn(Tensor.ones((3,), dtype="float32"))


@pytest.mark.parametrize("access", [bool, int, float, lambda t: t.item(), np.asarray])
def test_dynamic_values_cannot_escape_to_python(access):
    with pytest.raises(TypeError, match="dynamic"):
        make_ir(lambda x: access(x), scalar(1))


def test_capture_and_static_shape_branch_without_retaining_callback():
    import gc
    import weakref

    class Model:
        def __init__(self):
            self.bias = Tensor.from_numpy(np.array([-1.5, 2.0]))

        def __call__(self, x):
            if x.ndim == 1:
                return (x + self.bias).sigmoid()
            return x

    model = Model()
    ref = weakref.ref(model)
    traced = make_ir(model, TensorSpec((2,)))
    del model
    gc.collect()
    assert ref() is None
    x = Tensor.from_numpy(np.array([1.0, 0.25]))
    expected = 1 / (1 + np.exp(-np.array([-0.5, 2.25])))
    np.testing.assert_allclose(traced(x).numpy(), expected, rtol=1e-12)
    _, tangent = traced.jvp()(x, x.ones_like())
    np.testing.assert_allclose(tangent.numpy(), expected * (1 - expected), rtol=1e-12)


def test_batched_weighted_error_gradients_and_hessian_actions():
    rng = np.random.default_rng(430)
    rows = Tensor.from_numpy(rng.normal(size=(32, 2, 1)))
    targets = Tensor.from_numpy(rng.normal(size=(3,)))
    weights = Tensor.from_numpy(rng.normal(size=(3,)))
    lane = make_ir(
        lambda x, y, w: x.weighted_squared_error(y, w),
        TensorSpec((2, 1)),
        targets,
        weights,
    )
    per_sample = lane.grad().vmap(32, in_axes=[0, None, None])
    directions = (rows.ones_like(), targets.zeros_like(), weights.zeros_like())
    (dx, dy, dw), (hx, hy, hw) = per_sample.jvp()(rows, targets, weights, *directions)
    diff = rows.numpy() - targets.numpy()
    scaled = 2 * diff * weights.numpy()
    np.testing.assert_allclose(dx.numpy(), scaled.sum(axis=-1, keepdims=True))
    np.testing.assert_allclose(dy.numpy(), -scaled.sum(axis=1))
    np.testing.assert_allclose(dw.numpy(), (diff**2).sum(axis=1))
    np.testing.assert_allclose(
        hx.numpy(), np.full((32, 2, 1), 2 * weights.numpy().sum())
    )
    np.testing.assert_allclose(
        hy.numpy(), np.broadcast_to(-4 * weights.numpy(), (32, 3))
    )
    np.testing.assert_allclose(hw.numpy(), 2 * diff.sum(axis=1))


def test_specialized_program_replays_in_another_trace():
    def score(x, b):
        return (x + b.square()).tanh().sum()

    row = Tensor.from_numpy(np.array([0.25, -0.75]))
    bias = scalar(0.5)
    fn = make_ir(score, row, bias)
    fixed = fn.specialize(None, bias)
    assert fixed.input_specs == (TensorSpec((2,)),)
    assert fixed.output_specs == TensorSpec(())
    assert len(fixed.instructions) == fixed.instruction_count
    assert [op.name for op, _, _ in fixed.instructions].count("constant") == 1
    assert fixed(row).item() == fn(row, bias).item()
    mapped = fixed.vmap(3)
    total = make_ir(lambda t: mapped(t).sum(), TensorSpec((3, 2)))
    x = Tensor.from_numpy(np.arange(6, dtype="float64").reshape(3, 2) / 4)
    (actual,) = total.grad()(x)
    (per_sample,) = fixed.grad().vmap(3)(x)
    expected = 1 - np.tanh(x.numpy() + 0.25) ** 2
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-14)
    np.testing.assert_allclose(per_sample.numpy(), expected, atol=1e-14)
    with pytest.raises(ValueError):
        fn.specialize(None, bias.require_grad())


def test_stateful_draw_rejection_and_partial_evaluation_residuals():
    from rivet import Generator

    rng = Generator(52)
    x = scalar(3)
    with pytest.raises(ValueError, match="random"):
        make_ir(lambda t: t + rng.next_u64(), x)
    assert rng.state == 52
    partial = make_ir(lambda t, b: t * b.square(), x, x).specialize(None, x)
    ((slot, constant),) = partial.residuals
    assert slot == 1 and constant.item() == 9
    assert partial(x).item() == 27


def test_pliron_export_is_isolated_and_preserves_program():
    spec = TensorSpec((2,), dtype="float64")
    program = make_ir(lambda x: (x * x + (x * x).sin(), x.cos()), spec)
    original = program.pliron_ir()
    assert original.count("rivet.mul") == 2
    assert "rivet.tensor" in original and "builtin.fp64" in original
    assert "rivet.cos" in original and "rivet.return" in original
    with ThreadPoolExecutor(max_workers=4) as pool:
        exports = list(pool.map(lambda _: program.pliron_ir(cse=True), range(8)))
    assert all(text.count("rivet.mul") == 1 for text in exports)
    assert program.pliron_ir() == original

    assert "rivet.tanh" in make_ir(lambda x: x.sin().tanh(), spec).pliron_ir()
    broadcast = make_ir(lambda x, y: x + y, spec, TensorSpec((), dtype="float64"))
    assert "rivet.add" in broadcast.pliron_ir()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("cse", [False, True])
def test_pliron_frozen_reference(dtype, cse):
    from rivet.autograd import FrozenProgram

    bias = Tensor(np.array([0.25, -0.5, 0.0, 1.0], dtype=dtype))

    def f(pair):
        x, w = pair["inputs"]
        a = (x @ w) + x.constant(bias)
        b = a.sin() * a.cos() + a.scalar(-2.0)
        total = b.sum(1, keepdim=True)
        return {
            "values": (total.broadcast_as((2, 4)), total.reshape((2,))),
            "sum": b.sum(),
        }

    inputs = {
        "inputs": (
            Tensor(np.arange(6, dtype=dtype).reshape(2, 3)),
            Tensor(np.arange(12, dtype=dtype).reshape(3, 4) / 8),
        )
    }
    program = make_ir(f, inputs)
    frozen = program.freeze(cse=cse)
    assert isinstance(frozen, FrozenProgram)
    assert frozen.input_specs[0]["inputs"][0].shape == (2, 3)
    assert frozen.output_specs["sum"].shape == ()
    assert frozen.output_specs["values"][1].dtype == dtype
    expected = program(inputs)
    del program
    with ThreadPoolExecutor(max_workers=3) as pool:
        for actual in pool.map(frozen, [inputs] * 6):
            for a, b in zip(actual["values"], expected["values"], strict=True):
                np.testing.assert_array_equal(a.numpy(), b.numpy())
            np.testing.assert_array_equal(
                actual["sum"].numpy(), expected["sum"].numpy()
            )


def test_pliron_frozen_errors_and_shared_uses():
    spec = TensorSpec((2,), dtype="float64")
    original = make_ir(lambda x: (x * x, x * x, x), spec)
    frozen = original.freeze(cse=True)
    assert frozen.instruction_count == 1
    assert frozen.source_indices == [0]
    x = Tensor([2.0, 3.0], dtype="float64").require_grad()
    a, b, c = frozen(x)
    (a + b + c).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [9.0, 13.0])
    for args in [(), (x, x), (scalar(1.0),), (Tensor([2.0, 3.0], dtype="float32"),)]:
        with pytest.raises((TypeError, ValueError)) as error:
            original(*args)
        with pytest.raises(type(error.value)) as frozen_error:
            frozen(*args)
        assert str(frozen_error.value) == str(error.value)
    assert "rivet.exp" in make_ir(lambda x: x.exp(), spec).pliron_ir()


def test_pliron_region_freeze_and_derivative():
    from rivet.autograd import cond

    program = make_ir(
        lambda x: cond(x, lambda a: a.sin(), lambda a: a.cos(), x), scalar(1)
    )
    assert "rivet.cond" in program.pliron_ir()
    pair = program.linearize_ir()
    for value in (0, 1):
        x = scalar(value)
        assert program.freeze(cse=True)(x).item() == program(x).item()
        assert pair.grad(x)[0].item() == program.grad()(x)[0].item()


def test_pliron_effects_and_indexed_execution():
    from rivet import RandomKey

    indices = Tensor([1, 0, 1], dtype="int64")
    key = RandomKey(42)

    def f(x):
        a = x * x
        b = x * x
        noise = x.random_uniform(key)
        y = (a + b + noise).index_select(indices, 0)
        return y.permute((1, 0)).mean(1), x.random_normal(key)

    x = Tensor([[0.5, 0.25], [0.75, 0.125]], dtype="float64")
    program = make_ir(f, x)
    frozen = program.freeze(cse=True)
    assert frozen.instruction_count < program.instruction_count
    assert len(frozen.effects) == 2
    for a, b in zip(frozen.effects, program.effects, strict=True):
        assert (a.path, a.op, a.batch_rank) == (b.path, b.op, b.batch_rank)
        assert a.key.state == b.key.state
    for actual, expected in zip(frozen(x), program(x), strict=True):
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())


def test_pliron_cast_stop_gradient_and_broadcast():
    x = Tensor([0.25, 0.75], dtype="float32").require_grad()
    program = make_ir(
        lambda a: (a.astype("float64").exp() + a.detach().astype("float64")).mean(),
        TensorSpec((2,), dtype="float32"),
    )
    actual = program.freeze()(x)
    actual.backward()
    np.testing.assert_allclose(x.grad.numpy(), np.exp([0.25, 0.75]) / 2, rtol=1e-6)


def test_direct_trace_aliases_and_no_grad_across_tree_calls():
    from rivet.autograd import no_grad

    def f(pair):
        y = pair["a"] * pair["b"]
        return {"outputs": [y, y]}

    x = scalar(3.0).require_grad()
    inputs = {"a": x, "b": x}
    program = make_ir(f, inputs)
    frozen = program.freeze()
    for call in (program, frozen):
        x.zero_grad()
        with no_grad():
            outputs = call(inputs)["outputs"]
            assert all(not value.requires_grad for value in outputs)
            assert [value.item() for value in outputs] == [9.0, 9.0]
        a, b = call(inputs)["outputs"]
        (a + b).backward()
        assert x.grad.item() == 12.0
    (partials,) = make_ir(lambda pair: f(pair)["outputs"][0], inputs).grad()(inputs)
    assert partials["a"].detach().item() == 3.0
    assert partials["b"].detach().item() == 3.0


@pytest.mark.parametrize("stop", [None, 0, 1])
def test_jvp_active_terms_match_jax(stop):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def f(x, w):
        a = x.detach() if stop == 0 else x
        b = w.detach() if stop == 1 else w
        return (a @ b).sin().exp() * b

    def reference(x, w):
        a = jax.lax.stop_gradient(x) if stop == 0 else x
        b = jax.lax.stop_gradient(w) if stop == 1 else w
        return jnp.exp(jnp.sin(a @ b)) * b

    xs = (
        Tensor([[0.1], [-0.7]], dtype="float64"),
        Tensor([[1.5, -2.0, 0.5]], dtype="float64"),
    )
    ds = (
        Tensor([[2.0], [3.0]], dtype="float64"),
        Tensor([[-0.5, 1.0, 4.0]], dtype="float64"),
    )
    actual = make_ir(f, *xs).jvp()(*xs, *ds)
    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        expected = jax.jvp(
            reference, tuple(t.numpy() for t in xs), tuple(t.numpy() for t in ds)
        )
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(got.numpy(), want, rtol=1e-12, atol=1e-12)
