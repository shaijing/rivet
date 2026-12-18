from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import rivet as rv
from rivet import Tensor, TransformContext


def scalar(x):
    return Tensor(float(x), dtype="float64")


def test_pliron_ssa_captures_and_frozen_replay():
    x = Tensor.ones((2, 3))
    w = Tensor.ones((3, 4))
    b = Tensor.ones((4,))
    calls = []

    def f(x, w):
        calls.append(x.ir_value_id)
        assert x.is_abstract and w.is_abstract
        assert x.storage_bytes == 0
        y = (x @ w + b).gelu()
        return y, y.sum(-1, keepdim=True), b, y

    p = rv.make_ir(f, (x.spec(), w))
    assert isinstance(p, rv.Program)
    assert p.inputs == [x.spec(), w.spec()]
    assert p.outputs[1]["shape"] == (2, 1)
    p.verify()
    text = p.pliron_ir()
    assert text == str(p)
    for name in ("builtin.func", "rivet.tensor", "rivet.gelu", "rivet.return"):
        assert name in text
    assert text.count("rivet.capture") == 1
    plan = p.freeze()
    assert (plan.inputs, plan.outputs) == (p.inputs, p.outputs)
    del p
    assert isinstance(plan, rv.FrozenProgram)
    expected = (x @ w + b).gelu()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for y, s, c, r in pool.map(lambda _: plan(x, w), range(4)):
            np.testing.assert_allclose(y.numpy(), expected.numpy())
            np.testing.assert_allclose(
                s.numpy(), expected.sum(-1, keepdim=True).numpy()
            )
            assert c.same_storage(b) and r.same_storage(y)
    assert calls == [0]


def test_ir_staging_and_differentiation():
    x = scalar(2)
    v = scalar(1)

    def f(t):
        return t.sin().square() + t * 2.5

    p = rv.make_ir(f, ((), "float64"))
    assert p(x).numpy() == pytest.approx(f(x).numpy())
    assert rv.grad(p, x).numpy() == pytest.approx(rv.grad(f, x).numpy())
    for transform in (
        lambda t: rv.jvp(f, t, v)[1],
        lambda t: rv.grad(f, t),
        lambda t: rv.jet(f, t, [v, None])[1][1],
    ):
        traced = rv.make_ir(transform, x)
        assert traced.eval(x).numpy() == pytest.approx(transform(x).numpy())
    nested = rv.make_ir(p.freeze(), x)
    assert nested(x).numpy() == pytest.approx(p(x).numpy())


def test_ir_rejects_invalid_inputs_and_effects():
    x = Tensor.ones((2,))
    rng = rv.Generator(42)
    state = rng.state
    dst = rv.ExclusiveTensor(x)
    for f in (
        lambda t: Tensor.rand((2,), generator=rng),
        lambda t: t.rand_like(generator=rng),
        lambda t: dst.axpy(x, alpha=1),
    ):
        with pytest.raises(RuntimeError, match="side effects"):
            rv.make_ir(f, x)
    assert state == rng.state
    np.testing.assert_array_equal(dst.into_tensor().numpy(), [1, 1])
    with pytest.raises(RuntimeError, match="data-dependent shape"):
        rv.make_ir(lambda t: t.nonzero(), x)
    with pytest.raises(RuntimeError, match="unsupported primitive"):
        rv.make_ir(lambda t: t.contains_nan(), x)
    with pytest.raises(RuntimeError, match="another frame"):
        rv.make_ir(lambda t: rv.make_ir(lambda y: y + t, x)(x), x)
    with pytest.raises(RuntimeError, match="unbound IR input"):
        rv.make_ir(lambda _: Tensor.abstract_tracer(x), x)

    def fail(t):
        raise LookupError("trace failed")

    with pytest.raises(LookupError, match="trace failed"):
        rv.make_ir(fail, x)
    assert TransformContext.depth() == 0
    with pytest.raises(RuntimeError, match="input shape"):
        rv.make_ir(Tensor.exp, x)(scalar(1))


def test_ir_views_and_scalars():
    x = Tensor.from_numpy(np.arange(6, dtype=np.float64).reshape(2, 3))

    def f(t):
        a = t.reshape((-1, 2)).permute((1, 0)).unsqueeze(0).squeeze(0)
        return [a.softmax(-1), a.mean(0), a.powf(2.5)]

    p = rv.make_ir(f, x)
    got = p(x)
    assert isinstance(got, list)
    for y, expected in zip(got, f(x), strict=True):
        np.testing.assert_allclose(y.numpy(), expected.numpy())
    assert (
        rv.make_ir(lambda t: t + 2**55 + 3, Tensor(0, dtype="int64"))(
            Tensor(1, dtype="int64")
        ).numpy()
        == 2**55 + 4
    )


def test_ir_multi_result_stats_and_zero_derivative_rule():
    x = Tensor.from_numpy(np.array([[1.5, 3.25], [2.0, 5.0]]))

    def stats(t):
        return t.var_mean(-1, keepdim=True, correction=0)

    p = rv.make_ir(stats, x)
    assert "rivet.var_mean_dims" in str(p)
    for y, expected in zip(p(x), stats(x), strict=True):
        np.testing.assert_allclose(y.numpy(), expected.numpy())
    direction = x.ones_like()
    q = rv.make_ir(lambda t: rv.jvp(Tensor.floor, t, direction), x)
    y, dy = q(x)
    np.testing.assert_array_equal(y.numpy(), np.floor(x.numpy()))
    np.testing.assert_array_equal(dy.numpy(), np.zeros_like(x.numpy()))


def test_ir_registry_and_constants():
    assert rv.Primitive("sin").ir_kind == "direct"
    assert rv.Primitive("rand").ir_kind == "effectful"
    assert rv.Primitive("nonzero").ir_kind == "direct"
    x = scalar(2)
    p = rv.make_ir(lambda: (x, x), [])
    assert str(p).count("rivet.capture") == 1
    a, b = p.freeze()()
    assert a.same_storage(b)


def test_jit_trace_without_runtime():
    def f(t):
        assert t.is_abstract and t.trace_frame.kind == "jit"
        return t.sin().square()

    x = Tensor.ones((2, 3))
    plan = rv.trace_jit(f, x)
    assert isinstance(plan, rv.FrozenProgram)
    assert "stablehlo.sine" in plan.stablehlo_ir()
    np.testing.assert_allclose(plan(x).numpy(), x.sin().square().numpy())
    assert TransformContext.depth() == 0


def test_ir_registry_staging_policies():
    names = [op["name"] for op in Tensor.op_registry()]
    kinds = {name: rv.Primitive(name).ir_kind for name in names}
    assert kinds["iter_dim"] == "composite"
    assert kinds["ones"] == "capture"
    assert {name for name in names if kinds[name] == "unsupported"} == {
        "contains_nan",
        "all_close",
        "argmax_abs",
    }


@pytest.mark.parametrize(
    "f",
    [
        lambda x: x.roll_dims([-1, 2], [0, -1]).repeat_dim(1, 2),
        lambda x: x.unsqueeze_dims([0, 2]).squeeze_dims([2, 0]),
        lambda x: x.nan_to_num(2.0, posinf=3.0).clamp(-0.5, 2.0),
        lambda x: x.pad_constant([(1, 2)], -3.25).flip([1]),
        lambda x: x[:, ::-1].split_with_sizes([1, 0, 2], 1),
        lambda x: Tensor.cat(list(x.iter_dim()), 0).chunk(2, 1),
        lambda x: Tensor.stack(x.split(1), 1),
        lambda x: Tensor.einsum("ij,kj->ik", [x, x]),
        lambda x: x.quantize_dynamic(0),
        lambda x: x.topk_with_indices(2),
        lambda x: x.histogram(4, weights=x),
        lambda x: x.stft(2, 1),
        lambda x: x.var(1, correction=0),
        lambda x: Tensor.meshgrid([x[0], x[1]], indexing="xy"),
        lambda x: Tensor.copy_many_to([x[0], x[1]]),
        lambda x: x.is_finite().logical_not().any(1),
        lambda x: x.reshape((1, 1, 2, 3)).avg_pool2d((2, 2)),
    ],
)
def test_structured_ir_replay(f):
    x = Tensor([[1.2, 0.9, 2.5], [1.7, 0.35, 0.83]], dtype="float64")
    plan = rv.make_ir(f, x).freeze()
    expected = f(x)
    actual = plan(x)
    if isinstance(expected, Tensor):
        expected, actual = [expected], [actual]
    for a, b in zip(actual, expected, strict=True):
        assert a.spec() == b.spec()
        np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_ir_optional_operands_and_advanced_indices():
    x = Tensor([[1.0, 2.0, 4.0], [5.0, -1.0, 0.0]])
    b = Tensor([0.2, 0.4, 0.6])
    i = Tensor([2, 0], dtype="int64")

    def f(t, bias, idx):
        return t.layer_norm(3, bias=bias)[:, idx]

    p = rv.make_ir(f, (x, b, i))
    assert "rivet.layer_norm" in str(p)
    assert "rivet.advanced_index" in str(p)
    plan = p.freeze()
    for idx in (i, i.flip([0])):
        np.testing.assert_array_equal(plan(x, b, idx).numpy(), f(x, b, idx).numpy())


def test_ir_static_lengths_and_differentiable_replay():
    lengths = Tensor([2, 1], dtype="int64")
    with pytest.raises(RuntimeError, match="data-dependent shape"):
        rv.make_ir(lambda t: t.lengths_to_mask(), lengths)
    p = rv.make_ir(lambda t: t.lengths_to_mask(3, padding_side="left"), lengths)
    np.testing.assert_array_equal(p(lengths).numpy(), [[0, 1, 1], [0, 0, 1]])
    x = Tensor([1.0, 2.0, 3.0], dtype="float64")

    def f(t):
        return Tensor.cat(t.split(2)).roll(1, 0).square().sum()

    plan = rv.trace_jit(f, x)
    np.testing.assert_array_equal(rv.grad(plan, x).numpy(), rv.grad(f, x).numpy())


@pytest.mark.parametrize(
    "f",
    [
        lambda t: t.argwhere(),
        lambda t: t.nonzero()[0],
        lambda t: t.mask_select(t.to_mask()),
        lambda t: t.unique_with_counts()[1],
        lambda t: t.repeat_interleave(t, 0),
        lambda t: t.bincount(2),
    ],
)
def test_ir_data_dependent_ops_require_a_known_output_shape(f):
    x = Tensor.zeros((0,), dtype="int64")
    p = rv.make_ir(f, x)
    np.testing.assert_array_equal(p.freeze()(x).numpy(), f(x).numpy())
    with pytest.raises(RuntimeError, match="data-dependent shape"):
        rv.make_ir(f, Tensor([0, 1], dtype="int64"))


def test_ir_bincount_fixed_bounds():
    x = Tensor([1, 0, 1], dtype="int64")
    p = rv.make_ir(lambda t: t.bincount(3, max_bins=3), x)
    assert p.outputs[0]["shape"] == (3,)
    np.testing.assert_array_equal(p.freeze()(x).numpy(), [1, 2, 0])


def test_ir_infers_lengths_from_immutable_cpu_captures():
    mask = Tensor([[1, 0, 1]], dtype="uint8")
    counts = Tensor([2, 0, 1], dtype="int64")
    labels = Tensor([0, 3, 0], dtype="int64")

    def f(t):
        return (
            t.mask_select(mask),
            t.repeat_interleave(counts, 1),
            labels.bincount(weights=t[0]),
        )

    x = Tensor([[1.0, 2.0, 4.0], [5.0, -1.0, 0.0]], dtype="float64")
    p = rv.make_ir(f, x)
    assert [spec["shape"] for spec in p.outputs] == [(4,), (2, 3), (4,)]
    plan = p.freeze()
    for value in (x, x.flip([1])):
        for actual, expected in zip(plan(value), f(value), strict=True):
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())
