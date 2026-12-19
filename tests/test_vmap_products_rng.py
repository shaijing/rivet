import numpy as np
import pytest

import rivet as rv


def tensor(a):
    return rv.Tensor.from_numpy(np.ascontiguousarray(a))


def test_cached_vmap_jit_products():
    calls = []

    def product(a, b):
        calls.append(a.shape)
        return a.matmul(b).square(), b

    f = rv.jit(product)
    mapped = rv.vmap(f, in_axes=(1, None), out_axes=(-1, None))
    b = np.arange(12, dtype="f").reshape(4, 3)
    for n in (3, 5, 3):
        x = np.arange(8 * n, dtype="f").reshape(2, n, 4)
        y, shared = mapped(tensor(x), tensor(b))
        np.testing.assert_array_equal(y.numpy(), ((x @ b) ** 2).swapaxes(1, 2))
        np.testing.assert_array_equal(shared.numpy(), b)
    assert calls == [(2, 4)]
    assert rv.Primitive("matmul").batch_kind == "matmul"
    y, _ = rv.jit(mapped)(tensor(x), tensor(b))
    np.testing.assert_array_equal(y.numpy(), ((x @ b) ** 2).swapaxes(1, 2))


def test_other_products():
    x = np.arange(48, dtype="f").reshape(2, 2, 3, 4)
    v = np.arange(8, dtype="f").reshape(2, 4)
    m = v.reshape(2, 4, 1)
    y = rv.vmap(lambda a, b: a @ b)(tensor(x), tensor(m))
    np.testing.assert_array_equal(y.numpy(), x @ m[:, None])
    y = rv.vmap(lambda a, b: a.mv(b))(tensor(x[:, 0]), tensor(v))
    np.testing.assert_array_equal(y.numpy(), (x[:, 0] @ m)[..., 0])
    y = rv.vmap(lambda a: a.dot(a))(tensor(v))
    np.testing.assert_array_equal(y.numpy(), (v * v).sum(1))


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_convolution(rank, transpose, shared):
    method = ("conv_transpose" if transpose else "conv") + str(rank) + "d"
    layout = "nwc" if rank == 1 else "nhwc"
    x = np.arange(2 * 3 * 2 * 4**rank, dtype="f").reshape(2, 3, *([4] * rank), 2)
    w = np.arange(4 * 2**rank, dtype="f").reshape(2, 2, 1, *([2] * rank))
    bias = np.arange(4, dtype="f").reshape(2, 2)

    def f(a, b, c):
        return getattr(a, method)(b, c, groups=2, layout=layout)

    axes = (0, None, None) if shared else (0, 0, 0)
    args = (x, w[0], bias[0]) if shared else (x, w, bias)
    result = rv.vmap(rv.jit(f), in_axes=axes)(*map(tensor, args))
    expected = [
        f(*(tensor(t[i] if d == 0 else t) for t, d in zip(args, axes))).numpy()
        for i in range(2)
    ]
    np.testing.assert_allclose(result.numpy(), expected)


@pytest.mark.parametrize(
    "op", ["max_pool2d", "avg_pool2d", "adaptive_max_pool2d", "adaptive_avg_pool2d"]
)
def test_pool(op):
    x = np.arange(192, dtype="f").reshape(2, 3, 2, 4, 4)
    f = lambda a: getattr(a, op)(2)
    y = rv.vmap(f)(tensor(x))
    np.testing.assert_array_equal(y.numpy(), [f(tensor(a)).numpy() for a in x])


@pytest.mark.parametrize(
    "draw",
    [
        lambda s: s.rng_rand((2, 3)),
        lambda s: s.rng_randn((2, 3)),
        lambda s: s.rng_randint(-3, 13, (2, 3)),
        lambda s: s.rng_randint(-(2**63), 1, (8,)),
        lambda s: s.rng_randperm(9),
    ],
)
def test_streams(draw):
    seeds = np.array([[1, 2], [3, 1]], dtype="int64")
    eager = rv.vmap(rv.vmap(draw))
    expected = [draw(rv.Tensor.rng_state(int(i))) for i in seeds.flat]
    for apply in (eager, rv.jit(eager)):
        for j, actual in enumerate(apply(tensor(seeds))):
            ref = np.stack([pair[j].numpy() for pair in expected])
            np.testing.assert_allclose(
                actual.numpy(), ref.reshape(*seeds.shape, *ref.shape[1:]), rtol=1e-6
            )


@pytest.mark.parametrize("replace", [True, False])
def test_weighted_streams(replace):
    w = np.array([[1, 0, 2], [4, 3, 2]], dtype="f")
    f = lambda s, x: s.rng_multinomial(x, 2, replace)
    state = rv.Tensor.rng_state(42)
    mapped = rv.jit(rv.vmap(f, in_axes=(None, 0)))
    expected = [f(state, tensor(a)) for a in w]
    for j, actual in enumerate(mapped(state, tensor(w))):
        np.testing.assert_array_equal(
            actual.numpy(), [pair[j].numpy() for pair in expected]
        )
    w[0, 0] = -1
    with pytest.raises((RuntimeError, ValueError)):
        mapped(state, tensor(w))


def test_batch_products_and_coefficients():
    a = np.arange(24, dtype="f").reshape(2, 3, 4)
    b = np.arange(16, dtype="f").reshape(2, 4, 2)
    x = np.arange(8, dtype="f").reshape(2, 4)
    z = np.arange(6, dtype="f").reshape(2, 3)
    args = list(map(tensor, (a, b, x, z)))

    def f(a, b, x, z):
        return (
            rv.linalg.addmm(a @ b, a, b, alpha=2, beta=0),
            rv.linalg.addmv(z, a, x, alpha=2, beta=3),
            rv.linalg.batch_mv(a, x),
            rv.linalg.batch_addmv(z, a, x),
            x.outer(z),
        )

    expected = (
        2 * (a @ b),
        2 * (a @ x[..., None])[..., 0] + 3 * z,
        (a @ x[..., None])[..., 0],
        (a @ x[..., None])[..., 0] + z,
        x[:, :, None] * z[:, None],
    )
    for actual, ref in zip(rv.vmap(f)(*args), expected, strict=True):
        np.testing.assert_array_equal(actual.numpy(), ref)


def test_empty_and_mixed_axes():
    x = tensor(np.arange(5, dtype="f").reshape(1, 5))
    w = tensor(np.ones((1, 1, 2), dtype="f"))
    for n in [0, 3]:
        b = tensor(np.arange(n, dtype="f").reshape(n, 1))
        for f in (lambda b: x.conv1d(w, b), rv.jit(lambda b: x.conv1d(w, b))):
            result = rv.vmap(f)(b)
            np.testing.assert_array_equal(
                result.numpy(), np.arange(n)[:, None, None] + np.array([1, 3, 5, 7])
            )
        seeds = tensor(np.arange(n, dtype="int64"))
        draw, state = rv.vmap(rv.jit(lambda s: s.rng_randperm(4)))(seeds)
        assert draw.shape == (n, 4) and state.shape == (n,)


def test_rng_effects_rejected_before_mutation():
    g = rv.Generator(7)
    with pytest.raises((ValueError, RuntimeError), match="side effects"):
        rv.vmap(lambda x: x.rand_like(generator=g))(rv.Tensor.ones((3, 2)))
    assert g.next_u64() == rv.Generator(7).next_u64()


def test_nested_dynamic_slice():
    a = np.arange(48, dtype="f").reshape(2, 3, 2, 4)
    s = np.arange(12, dtype="int32").reshape(2, 3, 2, 1) % 3
    f = lambda a, s: a.dynamic_slice(s, (2,))
    expected = np.take_along_axis(a, s + np.arange(2), axis=-1)
    for call in (f, rv.jit(rv.vmap(rv.vmap(rv.vmap(f))))):
        np.testing.assert_array_equal(call(tensor(a), tensor(s)).numpy(), expected)


def test_dot_accumulation_and_invalid_window():
    x = tensor(np.array([[1e8, 1, -1e8]], dtype="f"))
    y = tensor(np.ones((1, 3), dtype="f"))
    np.testing.assert_array_equal(rv.vmap(lambda a, b: a.dot(b))(x, y).numpy(), [1])
    with pytest.raises((RuntimeError, ValueError), match="starts vector"):
        rv.vmap(lambda a, s: a.dynamic_slice(s, (1,)))(
            x, tensor(np.array([0], dtype="int32"))
        )


@pytest.mark.parametrize("n", [0, 3])
def test_mapped_weights_shared_image(n):
    x = tensor(np.arange(6, dtype="f").reshape(1, 6))
    w = np.arange(2 * n, dtype="f").reshape(n, 1, 1, 2)
    y = rv.vmap(rv.jit(lambda k: x.conv1d(k)))(tensor(w))
    expected = (
        np.arange(5) * w[:, 0, :, 0, None] + np.arange(1, 6) * w[:, 0, :, 1, None]
    )
    np.testing.assert_array_equal(y.numpy(), expected)


def test_state_prefix_and_shared_weights():
    states = tensor(np.array([1, 2, 3], dtype="int64"))
    w = tensor(np.array([1, 2, 4], dtype="f"))
    samples, next_states = rv.vmap(rv.jit(lambda s: s.rng_categorical(w)))(states)
    assert samples.shape == next_states.shape == (3,)
    for i in range(3):
        sample, state = rv.Tensor.rng_state(i + 1).rng_categorical(w)
        assert sample.numpy() == samples.numpy()[i]
        assert state.numpy() == next_states.numpy()[i]
    draws, new = states.rng_rand((5,))
    for actual, expected in zip(
        (draws, new), rv.vmap(lambda s: s.rng_rand((5,)))(states), strict=True
    ):
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())
