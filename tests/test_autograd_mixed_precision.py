"""Low precision product operands with full precision masters and cotangents."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor, linalg
from rivet.autograd import (
    MixedPrecision,
    autocast,
    checkpoint,
    current_autocast,
    grad,
    jvp,
    no_grad,
    vjp,
)

LOW = ("float16", "bfloat16")


def inputs():
    a = Tensor.from_numpy(
        np.array([[0.13, -0.3], [0.0625, 0.738], [1.23, 0.29]], dtype="float32")
    ).t()
    b = Tensor.from_numpy(
        np.array([[-0.35, 0.67], [0.93, 0.812], [-0.2, 0.4]], dtype="float32")
    )
    g = Tensor.from_numpy(np.array([[3.12, -1.56], [0.12, 0.213]], dtype="float32")).t()
    return a, b, g


def rounded(x, dtype):
    return x.detach().astype(dtype).astype("float32")


@pytest.mark.parametrize("dtype", LOW)
def test_master_copy_dtype_and_memory(dtype):
    p = MixedPrecision(dtype)
    assert p.compute_dtype == dtype
    assert p.reduction_dtype == p.gradient_dtype == p.output_dtype == "float32"
    a, b, _ = inputs()
    x, y = p.master_parameter(a), p.master_parameter(b)
    assert x.is_leaf and x.same_storage(a)
    q = p.compute_copy(x)
    assert (
        not q.requires_grad
        and q.dtype == dtype
        and q.logical_bytes == x.logical_bytes // 2
    )
    master = p.master_parameter(q)
    np.testing.assert_array_equal(master.detach().numpy(), rounded(x, dtype).numpy())
    with autocast(dtype):
        output = x @ y
        assert output.dtype == "float32"
        assert (
            sum(n.snapshot_bytes for n in output.graph().nodes)
            == q.logical_bytes + b.logical_bytes // 2
        )
        shared = x.flatten_all()
        dot = shared.dot(shared)
        assert sum(n.snapshot_bytes for n in dot.graph().nodes) == q.logical_bytes
    full = x @ y
    assert (
        sum(n.snapshot_bytes for n in full.graph().nodes)
        == x.logical_bytes + y.logical_bytes
    )
    assert p.master_parameter(a.astype("float64")).dtype == "float64"
    assert current_autocast() is None


@pytest.mark.parametrize("dtype", LOW)
def test_rounded_matmul_and_full_precision_gradients(dtype):
    a, b, g = inputs()
    qa, qb = rounded(a, dtype), rounded(b, dtype)
    expected = (a.astype(dtype) @ b.astype(dtype)).astype("float32")
    x = a.require_grad()
    y = b.require_grad()
    with autocast(dtype):
        result = x @ y
        result.backward(g, retain_graph=True)
    np.testing.assert_array_equal(result.detach().numpy(), expected.numpy())
    assert x.grad.dtype == y.grad.dtype == "float32"
    np.testing.assert_array_equal(x.grad.numpy(), (g @ qb.t()).numpy())
    np.testing.assert_array_equal(y.grad.numpy(), (qa.t() @ g).numpy())
    old = x.grad
    result.backward(g)
    np.testing.assert_array_equal(x.grad.numpy(), 2 * old.numpy())
    with autocast(dtype):
        _, pb = vjp(lambda t: checkpoint(lambda u: u @ b, t), x)
    np.testing.assert_array_equal(pb(g).numpy(), old.numpy())


@pytest.mark.parametrize("dtype", LOW)
def test_full_precision_products_of_tangents_and_mixed_partials(dtype):
    a, b, g = inputs()
    da = a * 0.568351
    db = b * 1.673451

    def op(x, y):
        return x @ y

    with autocast(dtype):
        _, direction = jvp(op, (a, b), (da, db))
        mixed = grad(
            lambda x, y: grad(lambda l, r: ((l @ r) * g).sum(), 0)(x, y).sum(), 1
        )(a, b)
    expected = da @ rounded(b, dtype) + rounded(a, dtype) @ db
    np.testing.assert_array_equal(direction.numpy(), expected.numpy())
    np.testing.assert_array_equal(mixed.numpy(), (a.ones_like().t() @ g).numpy())


@pytest.mark.parametrize("dtype", LOW)
def test_reductions_probabilities_and_half_inputs(dtype):
    x = Tensor.ones((2, 2, 4096), dtype=dtype)
    with autocast(dtype):
        assert x.sum().item() == 16384
        assert x.mean().item() == 1
        for value in (
            x.sum((0, 2)),
            x.sum(-1),
            x.mean(-1),
            x.prod(-1),
            x.var(-1),
            x.std(-1),
            x.cumsum(-1),
            x.softmax(),
            x.log_softmax(),
            x.normalize(),
            x.norm(),
            x.vector_norm(),
            x.layer_norm(4096),
            x.rms_norm(4096),
        ):
            assert value.dtype == "float32"
        y = Tensor.ones((4096, 1), dtype="float32").require_grad()
        (x @ y).sum().backward()
        np.testing.assert_array_equal(y.grad.numpy(), np.full(y.shape, 4))
        dy = grad(lambda z: (x * z).sum())(Tensor.ones((4096,), dtype="float32"))
        np.testing.assert_array_equal(dy.numpy(), np.full(dy.shape, 4))
    assert x.sum().dtype == dtype


@pytest.mark.parametrize("dtype", LOW)
def test_conversion_extremes_signed_zeros_and_final_rounding(dtype):
    p = MixedPrecision(dtype)
    values = np.array(
        [0.0, -0.0, 2**-24, 2**-126, np.inf, -np.inf, np.nan, 65504.0], dtype="float32"
    )
    x = Tensor.from_numpy(values)
    for t in (x, x.reshape((2, 4)).t(), x[1:6]):
        q = p.compute_copy(t).astype("float32").numpy()
        expected = t.astype(dtype).astype("float32").numpy()
        np.testing.assert_array_equal(q, expected)
        np.testing.assert_array_equal(
            np.signbit(q[q == 0]), np.signbit(expected[expected == 0])
        )
    z = Tensor([[256.0]], dtype="float32").require_grad()
    with autocast(dtype):
        y = z @ z
        assert y.dtype == "float32"
        assert y.detach().numpy()[0, 0] == (np.inf if dtype == "float16" else 65536)
        assert z.square().detach().numpy()[0, 0] == 65536
    y.sum().backward()
    assert z.grad.numpy()[0, 0] == 512


@pytest.mark.parametrize("dtype", LOW)
def test_batch_broadcast_empty_views_and_full_precision_fallback(dtype):
    a = Tensor.ones((2, 1, 2, 3))
    b = Tensor.ones((1, 4, 3, 2))
    with autocast(dtype):
        _, pb = vjp(lambda x, y: x @ y, a, b)
        ga, gb = pb(Tensor.ones((2, 4, 2, 2)))
        np.testing.assert_array_equal(ga.numpy(), np.full(a.shape, 8))
        np.testing.assert_array_equal(gb.numpy(), np.full(b.shape, 4))
        empty = Tensor.ones((0, 1, 4, 3))
        np.testing.assert_array_equal(
            grad(lambda t: (empty @ t).sum())(b).numpy(), np.zeros(b.shape)
        )
        a, b, _ = inputs()
        x = a.astype("float64")
        y = b.astype("float64")
        f64 = x @ y
        assert f64.dtype == "float64"
        with no_grad():
            assert not (a.require_grad() @ b).requires_grad
    np.testing.assert_array_equal(f64.numpy(), (x @ y).numpy())


@pytest.mark.parametrize("dtype", LOW)
def test_fused_linear_and_convolution(dtype):
    a, b, c = inputs()
    qa, qb = rounded(a, dtype), rounded(b, dtype)
    with autocast(dtype):
        out = linalg.addmm(c, a, b, alpha=0.5, beta=1.25)
        conv = a.unsqueeze(0).conv1d(b.t().unsqueeze(0))
        gram = linalg.gram(a)
        v = linalg.batch_mv(a, b[:, 0])
    np.testing.assert_array_equal(
        out.numpy(), linalg.addmm(c, qa, qb, alpha=0.5, beta=1.25).numpy()
    )
    np.testing.assert_array_equal(
        conv.numpy(), qa.unsqueeze(0).conv1d(qb.t().unsqueeze(0)).numpy()
    )
    np.testing.assert_array_equal(gram.numpy(), linalg.gram(qa).numpy())
    np.testing.assert_array_equal(v.numpy(), linalg.batch_mv(qa, qb[:, 0]).numpy())


def test_scope_exception_and_thread_recovery():
    assert current_autocast() is None
    context = autocast()
    with context as p:
        assert p.compute_dtype == "bfloat16"
        with autocast(enabled=False):
            assert current_autocast() is None
        with pytest.raises(LookupError), autocast("float16"):
            assert current_autocast().compute_dtype == "float16"
            raise LookupError("interrupted")
        with context:
            assert current_autocast().compute_dtype == "bfloat16"
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert pool.submit(current_autocast).result() is None
        assert current_autocast().compute_dtype == "bfloat16"
    assert current_autocast() is None
    with pytest.raises(ValueError):
        MixedPrecision("float32")


@pytest.mark.parametrize("dtype", LOW)
def test_torch_rounded_operand_reference(dtype):
    torch = pytest.importorskip("torch")
    a, b, g = inputs()
    low = getattr(torch, dtype)
    x, y = [torch.tensor(v.numpy()).to(low).float().requires_grad_() for v in (a, b)]
    expected = torch.autograd.grad(x @ y, (x, y), torch.tensor(g.numpy()))
    with autocast(dtype):
        out, pb = vjp(lambda t, u: t @ u, a, b)
    np.testing.assert_array_equal(out.numpy(), (x @ y).detach().to(low).float().numpy())
    for actual, ref in zip(pb(g), expected, strict=True):
        np.testing.assert_allclose(actual.numpy(), ref.numpy(), rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("dtype", LOW)
def test_jax_rounded_operand_reference(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    a, b, g = inputs()
    x, y = [jnp.asarray(v.numpy(), dtype=dtype).astype(jnp.float32) for v in (a, b)]
    value, pull = jax.vjp(lambda l, r: l @ r, x, y)
    with autocast(dtype):
        out, pb = vjp(lambda t, u: t @ u, a, b)
    np.testing.assert_array_equal(out.numpy(), value.astype(dtype).astype(jnp.float32))
    for actual, ref in zip(pb(g), pull(jnp.asarray(g.numpy())), strict=True):
        np.testing.assert_allclose(actual.numpy(), ref, rtol=2e-6, atol=1e-7)


def test_bfloat16_near_midpoint_uses_all_source_bits_for_every_layout():
    values = np.array(
        [[0x3F807FFF, 0x3F808000, 0x3F808001], [0x3F817FFF, 0x3F818000, 0x3F818001]],
        dtype="uint32",
    ).view("float32")
    expected = np.array(
        [[1.0, 1.0, 1.0078125], [1.0078125, 1.015625, 1.015625]], dtype="float32"
    )
    a = Tensor.from_numpy(values)
    p = MixedPrecision("bfloat16")
    for t, reference in ((a, expected), (a.t(), expected.T), (-a, -expected)):
        np.testing.assert_array_equal(
            t.astype("bfloat16").astype("float32").numpy(), reference
        )
        np.testing.assert_array_equal(
            p.compute_copy(t).astype("float32").numpy(), reference
        )
