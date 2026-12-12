import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, LinearBatchStats, grad, linearize, make_ir


@pytest.mark.parametrize("n", [0, 1, 7, 32, 1024])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_tiled_maps_preserve_trees_and_share_unmapped_operands(n, dtype):
    x = Tensor([2, -3], dtype=dtype)
    b = Tensor(4, dtype=dtype)

    def f(a, c):
        return {"loss": (a * c).sum(), "vector": a.square()}

    _, eager = linearize(f, x, b)
    _, staged = make_ir(f, x, b).linearize()(x, b)
    assert eager.batch_restriction is None
    dx = Tensor.ones((2, n), dtype=dtype).transpose(0, 1)
    db = Tensor.ones((n,), dtype=dtype)
    for m in [eager.verified(), staged]:
        y, stats = m.batched_with_stats(dx, db, chunk_size=3)
        assert isinstance(stats, LinearBatchStats)
        assert stats.lanes == n and stats.chunks == max(1, (n + 2) // 3)
        assert stats.programs == 1 + int(n > 3 and n % 3 != 0)
        assert stats.instructions > 0
        np.testing.assert_array_equal(y["loss"].numpy(), np.full(n, 7))
        np.testing.assert_array_equal(y["vector"].numpy(), np.tile([4, -6], (n, 1)))
        pull = m.transpose()
        gx, gb = pull.batched({"loss": db, "vector": dx}, chunk_size=4)
        np.testing.assert_array_equal(gx.numpy(), np.tile([8, -2], (n, 1)))
        np.testing.assert_array_equal(gb.numpy(), np.full(n, -1))
        with pytest.raises(AutogradError, match="vector"):
            pull.batched({"loss": db, "vector": db})
        with pytest.raises(ValueError, match="chunk_size"):
            m.batched(dx, db, chunk_size=0)


def test_outer_grad_through_batched_residual_and_seed():
    v = Tensor([1.0, 2.0, 3.0, 4.0, 5.0])

    def loss(x, seed):
        push = linearize(Tensor.square, x)[1].verified()
        return push.transpose().batched(seed, chunk_size=2)[0].sum()

    dx, ds = grad(loss, argnums=(0, 1))(Tensor(3.0), v)
    assert dx.item() == 30
    np.testing.assert_array_equal(ds.numpy(), np.full(5, 6))
    assert "relu" in linearize(Tensor.relu, v)[1].batch_restriction


def test_pullback_reports_sweep_selection_and_preserves_order():
    from rivet.autograd import vjp

    x = Tensor(3.0)
    _, pb = vjp(lambda z: (z.square(), z), x)
    seed = Tensor.ones((33,), dtype=x.dtype)
    assert pb.batch_restriction is None
    result = pb.batched((seed, seed), chunk_size=16)
    np.testing.assert_array_equal(result.numpy(), np.full(33, 7))
    _, fallback = vjp(Tensor.relu, x)
    assert "relu" in fallback.batch_restriction
    np.testing.assert_array_equal(fallback.batched(seed).numpy(), seed.numpy())
