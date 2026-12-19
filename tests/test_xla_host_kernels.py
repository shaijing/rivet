import numpy as np
import pytest

import rivet as rv


def test_static_host_kernel_bindings():
    rows = rv.Tensor.op_registry()
    registry = rv.Tensor.host_ffi_registry()
    assert {r["name"] for r in rows if r["host_kernel"]} == set(registry)
    assert not registry
    assert rv.Tensor.op_info("topk")["host_kernel"] is None
    assert rv.Tensor.op_info("add")["host_kernel"] is None
    assert rv.Tensor.op_info("powi")["host_kernel"] is None


@pytest.mark.parametrize("compiled", [False, True])
def test_topk_transforms(compiled):
    x = rv.Tensor([1.0, 3.0, 2.0])
    u = rv.Tensor([2.0, 4.0, 5.0])
    v = rv.Tensor([7.0, -1.0, 0.5])

    def select(a):
        return a.topk(2)

    f = rv.jit(select) if compiled else select
    np.testing.assert_array_equal(f(x).numpy(), [3, 2])
    np.testing.assert_array_equal(rv.jvp(f, x, u)[1].numpy(), [4, 5])
    pullback = rv.vjp(f, x)[1]
    np.testing.assert_array_equal(pullback(rv.Tensor([4.0, 7.0])).numpy(), [0, 4, 7])
    first, second = rv.jet(f, x, [u, v])[1]
    np.testing.assert_array_equal(first.numpy(), [4, 5])
    np.testing.assert_array_equal(second.numpy(), [-1, 0.5])


def test_compact_mask_matches_broadcast_and_handles_tail():
    x = np.arange(257, dtype=np.int64)
    t = rv.Tensor.from_numpy(x)
    for m in [x % 7, np.ones_like(x), x % 2, np.zeros_like(x)]:
        mask = rv.Tensor.from_numpy(m.astype(np.uint8))
        np.testing.assert_array_equal(t.mask_select(mask).numpy(), x[m != 0])
        np.testing.assert_array_equal(t[mask].numpy(), x[m != 0])


@pytest.mark.parametrize(
    "op", ["cat", "stack", "contains_nan", "all_close", "argmax_abs"]
)
def test_eager_operations_use_pjrt(op):
    from rivet import linalg

    x = rv.Tensor([1.0, -4.0, 2.0])
    y = rv.Tensor([1.0, -4.0, 3.0])
    rv.XlaClient.clear_primitive_cache()
    if op == "cat":
        np.testing.assert_array_equal(
            rv.Tensor.cat([x, y]).numpy(), [1, -4, 2, 1, -4, 3]
        )
    elif op == "stack":
        np.testing.assert_array_equal(
            rv.Tensor.stack([x, y], 1).numpy(), [[1, 1], [-4, -4], [2, 3]]
        )
    elif op == "contains_nan":
        assert not x.contains_nan()
    elif op == "all_close":
        assert not x.all_close(y)
    else:
        assert linalg.argmax_abs(x) == 1
    assert rv.XlaClient.primitive_cache_info().misses > 0
