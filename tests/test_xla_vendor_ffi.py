import numpy as np
import pytest

import rivet as rv


@pytest.mark.parametrize("target", ["cpu", "cuda", "portable"])
def test_vendor_symbols_and_dtype_selection(target):
    routines = {"qr": "geqrf", "svd": "gesvd", "eigh": "syev", "lu": "getrf"}
    registry = rv.Tensor.vendor_ffi_registry(target=target)
    assert registry == {
        name: f"rivet_{target}_{routine}_v1"
        for name, routine in routines.items()
        if target != "portable"
    }
    for name in routines:
        primitive = rv.Primitive(name)
        assert primitive.lowering_rule == "vendor_ffi"
        for eager in (False, True):
            for dtype in ("int64", "float16", "float32", "float64"):
                plan = primitive.lowering_plan(target=target, dtype=dtype, eager=eager)
                if target == "portable" or dtype not in ("float32", "float64"):
                    assert plan is None
                else:
                    assert plan == {
                        "strategy": "vendor_ffi",
                        "ffi_target": registry[name],
                    }


def test_vendor_registry_rejects_unknown_target():
    with pytest.raises(ValueError, match="expected"):
        rv.Tensor.vendor_ffi_registry(target="unknown")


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
