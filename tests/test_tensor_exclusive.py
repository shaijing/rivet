import numpy as np
import pytest

from rivet import ExclusiveTensor, Tensor, linalg


def test_exclusive_updates_and_consumption():
    assert {
        row["name"] for row in Tensor.op_registry() if row["kind"] == "in_place"
    } == {
        "axpy",
        "scale",
        "axpby",
        "copy_from",
        "rotate",
        "swap",
        "addmm_",
        "addmv_",
        "addr_",
        "baddbmm_",
        "addbmm_",
        "gram_",
        "gram_update_",
        "symmetric_rank1_update_",
        "symmetric_rank2_update_",
        "symmetric_rank2k_update_",
        "batch_addmv_",
        "batch_triangular_solve_",
        "batch_triangular_solve_vector_",
    }
    x = Tensor.arange(6, dtype="float64").reshape((2, 3)).transpose(0, 1)
    a, b = ExclusiveTensor(x), ExclusiveTensor(x)
    with pytest.raises(TypeError):
        a.swap(x)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        a.axpy(Tensor.ones((3,), dtype="float64"), alpha=2)
    a.scale(alpha=2)
    a.axpy(x, alpha=1)
    a.axpby(x, alpha=2, beta=2)
    b.copy_from(x)
    a.rotate(b, c=0, s=1)
    a.swap(b)
    original = np.arange(6).reshape(2, 3).T
    np.testing.assert_array_equal(a.into_tensor().numpy(), -8 * original)
    np.testing.assert_array_equal(b.into_tensor().numpy(), original)
    np.testing.assert_array_equal(x.numpy(), original)
    with pytest.raises(ValueError):
        a.into_tensor()
    with pytest.raises(ValueError):
        a.scale(alpha=1)


def test_exclusive_matrix_bindings_match_functional_ops():
    a = Tensor.from_numpy(np.array([[3.0, 0.0], [2.0, 4.0]]))
    b = Tensor.arange(4, dtype="float64").reshape((2, 2)).transpose(0, 1)
    x = Tensor.arange(2, dtype="float64")
    y = Tensor.ones((2,), dtype="float64")
    batch = a.unsqueeze(0).broadcast_to((3, 2, 2))
    coeff = {"alpha": 0.5, "beta": -2.0}
    rank = dict(coeff, upper=True)
    opts = {"upper": False}
    cases = {
        "addmm": (b, [a, b], coeff),
        "addmv": (y, [a, x], coeff),
        "addr": (a, [x, y], coeff),
        "baddbmm": (batch, [batch, b], coeff),
        "addbmm": (a, [batch, b], coeff),
        "gram": (b, [a], {"transpose": True}),
        "gram_update": (b, [a], dict(rank, transpose=True)),
        "symmetric_rank1_update": (b, [x], rank),
        "symmetric_rank2_update": (a, [x, y], rank),
        "symmetric_rank2k_update": (a, [a, b], dict(rank, transpose=True)),
        "batch_addmv": (y, [b, x], dict(coeff, transpose=True)),
        "batch_triangular_solve": (b, [a], opts),
        "batch_triangular_solve_vector": (y, [a], opts),
    }
    for name, (seed, inputs, kwargs) in cases.items():
        if name == "gram":
            args = inputs
        elif name.startswith("batch_triangular"):
            args = [*inputs, seed]
        else:
            args = [seed, *inputs]
        if name in ("baddbmm", "addbmm"):
            expected = linalg.batched_addmm(*args, reduce=name == "addbmm", **kwargs)
        else:
            expected = getattr(linalg, name)(*args, **kwargs)
        dest = ExclusiveTensor(seed)
        getattr(dest, name)(*inputs, **kwargs)
        np.testing.assert_allclose(
            dest.into_tensor().numpy(), expected.numpy(), err_msg=name
        )


def test_exclusive_checks_all_operands_before_writing():
    a = Tensor.ones((2, 2))
    dest = ExclusiveTensor(a)
    for inputs in ([a], [a, a, a], [a, a.astype("float64")], [a, a.unsqueeze(0)]):
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            dest.addmm(*inputs)
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        dest.batch_triangular_solve(a.unsqueeze(0).broadcast_to((3, 2, 2)))
    dest.addmm(a, a)
    np.testing.assert_array_equal(dest.into_tensor().numpy(), np.full((2, 2), 3))
