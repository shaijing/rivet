"""Selection, extrema and stable reductions across IR execution paths."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import make_ir


def test_where_broadcast_and_stopped_mask():
    m = Tensor([[1.0], [0.0]])
    a = Tensor([3.0, 4.0])
    b = Tensor(5.0)
    p = make_ir(lambda x, y, z: x.where_cond(y, z), m, a, b)
    for run in (p, p.freeze(), p.compile()):
        np.testing.assert_array_equal(run(m, a, b).numpy(), [[3, 4], [5, 5]])
    dm, da, db = p.vjp()(m, a, b, Tensor([[1.0, 1.0], [1.0, 1.0]]))
    np.testing.assert_array_equal(dm.numpy(), [[0], [0]])
    np.testing.assert_array_equal(da.numpy(), [1, 1])
    assert db.item() == 2
    p.vmap(2)
    p.jvp()
    repeated = make_ir(
        lambda x, y: (x.where_cond(x, y), x.where_cond(y, x), x.where_cond(y, y)), m, a
    )
    for actual, expected in zip(repeated.compile()(m, a), repeated(m, a), strict=True):
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())


@pytest.mark.parametrize("name", ["minimum", "maximum"])
def test_pair_extreme_ties(name):
    a = Tensor([0.0, 1.0, float("nan"), float("nan")])
    b = Tensor([-0.0, 1.0, 2.0, float("nan")])
    p = make_ir(lambda x, y: getattr(x, name)(y), a, b)
    for run in (p, p.freeze(), p.compile()):
        out = run(a, b).numpy()
        np.testing.assert_array_equal(out, [0.0, 1.0, 2.0, np.nan])
        assert np.signbit(out[0]) == (name == "minimum")
    da, db = p.vjp()(a, b, Tensor([1.0, 1.0, 1.0, 1.0]))
    np.testing.assert_array_equal(da.numpy(), [0.5, 0.5, 0.0, 0.5])
    np.testing.assert_array_equal(db.numpy(), [0.5, 0.5, 1.0, 0.5])


def test_abs_slope():
    x = Tensor([-2.0, 0.0, 3.0, float("nan")])
    p = make_ir(lambda a: a.abs().sum(), x)
    np.testing.assert_array_equal(p.grad()(x)[0].numpy(), [-1, 0, 1, np.nan])


@pytest.mark.parametrize("name", ["min", "max"])
@pytest.mark.parametrize("keep", [True, False])
def test_extrema_split_ties_across_axes(name, keep):
    x = Tensor(np.array([[[1.0, 3.0], [np.nan, 4.0]], [[1.0, 3.0], [2.0, np.nan]]]))
    p = make_ir(lambda a: getattr(a, name)((2, 0), keepdim=keep), x)
    reference = getattr(x, name)((2, 0), keepdim=keep).numpy()
    for run in (p, p.freeze(), p.compile()):
        np.testing.assert_array_equal(run(x).numpy(), reference)
    (dx,) = p.vjp()(x, Tensor(np.ones_like(reference)))
    expected = np.zeros_like(x.numpy())
    expected[:, 0, int(name == "max")] = 0.5
    expected[0, 1, 0] = expected[1, 1, 1] = 0.5
    np.testing.assert_array_equal(dx.numpy(), expected)
    p.jvp()
    p.vmap(3)


@pytest.mark.parametrize("name", ["softmax", "log_softmax", "log_sum_exp"])
def test_stable_probability_reductions(name):
    x = Tensor(
        np.array(
            [
                [9999.0, 10000.0, 9998.0],
                [np.inf, np.inf, 0.0],
                [-np.inf] * 3,
                [np.nan, 1.0, 2.0],
            ]
        )
    )
    p = make_ir(lambda a: getattr(a, name)(1), x)
    expected = getattr(x, name)(1).numpy()
    for run in (p, p.freeze(), p.compile()):
        np.testing.assert_allclose(run(x).numpy(), expected, atol=1e-13)
    p.vmap(2)
    finite = Tensor(np.array([[1.0, 2.0, 3.0]] * 4))
    direction = Tensor(np.ones_like(finite.numpy()))
    _, dy = p.jvp()(finite, direction)
    np.testing.assert_allclose(dy.numpy(), float(name == "log_sum_exp"), atol=1e-12)


def test_masked_probabilities():
    x = Tensor([[float("nan"), 2.0, 3.0], [0.0, 0.0, 0.0]])
    mask = Tensor([[0, 1, 1], [0, 0, 0]], dtype="uint8")
    p = make_ir(lambda a, b: a.masked_softmax(b), x, mask)
    for run in (p, p.freeze(), p.compile()):
        np.testing.assert_allclose(
            run(x, mask).numpy(), x.masked_softmax(mask).numpy(), atol=1e-12
        )


def test_masked_derivatives_do_not_multiply_nonfinite_seeds_by_zero():
    mask = Tensor([[1.0], [0.0]])
    a = Tensor([[2.0, 3.0], [4.0, 5.0]])
    b = Tensor(7.0)
    p = make_ir(lambda m, x, y: m.where_cond(x, y), mask, a, b)
    dx = Tensor([[2.0, 3.0], [np.inf, np.nan]])
    j = p.jvp()
    for run in (j, j.freeze(), j.compile()):
        _, tangent = run(mask, a, b, mask, dx, Tensor(6.0))
        np.testing.assert_array_equal(tangent.numpy(), [[2, 3], [6, 6]])
    reverse = p.vjp()
    for run in (reverse, reverse.freeze(), reverse.compile()):
        _, da, db = run(mask, a, b, Tensor([[np.nan, np.inf], [4.0, 5.0]]))
        np.testing.assert_array_equal(da.numpy(), [[np.nan, np.inf], [0, 0]])
        assert db.item() == 9

    x = Tensor([1.0, np.nan, np.inf, -np.inf])
    clean = make_ir(lambda t: t.nan_to_num(), x)
    np.testing.assert_array_equal(clean.jvp()(x, x)[1].numpy(), [1, 0, 0, 0])
    np.testing.assert_array_equal(clean.vjp()(x, x)[0].numpy(), [1, 0, 0, 0])
